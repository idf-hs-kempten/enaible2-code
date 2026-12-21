"""Mahalanobis crop confidence (`p_valid`), read side.

The softmax classifier must pick a class for every crop. The distance of the head's input
feature to the class prototypes gives a per-crop score that ranks doubtful crops low. It is
logged and returned but never used in a decision. The prototypes are stored in the
checkpoint and only valid for the weights they were fitted on (checked by hash).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from enaible2_core.artifacts import state_dict_sha256

logger = logging.getLogger(__name__)

PROTO_KEY = "prototypes"
# Highest blob layout this reader understands. A newer artifact is refused rather than guessed at.
SUPPORTED_SCHEMA_VERSION = 1


def p_valid_from_reference(conf_score: np.ndarray, id_scores_sorted: np.ndarray) -> np.ndarray:
    """Fraction of reference crops scoring strictly worse than each input, as float32 in [0, 1].

    Must match the fitting side: `side="right"` (a tie counts as better), divisor `len(ref)`, and
    an ascending reference. 0.0 is a valid value; "not computed" is `None`.
    """
    return (
        np.searchsorted(id_scores_sorted, conf_score, side="right") / max(1, len(id_scores_sorted))
    ).astype(np.float32)


@dataclass
class Prototypes:
    """Cholesky-projected class means and the reference distribution, on the inference device.

    With the projection, (x-mu)^T L L^T (x-mu) = ||x@L - mu@L||^2, so scoring is a plain
    Euclidean distance and nothing has to be factorised at load time.
    """

    chol: torch.Tensor  # [D, D] float32, lower L with precision = L @ L.T
    proj_means: torch.Tensor  # [K, D] float32, present-class means already projected
    dim: int
    id_reference: np.ndarray | None  # [n] float32 ascending, or None if no reference was fitted
    n_fit: int = 0
    shrinkage: float = 0.0
    feature_dtype: str = "unknown"
    # Hash of the weights these prototypes were fitted on.
    state_dict_sha256: str | None = None

    def __post_init__(self) -> None:
        # |mu|^2 per class is constant, so compute it once.
        self._mean_sq = (self.proj_means * self.proj_means).sum(1)  # [K]

    @property
    def n_present(self) -> int:
        return int(self.proj_means.shape[0])

    def score(self, features: torch.Tensor) -> np.ndarray:
        """`-min_c ||x@L - mu_c@L||^2` per row; higher means closer to a prototype.

        Uses the expanded form `|a|^2 - 2a.b + |b|^2` (as `torch.cdist` does) instead of an
        [N, K, D] broadcast. Against an fp64 reference its relative error stays below 5e-7, and it
        is much faster and needs no large intermediate.
        """
        if features.numel() == 0:
            return np.empty(0, dtype=np.float32)
        if features.shape[1] != self.dim:
            raise ValueError(f"feature width {features.shape[1]} != prototype dim {self.dim}")
        projected = features.float() @ self.chol  # [N, D]
        d2 = (
            (projected * projected).sum(1, keepdim=True)  # |x|^2      [N, 1]
            - 2.0 * projected @ self.proj_means.T  # -2 x.mu     [N, K]
            + self._mean_sq  # |mu|^2     [K]
        )
        return (-d2.min(dim=1).values).detach().cpu().numpy().astype(np.float32)

    def to_p_valid(self, conf_score: np.ndarray) -> np.ndarray | None:
        """Map raw scores to the calibrated [0, 1] quantile, or `None` without a reference."""
        if self.id_reference is None:
            return None
        return p_valid_from_reference(conf_score, self.id_reference)

    @classmethod
    def from_blob(
        cls,
        blob: dict[str, Any],
        *,
        feature_dim: int,
        class_ids: tuple[int, ...] | None = None,
        device: str,
        verify_hash: bool = True,
        weights_sha256: str | None = None,
    ) -> Prototypes | None:
        """Build from a loaded checkpoint blob.

        Returns `None` when the checkpoint has no prototypes. Raises `RuntimeError` when they are
        present but do not match the weights, feature width or class ids, since a mismatch would
        otherwise give meaningless scores without any error.
        """
        proto = blob.get(PROTO_KEY)
        if proto is None:
            logger.info("checkpoint carries no prototypes; crop confidence disabled")
            return None

        version = int(proto.get("schema_version", 0))
        if version > SUPPORTED_SCHEMA_VERSION:
            raise RuntimeError(
                f"prototype schema_version {version} is newer than this build supports "
                f"({SUPPORTED_SCHEMA_VERSION}); refusing to guess at the layout."
            )
        kind = proto.get("kind", "mahalanobis_tied")
        if kind != "mahalanobis_tied":
            raise RuntimeError(f"prototype kind {kind!r} is not supported")

        if verify_hash:
            expected = proto.get("state_dict_sha256")
            actual = weights_sha256 or state_dict_sha256(blob["state_dict"])
            if expected and expected != actual:
                raise RuntimeError(
                    "prototypes do not belong to these weights "
                    f"(blob records {expected[:16]}..., weights hash {actual[:16]}...). "
                    "Prototypes must be refitted after every classifier change, otherwise the "
                    "distances point into a feature space that no longer exists."
                )
            if not expected:
                logger.warning("prototypes carry no state_dict_sha256; pairing is unverified")

        dim = int(proto["dim"])
        if dim != feature_dim:
            raise RuntimeError(
                f"prototype dim {dim} != model feature width {feature_dim}; "
                "the artifacts come from different backbones."
            )

        proto_names = list(proto.get("class_names", []))
        blob_names = list(blob.get("class_names", []))
        if proto_names and blob_names and proto_names != blob_names:
            raise RuntimeError(
                "prototype class_names differ from the checkpoint's; the blob has been spliced."
            )
        proto_ids = proto.get("class_ids")
        if (
            class_ids is not None
            and proto_ids is not None
            and tuple(int(c) for c in proto_ids) != tuple(class_ids)
        ):
            raise RuntimeError(
                "prototype class_ids differ from the model's columns; the blob has been spliced."
            )

        chol = torch.as_tensor(np.asarray(proto["chol_L"], dtype=np.float32)).to(device)
        proj = torch.as_tensor(np.asarray(proto["proj_means_present"], dtype=np.float32)).to(device)
        if proj.shape[1] != dim or chol.shape != (dim, dim):
            raise RuntimeError(
                f"prototype arrays are inconsistent: chol_L{tuple(chol.shape)}, "
                f"proj_means_present{tuple(proj.shape)}, dim={dim}"
            )

        reference = proto.get("id_scores_sorted")
        id_reference: np.ndarray | None = None
        if reference is not None and np.size(reference):
            id_reference = np.asarray(reference, dtype=np.float32)
            # searchsorted gives wrong answers on unsorted input without any error.
            if not np.all(np.diff(id_reference) >= 0):
                raise RuntimeError("id_scores_sorted is not ascending; p_valid would be inverted")

        obj = cls(
            chol=chol,
            proj_means=proj,
            dim=dim,
            id_reference=id_reference,
            n_fit=int(proto.get("n_fit", 0)),
            shrinkage=float(proto.get("shrinkage", 0.0)),
            feature_dtype=str(proto.get("feature_dtype", "unknown")),
            state_dict_sha256=proto.get("state_dict_sha256"),
        )
        logger.info(
            "prototypes: %d/%s classes  dim=%d  n_fit=%d  shrinkage=%.1e  fitted in %s  id_reference=%s",
            obj.n_present,
            proto.get("n_classes", "?"),
            dim,
            obj.n_fit,
            obj.shrinkage,
            obj.feature_dtype,
            "none (p_valid unavailable)"
            if id_reference is None
            else f"n={id_reference.size} [{id_reference[0]:.0f}, {id_reference[-1]:.0f}]",
        )
        if obj.feature_dtype not in ("float32", "unknown"):
            # A reference fitted on bf16 features is slightly offset against fp32 scoring.
            logger.warning(
                "prototypes were fitted on %s features while production runs fp32; expect a small "
                "systematic offset against the calibrated distribution",
                obj.feature_dtype,
            )
        return obj
