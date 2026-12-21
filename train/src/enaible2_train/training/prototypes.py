"""Crop confidence: Mahalanobis distance of a crop's features to class prototypes.

Prototypes are fitted on the training crops and calibrated on the evaluation set. See
docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PROTOTYPE_KIND = "mahalanobis_tied"
DEFAULT_SHRINKAGE = 1e-3
DEFAULT_CAP_PER_CLASS = 500
"""Beyond a few hundred crops the class mean stops moving, and the cap keeps a frequent
class from dominating the shared covariance."""


@dataclass
class Prototypes:
    class_means: np.ndarray
    """[C, D] float32. Rows of classes without support are NaN (a zero row would attract
    every doubtful crop)."""
    precision: np.ndarray
    unit_means: np.ndarray
    present: np.ndarray


def fit(embeddings_by_class: list[np.ndarray], shrinkage: float = DEFAULT_SHRINKAGE) -> Prototypes:
    """Class means and the tied inverse covariance.

    The scatter is accumulated in float64 and ridge-regularised by `shrinkage * trace / D`:
    with thousands of feature dimensions the covariance is rank-deficient.
    """
    dim = next((e.shape[1] for e in embeddings_by_class if e.size), 0)
    n_classes = len(embeddings_by_class)
    means = np.full((n_classes, dim), np.nan, dtype=np.float32)
    present = np.zeros(n_classes, dtype=bool)
    scatter = np.zeros((dim, dim), dtype=np.float64)
    total = 0

    for index, embeddings in enumerate(embeddings_by_class):
        if not embeddings.size:
            continue
        mean = embeddings.mean(axis=0)
        means[index] = mean.astype(np.float32)
        present[index] = True
        centred = (embeddings - mean).astype(np.float64)
        scatter += centred.T @ centred
        total += embeddings.shape[0]

    covariance = scatter / max(1, total)
    ridge = shrinkage * (np.trace(covariance) / dim) if dim else shrinkage
    covariance += ridge * np.eye(dim, dtype=np.float64)
    try:
        precision = np.linalg.inv(covariance)
    except np.linalg.LinAlgError:
        logger.warning("covariance singular; falling back to the pseudo-inverse")
        precision = np.linalg.pinv(covariance)

    norms = np.linalg.norm(np.nan_to_num(means), axis=1, keepdims=True)
    unit_means = np.nan_to_num(means) / np.clip(norms, 1e-12, None)
    return Prototypes(
        class_means=means,
        precision=precision.astype(np.float32),
        unit_means=unit_means.astype(np.float32),
        present=present,
    )


def cholesky_factor(precision: np.ndarray) -> np.ndarray:
    """Lower-triangular `L` with `precision = L @ L.T`, in float64. Fails on a non-PD precision."""
    symmetric = precision.astype(np.float64)
    symmetric = 0.5 * (symmetric + symmetric.T)
    try:
        factor: np.ndarray = np.linalg.cholesky(symmetric)
    except np.linalg.LinAlgError as error:
        raise RuntimeError(
            "precision matrix is not positive definite; the prototype fit is broken "
            "(a positive ridge should make this impossible). Refusing to emit a score."
        ) from error
    return factor


def score_projected(
    features: np.ndarray, chol_l: np.ndarray, proj_means_present: np.ndarray
) -> np.ndarray:
    """`-min_c d^2` through the projected form; higher is closer to a prototype."""
    dim = chol_l.shape[0]
    if chol_l.ndim != 2 or chol_l.shape[1] != dim:
        raise ValueError(f"chol_L must be square [D, D], got {chol_l.shape}")
    if proj_means_present.ndim != 2 or proj_means_present.shape[1] != dim:
        raise ValueError(
            f"proj_means_present must be [K, {dim}] to match chol_L, got {proj_means_present.shape}"
        )
    if features.ndim != 2 or (features.size and features.shape[1] != dim):
        raise ValueError(
            f"features must be [N, {dim}] to match the prototypes, got {features.shape}"
        )
    if not features.size:
        return np.empty(0, dtype=np.float32)

    projected = features.astype(np.float32) @ chol_l.astype(np.float32)
    best = np.full(projected.shape[0], np.inf, dtype=np.float64)
    # One class at a time rather than an [N, K, D] difference: for wide features that
    # intermediate grows with both N and K.
    for mean in proj_means_present:
        difference = projected - mean
        best = np.minimum(best, np.einsum("nd,nd->n", difference, difference))
    return (-best).astype(np.float32)


def p_valid(conf_score: np.ndarray, id_scores_sorted: np.ndarray) -> np.ndarray:
    """Share of in-distribution crops scoring strictly worse, in [0, 1].

    Inference reproduces this exactly: ties count as better (`side="right"`), the divisor is
    the reference length, and the reference must be sorted ascending.
    """
    return (
        np.searchsorted(id_scores_sorted, conf_score, side="right") / max(1, len(id_scores_sorted))
    ).astype(np.float32)


@contextmanager
def features_of(model: torch.nn.Module, head_prefix: str) -> Iterator[list[torch.Tensor]]:
    """Capture the input of the classification head with a forward hook."""
    head = model
    for part in head_prefix.split("."):
        head = getattr(head, part)
    captured: list[torch.Tensor] = []

    def hook(_module: torch.nn.Module, inputs: tuple[Any, ...]) -> None:
        captured.append(inputs[0].detach().float().flatten(1).cpu())

    handle = head.register_forward_pre_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


@torch.no_grad()
def collect_from_loader(
    model: torch.nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    head_prefix: str,
    device: torch.device | str,
    num_classes: int,
    cap_per_class: int = DEFAULT_CAP_PER_CLASS,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Features per class and in loader order, in float32 and eval mode."""
    per_class: list[list[np.ndarray]] = [[] for _ in range(num_classes)]
    counts = np.zeros(num_classes, dtype=np.int32)
    everything: list[np.ndarray] = []

    total = 0
    length = getattr(loader, "__len__", None)
    if length is not None:
        total = int(length())
    interval = max(1, total // 20) if total else 0
    started = time.monotonic()

    was_training = model.training
    model.eval()
    try:
        with features_of(model, head_prefix) as captured:
            for number, (images, targets) in enumerate(loader):
                if interval and number % interval == 0:
                    print(
                        f"  prototypes {number}/{total or '?'} "
                        f"({(time.monotonic() - started) / 60:.1f} min)",
                        flush=True,
                    )
                captured.clear()
                model(images.to(device))
                if not captured:
                    raise RuntimeError(
                        f"no features captured at {head_prefix!r}; the hook is on the wrong module"
                    )
                features = captured[-1].numpy()
                everything.append(features)
                for feature, target in zip(features, targets.numpy(), strict=True):
                    if counts[target] < cap_per_class:
                        per_class[target].append(feature)
                        counts[target] += 1
    finally:
        model.train(was_training)

    dim = everything[0].shape[1] if everything else 0
    stacked = [
        np.stack(rows) if rows else np.empty((0, dim), dtype=np.float32) for rows in per_class
    ]
    return stacked, (np.concatenate(everything) if everything else np.empty((0, dim), np.float32))


def fit_from_loaders(
    model: torch.nn.Module,
    train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    dev_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    head_prefix: str,
    device: torch.device | str,
    class_ids: tuple[int, ...],
    state_dict_sha256: str,
    shrinkage: float = DEFAULT_SHRINKAGE,
    cap_per_class: int = DEFAULT_CAP_PER_CLASS,
    input_mode: str = "aabb",
    canvas: int = 768,
    input_color: str = "rgb",
    fitted_at: str = "",
    code_commit: str | None = None,
) -> dict[str, Any]:
    """Fit on train, calibrate on dev, return the checkpoint record."""
    by_class, _ = collect_from_loader(
        model,
        train_loader,
        head_prefix=head_prefix,
        device=device,
        num_classes=len(class_ids),
        cap_per_class=cap_per_class,
    )
    prototypes = fit(by_class, shrinkage)

    _, dev_features = collect_from_loader(
        model,
        dev_loader,
        head_prefix=head_prefix,
        device=device,
        num_classes=len(class_ids),
        cap_per_class=10**9,
    )
    chol = cholesky_factor(prototypes.precision).astype(np.float32)
    present = np.where(prototypes.present)[0]
    projected = (np.nan_to_num(prototypes.class_means[present]).astype(np.float64) @ chol).astype(
        np.float32
    )
    reference = (
        np.sort(score_projected(dev_features, chol, projected))
        if dev_features.size
        else np.empty(0, dtype=np.float32)
    )
    if not reference.size:
        logger.warning("no dev features: prototypes without a reference, p_valid unavailable")

    return blob(
        prototypes,
        class_ids=class_ids,
        id_scores_sorted=reference,
        state_dict_sha256=state_dict_sha256,
        shrinkage=shrinkage,
        cap_per_class=cap_per_class,
        input_mode=input_mode,
        canvas=canvas,
        input_color=input_color,
        fitted_at=fitted_at,
        code_commit=code_commit,
    )


def blob(
    prototypes: Prototypes,
    *,
    class_ids: tuple[int, ...],
    id_scores_sorted: np.ndarray,
    state_dict_sha256: str,
    shrinkage: float = DEFAULT_SHRINKAGE,
    cap_per_class: int = DEFAULT_CAP_PER_CLASS,
    input_mode: str = "aabb",
    canvas: int = 768,
    input_color: str = "rgb",
    fitted_at: str = "",
    code_commit: str | None = None,
) -> dict[str, Any]:
    """The `prototypes` record stored in the checkpoint.

    `state_dict_sha256` ties the prototypes to the backbone weights they were fitted on;
    the reader refuses a mismatch.
    """
    chol_l = cholesky_factor(prototypes.precision)
    present_idx = np.where(prototypes.present)[0].astype(np.int32)
    proj_means_present = (
        np.nan_to_num(prototypes.class_means[present_idx]).astype(np.float64) @ chol_l
    ).astype(np.float32)

    return {
        "schema_version": SCHEMA_VERSION,
        "kind": PROTOTYPE_KIND,
        "dim": int(prototypes.class_means.shape[1]),
        "n_classes": len(class_ids),
        "class_ids": list(class_ids),
        "present": prototypes.present,
        "class_means": prototypes.class_means,
        "precision": prototypes.precision,
        "chol_L": chol_l.astype(np.float32),
        "proj_means_present": proj_means_present,
        "present_idx": present_idx,
        "unit_means": prototypes.unit_means,
        "shrinkage": float(shrinkage),
        "cap_per_class": int(cap_per_class),
        "fit_split": "train",
        "input_mode": input_mode,
        "canvas_size": int(canvas),
        # The input colour the features were computed under. Inference uses the
        # prototypes of a grayscale model only if this says `gray`.
        "input_color": input_color,
        "feature_dtype": "float32",
        "autocast": False,
        "state_dict_sha256": state_dict_sha256,
        "fitted_at": fitted_at,
        "git_commit": code_commit,
        "id_scores_sorted": id_scores_sorted,
        "id_split": "dev",
        "n_id": int(id_scores_sorted.size),
    }
