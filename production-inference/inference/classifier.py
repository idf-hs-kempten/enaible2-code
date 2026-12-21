"""Inference-only crop classifier, rebuilt from a core checkpoint blob.

The blob's `ModelSpec` says how to rebuild the torchvision network, which class each output
column means and how crops are made. Weights always come from the blob, never from a download.
Crops use `enaible2_core.geometry.extract`, the same code as training. Features for the crop
confidence are taken with the same forward hook as when the prototypes were fitted. Runs in
fp32 without autocast, as the pool is calibrated on fp32 logits.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn

from enaible2_core.artifacts import state_dict_sha256
from enaible2_core.artifacts import verify as verify_artifact_name
from enaible2_core.contracts import BBox, CropMode, Instance
from enaible2_core.contracts.instances import PreprocSpec
from enaible2_core.geometry import CropSpec, extract
from enaible2_core.modelspec import ModelSpec, spec_of
from enaible2_core.modelspec.color import wrap_for_color
from inference.prototypes import PROTO_KEY, Prototypes

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GLOBAL_REFERENCE = (768, 768)
"""Reference size of `global` scaling. Not part of `PreprocSpec`, so it is fixed here; it
must match the value the model was trained with."""

TORCHVISION_ARCHS = frozenset(
    {
        "convnext_tiny",
        "convnext_small",
        "convnext_base",
        "convnext_large",
        "efficientnet_b4",
        "resnet50",
    }
)
_STOCHASTIC_DEPTH_ARCHS = frozenset(a for a in TORCHVISION_ARCHS if a.startswith("convnext"))


class ClassifierLoadError(RuntimeError):
    pass


# ------------------------------------------------------------------ building


def crop_spec_for(preprocessing: PreprocSpec, input_mode: CropMode = CropMode.AABB) -> CropSpec:
    """The core crop spec of an evaluation crop for this checkpoint."""
    canvas = (int(preprocessing.canvas[0]), int(preprocessing.canvas[1]))
    scaling = preprocessing.scaling
    if scaling not in ("pad", "fit", "global"):
        raise ClassifierLoadError(f"unknown crop scaling {scaling!r}")
    return CropSpec(
        crop_mode=input_mode,
        canvas=canvas,
        scaling=scaling,  # type: ignore[arg-type]
        reference=GLOBAL_REFERENCE if scaling == "global" else canvas,
        interpolation=preprocessing.interpolation,
    )


def _replace_last_linear(head: nn.Module, num_classes: int) -> nn.Linear:
    if isinstance(head, nn.Linear):
        raise ClassifierLoadError("expected a sequential head")
    if not isinstance(head, nn.Sequential):
        raise ClassifierLoadError(f"unsupported head type {type(head).__name__}")
    for index in range(len(head) - 1, -1, -1):
        layer = head[index]
        if isinstance(layer, nn.Linear):
            new = nn.Linear(layer.in_features, num_classes)
            head[index] = new
            return new
    raise ClassifierLoadError("the head carries no linear layer")


def build_torchvision(spec: ModelSpec) -> tuple[nn.Module, nn.Module, int]:
    """Return `(model, head_module, feature_dim)` for a torchvision spec, without weights."""
    from torchvision import models

    if spec.source != "torchvision":
        raise ClassifierLoadError(
            f"source {spec.source!r} is not buildable on the station (torchvision only)"
        )
    if spec.arch not in TORCHVISION_ARCHS:
        raise ClassifierLoadError(f"arch {spec.arch!r} is not supported; known: {sorted(TORCHVISION_ARCHS)}")
    if spec.fusion != "none":
        raise ClassifierLoadError(f"fusion={spec.fusion} is not supported on the station")
    if spec.head.kind.produces_embeddings:
        raise ClassifierLoadError(f"head={spec.head.kind.value} is not a softmax head")
    if spec.input_mode.channels != 3:
        raise ClassifierLoadError(f"input_mode={spec.input_mode.value} needs masks; aabb only")
    kwargs: dict[str, Any] = {}
    if spec.stochastic_depth_prob is not None:
        if spec.arch not in _STOCHASTIC_DEPTH_ARCHS:
            raise ClassifierLoadError(f"stochastic_depth_prob set for {spec.arch}")
        kwargs["stochastic_depth_prob"] = spec.stochastic_depth_prob
    factory = getattr(models, spec.arch)
    model = cast(nn.Module, factory(weights=None, **kwargs))
    if spec.arch == "resnet50":
        fc = cast(nn.Linear, model.fc)
        model.fc = nn.Linear(fc.in_features, spec.num_classes)
        return model, model.fc, fc.in_features
    head = cast(nn.Module, model.classifier)
    linear = _replace_last_linear(head, spec.num_classes)
    return model, head, linear.in_features


# ------------------------------------------------------------------ inference


@dataclass
class ClassifierOutput:
    logits: np.ndarray
    """`[N, C]` float32, columns in `class_ids` order. Temperature NOT applied."""
    conf_score: np.ndarray | None = None
    p_valid: np.ndarray | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Classifier:
    model: nn.Module
    head: nn.Module
    feature_dim: int
    class_ids: tuple[int, ...]
    crop_spec: CropSpec
    mean: tuple[float, ...]
    std: tuple[float, ...]
    device: torch.device
    arch: str
    state_dict_sha256: str
    prototypes: Prototypes | None = None
    batch_size: int = 32

    def __post_init__(self) -> None:
        self._mean = torch.tensor(self.mean, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)
        self._std = torch.tensor(self.std, dtype=torch.float32, device=self.device).view(1, -1, 1, 1)

    @property
    def num_classes(self) -> int:
        return len(self.class_ids)

    def crop(self, image: np.ndarray, box_xywh: Sequence[float]) -> torch.Tensor:
        """uint8 CHW crop of one COCO `xywh` box on the checkpoint's canvas."""
        x, y, w, h = (float(v) for v in box_xywh)
        instance = Instance(bbox=BBox(x1=x, y1=y, x2=x + w, y2=y + h), source="sam3")
        return extract(image, instance, self.crop_spec).tensor

    @torch.no_grad()
    def forward_crops(self, crops: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """uint8 `[N, 3, H, W]` to `(logits [N, C], features [N, D])`, fp32 on the device."""
        captured: list[torch.Tensor] = []

        def hook(_module: nn.Module, inputs: tuple[Any, ...]) -> None:
            captured.append(inputs[0].detach().float().flatten(1))

        handle = self.head.register_forward_pre_hook(hook)
        try:
            batch = crops.to(self.device, non_blocking=True).float().div_(255.0)
            batch = (batch - self._mean) / self._std
            logits = self.model(batch).float()
        finally:
            handle.remove()
        return logits, captured[0]

    @torch.no_grad()
    def classify(self, image: np.ndarray, boxes: Sequence[Sequence[float]]) -> ClassifierOutput:
        """Crop and classify every box of one HWC uint8 RGB image."""
        timings: dict[str, float] = {}
        if not boxes:
            return ClassifierOutput(
                logits=np.zeros((0, self.num_classes), dtype=np.float32),
                conf_score=None if self.prototypes is None else np.zeros(0, np.float32),
                p_valid=None,
                timings_ms={"crop_ms": 0.0, "classify_ms": 0.0},
            )
        t0 = time.perf_counter()
        crops = [self.crop(image, box) for box in boxes]
        timings["crop_ms"] = 1000.0 * (time.perf_counter() - t0)

        t1 = time.perf_counter()
        logits_parts: list[np.ndarray] = []
        conf_parts: list[np.ndarray] = []
        conf_ms = 0.0
        for start in range(0, len(crops), max(1, self.batch_size)):
            batch = torch.stack(crops[start : start + self.batch_size])
            logits, features = self.forward_crops(batch)
            logits_parts.append(logits.cpu().numpy().astype(np.float32))
            if self.prototypes is not None:
                t2 = time.perf_counter()
                conf_parts.append(self.prototypes.score(features))
                conf_ms += 1000.0 * (time.perf_counter() - t2)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        timings["classify_ms"] = 1000.0 * (time.perf_counter() - t1)
        conf = np.concatenate(conf_parts) if conf_parts else None
        p_valid = self.prototypes.to_p_valid(conf) if (self.prototypes and conf is not None) else None
        if conf is not None:
            timings["conf_score_ms"] = conf_ms
        return ClassifierOutput(
            logits=np.concatenate(logits_parts), conf_score=conf, p_valid=p_valid, timings_ms=timings
        )


# ------------------------------------------------------------------ loading


PROTO_COLOR_KEY = "input_color"
"""Colour mode the prototypes were fitted under; missing on a gray model means colour features."""


def _prototypes_match_color(blob: dict[str, Any], color: str, target: Path) -> bool:
    """Whether the blob's prototypes fit the model's colour mode.

    For a gray model, colour prototypes would give wrong scores without any error, so they are
    skipped (no `p_valid`, which the decision does not use anyway).
    """
    proto = blob.get(PROTO_KEY)
    if color == "rgb" or not isinstance(proto, dict):
        return True
    if proto.get(PROTO_COLOR_KEY) == color:
        return True
    logger.warning(
        "%s: prototypes were not fitted under input colour %r; conf_score/p_valid disabled",
        target.name,
        color,
    )
    return False


def load_classifier(
    path: str | Path,
    device: str | torch.device = "cuda",
    *,
    load_prototypes: bool = True,
    verify_prototype_hash: bool = True,
    expected_sha256: str | None = None,
    batch_size: int = 32,
) -> Classifier:
    """Rebuild a classifier from a core blob on `device`.

    Refuses the load if the weights do not hash to `expected_sha256`.
    """
    target = Path(path)
    dev = torch.device(device)
    blob: dict[str, Any] = torch.load(str(target), map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or "state_dict" not in blob:
        raise ClassifierLoadError(f"{target} is not a classifier blob")
    # A file name contradicting the blob's arch is refused.
    verify_artifact_name(target, blob, strict=True)
    state = blob["state_dict"]
    actual_hash = state_dict_sha256(state)
    if expected_sha256 is not None and actual_hash != expected_sha256.removeprefix("sha256:"):
        raise ClassifierLoadError(
            f"{target}: weights hash {actual_hash[:12]}… does not match the bundle ({expected_sha256[:12]}…)"
        )

    if "spec" not in blob:
        raise ClassifierLoadError(f"{target} has no model spec")
    try:
        spec = spec_of(blob, name=target.name)
    except ValueError as error:
        raise ClassifierLoadError(str(error)) from error
    model, head, feature_dim = build_torchvision(spec)
    class_ids = tuple(int(c) for c in spec.class_ids)
    crop = crop_spec_for(spec.preprocessing, spec.input_mode)
    mean, std = tuple(spec.preprocessing.mean), tuple(spec.preprocessing.std)
    arch = spec.arch
    color = spec.preprocessing.color

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise ClassifierLoadError(f"{target}: weights do not fit the declared model: {error}") from error
    if color != "rgb":
        # After the weights: the stage is parameterless and shifts every state-dict key.
        # `head` stays the same module object, so the feature hook sees gray features.
        model = wrap_for_color(model, spec.preprocessing)
    model.to(dev).eval()

    prototypes = None
    if load_prototypes and not _prototypes_match_color(blob, color, target):
        load_prototypes = False
    if load_prototypes:
        prototypes = Prototypes.from_blob(
            blob,
            feature_dim=feature_dim,
            class_ids=class_ids,
            device=str(dev),
            verify_hash=verify_prototype_hash,
            weights_sha256=actual_hash,
        )
    logger.info(
        "classifier %s: arch=%s color=%s classes=%d crop=%s/%s canvas=%s device=%s sha=%s… prototypes=%s",
        target.name,
        arch,
        color,
        len(class_ids),
        crop.crop_mode.value,
        crop.scaling,
        crop.canvas,
        dev,
        actual_hash[:12],
        "yes" if prototypes else "no",
    )
    return Classifier(
        model=model,
        head=head,
        feature_dim=feature_dim,
        class_ids=class_ids,
        crop_spec=crop,
        mean=mean,
        std=std,
        device=dev,
        arch=arch,
        state_dict_sha256=actual_hash,
        prototypes=prototypes,
        batch_size=batch_size,
    )
