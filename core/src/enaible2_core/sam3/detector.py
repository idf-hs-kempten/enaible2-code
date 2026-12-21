"""The SAM3 detector: one text prompt per superclass.

Importing SAM3 enables TF32 globally; wrap detection in `enaible2_core.sam3.isolated()` when
training runs in the same process.
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from enaible2_core.sam3 import compat, source
from enaible2_core.sam3.defaults import DEFAULT_CATEGORIES as DEFAULT_CATEGORIES
from enaible2_core.sam3.defaults import DEFAULT_OPERATING_POINT as DEFAULT_OPERATING_POINT

logger = logging.getLogger(__name__)

bpe_vocab_path = source.bpe_vocab_path


Thresholds = float | dict[str, float]
"""One value for all categories, or one per category."""


def _per_category(value: Thresholds, categories: list[str], what: str) -> dict[str, float]:
    """One threshold per category. A mapping must name every category."""
    if isinstance(value, (int, float)):
        return {name: float(value) for name in categories}
    missing = [name for name in categories if name not in value]
    if missing:
        raise ValueError(f"{what} missing for {missing}; given for {sorted(value)}")
    return {name: float(value[name]) for name in categories}


_STATE_KEYS = ("model", "state_dict", "model_state_dict")
"""Keys under which a checkpoint may carry its state dict."""


def _state_dict_of(ckpt: Any) -> dict[str, Any]:
    """The state dict of a wrapped training checkpoint or a flat released one."""
    if not isinstance(ckpt, dict):
        raise ValueError(f"checkpoint is not a dict but {type(ckpt).__name__}")
    for key in _STATE_KEYS:
        inner = ckpt.get(key)
        if isinstance(inner, dict) and inner:
            return inner
    if all(hasattr(value, "shape") for value in ckpt.values()):
        return ckpt
    raise ValueError(
        f"no state dict in checkpoint: neither under {list(_STATE_KEYS)} nor flat. "
        f"Top-level keys: {sorted(ckpt)[:8]}"
    )


def _strip_prefix(state: dict[str, Any]) -> dict[str, Any]:
    """Keep only keys with `prefix`, without it (drops the tracker weights of a full SAM3 checkpoint)."""
    for prefix in ("module.", "detector."):
        if any(key.startswith(prefix) for key in state):
            return {
                key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)
            }
    return state


@dataclass
class Detection:
    """One detected instance."""

    superclass: str  # the SAM3 prompt that produced it
    box_xywh: tuple[int, int, int, int]  # COCO [x, y, w, h] px, the classifier crop window
    box_xyxy: tuple[int, int, int, int]  # [x0, y0, x1, y1] px
    score: float
    mask: np.ndarray  # bool [H, W]
    # Fraction of the crop window the mask fills, in [0, 1]. A part only partially inside
    # its box leaves the box sparsely filled; reported alongside the classifier confidence.
    mask_coverage: float = 0.0


def _mask_iou_nms(masks: list[np.ndarray], thresh: float) -> list[int]:
    """Greedy mask-IoU NMS; returns kept indices in input order."""
    keep: list[int] = []
    suppressed: set[int] = set()
    for i in range(len(masks)):
        if i in suppressed:
            continue
        keep.append(i)
        for j in range(i + 1, len(masks)):
            if j in suppressed:
                continue
            a, b = masks[i], masks[j]
            u = (a | b).sum()
            if u > 0 and (a & b).sum() / u > thresh:
                suppressed.add(j)
    return keep


def _box_from_mask(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if not len(rows) or not len(cols):
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def _mask_coverage(mask: np.ndarray, box_xyxy: tuple[int, int, int, int]) -> float:
    """Filled fraction of the box, in (0, 1]."""
    x0, y0, x1, y1 = box_xyxy
    area = (x1 - x0 + 1) * (y1 - y0 + 1)
    if area <= 0:
        return 0.0
    return float(mask[y0 : y1 + 1, x0 : x1 + 1].sum()) / float(area)


class Sam3Detector:
    """Loads a fine-tuned SAM3 image model and detects fastener instances by text prompt."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        bpe_path: str | Path,
        device: str = "cuda",
        resolution: int = 1008,
        confidence_threshold: Thresholds | None = None,
        nms_iou_thresh: Thresholds | None = None,
        categories: list[str] | None = None,
        compile_model: bool = False,
        allow_cpu_fallback: bool = True,
        max_missing_fraction: float | None = None,
    ) -> None:
        """`allow_cpu_fallback=False` raises when CUDA is unavailable; `max_missing_fraction`
        refuses checkpoints that leave too many parameters unset (see `load_report`).
        """
        source.ensure_importable()
        compat.apply()
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        if device.startswith("cuda") and not torch.cuda.is_available():
            if not allow_cpu_fallback:
                raise RuntimeError(f"device {device!r} requested but CUDA is not available")
            logger.warning("CUDA not available; SAM3 runs on the CPU")
            device = "cpu"
        self.device = torch.device(device)
        index: int | None = self.device.index
        if self.device.type == "cuda" and index is None:
            # Bare "cuda" means the current device; set_device below needs an index.
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.categories = categories or DEFAULT_CATEGORIES
        if confidence_threshold is None:
            confidence_threshold = {
                name: point[0] for name, point in DEFAULT_OPERATING_POINT.items()
            }
        if nms_iou_thresh is None:
            nms_iou_thresh = {name: point[1] for name, point in DEFAULT_OPERATING_POINT.items()}
        self.confidence_by_category = _per_category(
            confidence_threshold, self.categories, "confidence threshold"
        )
        self.nms_by_category = _per_category(nms_iou_thresh, self.categories, "NMS threshold")
        if self.device.type == "cuda":
            # SAM3 creates tensors with bare `.cuda()` / `device="cuda"`, i.e. on the
            # current device, and keeps some of them (positional encodings) from build
            # time. Selecting the device before building keeps everything on one GPU.
            # This is process state; `sam3.isolated()` restores it afterwards.
            torch.cuda.set_device(self.device)

        t0 = time.time()
        model = build_sam3_image_model(
            bpe_path=str(bpe_path),
            checkpoint_path=None,
            load_from_HF=False,
            compile=compile_model,
        )
        ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        state = _state_dict_of(ckpt)
        del ckpt
        gc.collect()
        state = _strip_prefix(state)
        report = model.load_state_dict(state, strict=False)
        loaded = len(model.state_dict()) - len(report.missing_keys)
        if loaded == 0:
            raise ValueError(
                f"{checkpoint_path}: not a single model parameter was set "
                f"({len(state)} tensors in checkpoint, {len(model.state_dict())} in model). "
                "This is not a SAM3 detector checkpoint; with strict=False the model would "
                "silently keep random weights"
            )
        self.load_report = {
            "loaded": loaded,
            "total": len(model.state_dict()),
            "missing": len(report.missing_keys),
            "unexpected": len(report.unexpected_keys),
        }
        if max_missing_fraction is not None and len(
            report.missing_keys
        ) > max_missing_fraction * len(model.state_dict()):
            raise ValueError(
                f"{checkpoint_path}: {len(report.missing_keys)} of {len(model.state_dict())} "
                f"parameters missing from checkpoint (limit {max_missing_fraction:.1%})"
            )
        logger.info(
            "SAM3 checkpoint: %d/%d parameters set, %d missing, %d unused in checkpoint",
            loaded,
            len(model.state_dict()),
            len(report.missing_keys),
            len(report.unexpected_keys),
        )
        del state
        gc.collect()
        model.eval()
        # The builder moves the model with a bare `model.cuda()`; move it explicitly so a
        # non-default device is honoured.
        model.to(self.device)
        self.model = model
        self.processor = Sam3Processor(
            model=model,
            resolution=resolution,
            device=self.device,
            confidence_threshold=min(self.confidence_by_category.values()),
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            logger.info(
                "SAM3 loaded in %.1fs; VRAM allocated %.2f GB",
                time.time() - t0,
                torch.cuda.memory_allocated() / 1e9,
            )
        else:
            logger.info("SAM3 loaded in %.1fs (cpu)", time.time() - t0)

    @torch.inference_mode()
    def detect(self, image: Image.Image, cross_category_nms: bool = False) -> list[Detection]:
        """Detect all fastener instances in an RGB image, with NMS per category."""
        image = image.convert("RGB")
        autocast = torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        )
        with autocast:
            img_state = self.processor.set_image(image)
            detections: list[Detection] = []
            for cat in self.categories:
                self.processor.reset_all_prompts(img_state)
                img_state = self.processor.set_text_prompt(cat, img_state)

                raw_masks = img_state.get("masks")
                if raw_masks is None or len(raw_masks) == 0:
                    continue
                masks = [m.squeeze().cpu().numpy().astype(bool) for m in raw_masks]
                scores = self._scores_for(img_state, len(masks))

                floor = self.confidence_by_category[cat]
                kept = [i for i in range(len(masks)) if float(scores[i]) >= floor]
                masks = [masks[i] for i in kept]
                scores = scores[kept] if len(kept) else scores[:0]

                for idx in _mask_iou_nms(masks, self.nms_by_category[cat]):
                    box = _box_from_mask(masks[idx])
                    if box is None:
                        continue
                    x0, y0, x1, y1 = box
                    detections.append(
                        Detection(
                            superclass=cat,
                            box_xywh=(x0, y0, x1 - x0 + 1, y1 - y0 + 1),
                            box_xyxy=(x0, y0, x1, y1),
                            score=float(scores[idx]),
                            mask=masks[idx],
                            mask_coverage=_mask_coverage(masks[idx], box),
                        )
                    )
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        if cross_category_nms and detections:
            detections = self._global_nms(detections)
        return detections

    def _global_nms(self, detections: list[Detection]) -> list[Detection]:
        """Deduplicate across categories by mask IoU, using the largest per-category threshold."""
        order = sorted(range(len(detections)), key=lambda i: detections[i].score, reverse=True)
        masks = [detections[i].mask for i in order]
        kept_local = _mask_iou_nms(masks, max(self.nms_by_category.values()))
        return [detections[order[i]] for i in kept_local]

    @staticmethod
    def _scores_for(img_state: dict[str, Any], n: int) -> np.ndarray:
        raw = img_state.get("scores")
        if raw is None:
            return np.ones(n, dtype=np.float32)
        # .float(): scores are bf16 under autocast, and numpy() rejects bf16.
        arr = raw.detach().cpu().float().numpy() if hasattr(raw, "detach") else np.asarray(raw)
        arr = arr.reshape(-1).astype(np.float32)
        if arr.shape[0] != n:  # tolerate shape drift across SAM3 versions
            return np.ones(n, dtype=np.float32)
        return arr
