"""One loaded bundle: SAM3, crops, classifier, calibrated probabilities.

`Pipeline` is the GPU half of an inspection and knows nothing about sessions or the pool.
Probabilities use the temperature of the pool policy, since its thresholds were fitted on
exactly those. `Segmenter` is SAM3 alone, used for captures while no bundle is active.
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

from enaible2_core.calibration import softmax

if TYPE_CHECKING:
    from pathlib import Path

    from PIL import Image

    from enaible2_core.bundle import Bundle
    from inference.detector import Detector
    from inference.settings import ServiceSettings

logger = logging.getLogger(__name__)


@dataclass
class DetectedInstance:
    superclass: str
    box_xywh: tuple[float, float, float, float]
    score: float
    mask_coverage: float | None = None
    mask: np.ndarray | None = None
    """bool `[H, W]`; only kept where a caller needs it (captures)."""


@dataclass
class ShotAnalysis:
    detections: list[DetectedInstance]
    class_ids: tuple[int, ...]
    logits: np.ndarray
    """`[N, C]` float32, raw."""
    probabilities: np.ndarray
    """`[N, C]` float64, `softmax(logits / T)`; rows sum to 1."""
    temperature: float
    conf_score: np.ndarray | None = None
    p_valid: np.ndarray | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    image_size: tuple[int, int] = (0, 0)
    """(width, height)."""


class PipelineLike(Protocol):
    bundle_id: str
    device: str
    class_ids: tuple[int, ...]

    def detect(self, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]: ...

    def analyse(self, image: Image.Image, *, temperature: float) -> ShotAnalysis: ...

    def probe(self, image: Image.Image) -> None:
        """Run detector and classifier once on a fixed central box; raise on any failure."""
        ...

    def close(self) -> None: ...


class SegmenterLike(Protocol):
    device: str

    def detect(self, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]: ...

    def close(self) -> None: ...


def calibrated(logits: np.ndarray, temperature: float) -> np.ndarray:
    """The probabilities the pool expects."""
    if logits.shape[0] == 0:
        return np.zeros(logits.shape, dtype=np.float64)
    return softmax(logits, temperature)


class Pipeline:
    """SAM3 and classifier of one bundle on one device."""

    def __init__(self, bundle: Bundle, settings: ServiceSettings, *, device: str) -> None:
        from inference.classifier import load_classifier
        from inference.detector import Detector

        t0 = time.perf_counter()
        self.bundle_id = bundle.bundle_id
        self.device = device
        self.detector = Detector(
            bundle.sam3_path,
            bundle.sam3,
            device=device,
            compile_model=settings.sam3_compile,
            max_missing_fraction=settings.sam3_max_missing_fraction,
            verify_hash=settings.verify_sam3_hash,
            cross_category_nms=settings.cross_category_nms,
        )
        try:
            self.classifier = load_classifier(
                bundle.classifier_path,
                device=device,
                load_prototypes=settings.conf_score_enabled,
                expected_sha256=bundle.manifest.state_dict_sha256,
                batch_size=settings.classifier_batch_size,
            )
        except Exception:
            self.detector.close()
            raise
        table = tuple(int(c) for c in bundle.classes.class_ids)
        if tuple(self.classifier.class_ids) != table:
            self.close()
            raise RuntimeError(
                "classes.json lists another column order than the classifier "
                f"({table[:5]}… vs {self.classifier.class_ids[:5]}…)"
            )
        self.class_ids = table
        logger.info("pipeline for %s ready on %s in %.1fs", self.bundle_id, device, time.perf_counter() - t0)

    def detect(self, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]:
        return _detect(self.detector, image)

    def probe(self, image: Image.Image) -> None:
        self.detector.detect(image)
        width, height = image.size
        side = max(1.0, min(width, height) / 4)
        box = ((width - side) / 2, (height - side) / 2, side, side)
        out = self.classifier.classify(np.asarray(image.convert("RGB")), [box])
        if out.logits.shape != (1, len(self.class_ids)) or not np.all(np.isfinite(out.logits)):
            raise RuntimeError(f"classifier probe returned logits of shape {out.logits.shape}")

    def analyse(self, image: Image.Image, *, temperature: float) -> ShotAnalysis:
        detections, timings = self.detect(image)
        array = np.asarray(image.convert("RGB"))
        out = self.classifier.classify(array, [d.box_xywh for d in detections])
        timings.update(out.timings_ms)
        t0 = time.perf_counter()
        probabilities = calibrated(out.logits, temperature)
        timings["softmax_ms"] = 1000.0 * (time.perf_counter() - t0)
        for d in detections:
            d.mask = None  # a 12 Mpx bool mask per instance is not kept past the crop
        return ShotAnalysis(
            detections=detections,
            class_ids=self.class_ids,
            logits=out.logits,
            probabilities=probabilities,
            temperature=temperature,
            conf_score=out.conf_score,
            p_valid=out.p_valid,
            timings_ms=timings,
            image_size=image.size,
        )

    def close(self) -> None:
        """Free the GPU memory of this pipeline."""
        detector = getattr(self, "detector", None)
        if detector is not None:
            detector.close()
        self.detector = None  # type: ignore[assignment]
        self.classifier = None  # type: ignore[assignment]
        _empty_cache()


class Segmenter:
    """SAM3 alone, from a configured checkpoint with the core's default operating point."""

    def __init__(self, checkpoint: Path, settings: ServiceSettings, *, device: str) -> None:
        from enaible2_core.bundle.manifest import Sam3Ref, SuperclassPoint
        from enaible2_core.sam3.detector import DEFAULT_OPERATING_POINT
        from inference.detector import Detector

        ref = Sam3Ref(
            checkpoint=str(checkpoint),
            sha256="",
            tag=checkpoint.name,
            operating_point={
                name: SuperclassPoint(conf=conf, nms=nms)
                for name, (conf, nms) in DEFAULT_OPERATING_POINT.items()
            },
        )
        self.device = device
        self.detector = Detector(
            checkpoint,
            ref,
            device=device,
            compile_model=settings.sam3_compile,
            max_missing_fraction=settings.sam3_max_missing_fraction,
            verify_hash=False,
            cross_category_nms=settings.cross_category_nms,
        )
        logger.info("SAM3 %s loaded for teach-in captures (no active bundle)", checkpoint.name)

    def detect(self, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]:
        return _detect(self.detector, image)

    def close(self) -> None:
        detector = getattr(self, "detector", None)
        if detector is not None:
            detector.close()
        self.detector = None  # type: ignore[assignment]
        _empty_cache()


def _detect(detector: Detector, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]:
    t0 = time.perf_counter()
    raw = detector.detect(image)
    timings = {"detect_ms": 1000.0 * (time.perf_counter() - t0)}
    detections = [
        DetectedInstance(
            superclass=d.superclass,
            box_xywh=tuple(float(v) for v in d.box_xywh),  # type: ignore[arg-type]
            score=float(d.score),
            mask_coverage=float(d.mask_coverage),
            mask=d.mask,
        )
        for d in raw
    ]
    return detections, timings


def _empty_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - best effort
        logger.debug("empty_cache failed", exc_info=True)
