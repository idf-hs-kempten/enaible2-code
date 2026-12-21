"""SAM3 as the bundle describes it in `sam3.ref.json`.

On top of `enaible2_core.sam3.Sam3Detector` this checks the checkpoint hash, refuses a load
with too many missing parameters and never falls back to the CPU on its own. Loading and
detection run inside `sam3.numerics.isolated()`, so SAM3's TF32 setting does not reach the
classifier.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from enaible2_core.bundle.io import sha256_file
from enaible2_core.bundle.manifest import Sam3Ref

if TYPE_CHECKING:
    from PIL import Image

    from enaible2_core.sam3 import Detection, Sam3Detector

logger = logging.getLogger(__name__)

CATEGORY_ORDER = ("screw", "washer", "nut")


class DetectorLoadError(RuntimeError):
    """The SAM3 checkpoint cannot be loaded as the bundle describes it."""


def resolve_bpe_path() -> Path:
    """The BPE vocabulary of the SAM3 checkout found by `enaible2_core.sam3.source`."""
    from enaible2_core.sam3 import source

    try:
        path = source.bpe_vocab_path()
    except ModuleNotFoundError as error:
        raise DetectorLoadError(str(error)) from error
    if not path.is_file():
        raise DetectorLoadError(
            f"SAM3 BPE vocabulary {path} not found; run core/scripts/fetch_sam3.sh or set {source.ENV_VAR}"
        )
    return path


def operating_point(ref: Sam3Ref) -> tuple[list[str], dict[str, float], dict[str, float]]:
    """Categories in prompt order, and the bundle's confidence and NMS per superclass."""
    if not ref.operating_point:
        raise DetectorLoadError("sam3.ref.json names no operating point")
    known = [c for c in CATEGORY_ORDER if c in ref.operating_point]
    categories = known + [c for c in ref.operating_point if c not in known]
    conf = {c: float(ref.operating_point[c].conf) for c in categories}
    nms = {c: float(ref.operating_point[c].nms) for c in categories}
    return categories, conf, nms


class Detector:
    def __init__(
        self,
        checkpoint: Path,
        ref: Sam3Ref,
        *,
        device: str,
        compile_model: bool = False,
        max_missing_fraction: float = 0.02,
        verify_hash: bool = True,
        cross_category_nms: bool = False,
    ) -> None:
        import torch

        from enaible2_core.sam3 import Sam3Detector, isolated

        if not checkpoint.is_file():
            raise DetectorLoadError(f"SAM3 checkpoint {checkpoint} is missing")
        if verify_hash:
            actual = sha256_file(checkpoint)
            expected = ref.sha256 if ref.sha256.startswith("sha256:") else f"sha256:{ref.sha256}"
            if actual != expected:
                raise DetectorLoadError(
                    f"SAM3 checkpoint {checkpoint.name} does not match the bundle "
                    f"({actual[:19]}… != {expected[:19]}…)"
                )
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise DetectorLoadError("CUDA requested for SAM3 but not available")
        categories, conf, nms = operating_point(ref)
        self.categories = categories
        self.confidence = conf
        self.nms = nms
        self.resolution = ref.resolution
        self.cross_category_nms = cross_category_nms
        self.tag = ref.tag or checkpoint.name
        bpe = resolve_bpe_path()
        with isolated():
            self._impl: Sam3Detector = Sam3Detector(
                checkpoint_path=checkpoint,
                bpe_path=bpe,
                device=device,
                resolution=ref.resolution,
                confidence_threshold=conf,
                nms_iou_thresh=nms,
                categories=categories,
                compile_model=compile_model,
                allow_cpu_fallback=False,
            )
        report = getattr(self._impl, "load_report", None)
        if not report:
            raise DetectorLoadError("SAM3 did not report its checkpoint load; refusing to guess")
        loaded, total, missing = int(report["loaded"]), int(report["total"]), int(report["missing"])
        unused = int(report.get("unexpected", 0))
        fraction = missing / max(1, total)
        logger.info(
            "SAM3 %s: %d/%d parameters loaded, %d missing (%.2f%%), %d unused checkpoint keys",
            self.tag,
            loaded,
            total,
            missing,
            100 * fraction,
            unused,
        )
        if fraction > max_missing_fraction:
            self.close()
            raise DetectorLoadError(
                f"SAM3 checkpoint leaves {missing}/{total} parameters ({fraction:.1%}) "
                f"unloaded, more than the tolerated {max_missing_fraction:.1%}"
            )
        self.device = str(self._impl.device)
        self.missing = missing

    def detect(self, image: Image.Image) -> list[Detection]:
        from enaible2_core.sam3 import isolated

        with isolated():
            return self._impl.detect(image, cross_category_nms=self.cross_category_nms)

    def close(self) -> None:
        impl = getattr(self, "_impl", None)
        if impl is not None:
            impl.model = None
            impl.processor = None
            self._impl = None  # type: ignore[assignment]
