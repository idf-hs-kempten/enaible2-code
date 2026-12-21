"""The closed vocabularies of the pipeline axes. `str` enums, so they serialise as plain names."""

from __future__ import annotations

from enum import Enum

# StrEnum is 3.11; the Jetson base image runs CPython 3.10.


class CropMode(str, Enum):
    """How an instance becomes a tensor. Determines the channel count."""

    AABB = "aabb"
    MASKED = "masked"
    RGBM = "rgbm"
    OBB = "obb"

    @property
    def channels(self) -> int:
        return 4 if self is CropMode.RGBM else 3

    @property
    def needs_mask(self) -> bool:
        return self in (CropMode.MASKED, CropMode.RGBM)


class BoxTransform(str, Enum):
    """Applied to the box before cropping."""

    IDENTITY = "identity"
    DILATE = "dilate"
    JITTER = "jitter"


class MaskTransform(str, Enum):
    """Applied to the mask after cropping."""

    IDENTITY = "identity"
    ERODE = "erode"
    DILATE = "dilate"
    FEATHER = "feather"
    DROPOUT = "dropout"
    NOISE = "noise"


class HeadKind(str, Enum):
    """Training objective of the classification head."""

    SOFTMAX = "softmax"
    ARCFACE = "arcface"
    SUBCENTER_ARCFACE = "subcenter_arcface"
    COSFACE = "cosface"
    SUPCON = "supcon"
    TRIPLET = "triplet"
    CIRCLE = "circle"

    @property
    def produces_embeddings(self) -> bool:
        """Every head but plain softmax is trained to produce a metric space."""
        return self is not HeadKind.SOFTMAX


class Superclass(str, Enum):
    """Coarse part type. Metadata and a SAM3 prompt, not a training target."""

    SCREW = "screw"
    WASHER = "washer"
    NUT = "nut"
