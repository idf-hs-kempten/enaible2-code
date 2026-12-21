"""What a detector emits, what a classifier adds, and what geometry hands to a model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from enaible2_core.contracts.enums import CropMode
from enaible2_core.contracts.shapes import BBox, OrientedBox, RLEMask

if TYPE_CHECKING:  # torch is not a core dependency; see README
    import torch

Image = npt.NDArray[np.uint8]
"""HWC, RGB, uint8. One array type through the whole pipeline, so nobody has to ask
whether a given function wants BGR, a PIL image or a normalised tensor."""

PROB_SUM_TOLERANCE = 1e-5


class Instance(BaseModel):
    """One detected object, before classification."""

    model_config = ConfigDict(frozen=True)

    bbox: BBox
    mask: RLEMask | None = None
    obb: OrientedBox | None = None
    score: float | None = None
    source: str
    """Detector name. Provenance: a crop's meaning depends on it."""


class ClassifiedInstance(Instance):
    """An instance with a class posterior; `probs` and `class_ids` are parallel."""

    probs: tuple[float, ...]
    class_ids: tuple[int, ...]

    @model_validator(mode="after")
    def _posterior_is_well_formed(self) -> ClassifiedInstance:
        if len(self.probs) != len(self.class_ids):
            raise ValueError(f"{len(self.probs)} probabilities for {len(self.class_ids)} classes")
        if not self.probs:
            raise ValueError("empty posterior: a classifier with no classes cannot decide")
        if len(set(self.class_ids)) != len(self.class_ids):
            raise ValueError("class_ids contain duplicates")
        if any(p < 0.0 for p in self.probs):
            raise ValueError("negative probability")
        total = math.fsum(self.probs)
        if abs(total - 1.0) > PROB_SUM_TOLERANCE:
            raise ValueError(f"probabilities sum to {total}, not 1")
        return self

    def prob_of(self, class_id: int) -> float:
        """Probability of one class. Raises for a class this model does not know:
        returning 0.0 would make an unknown class indistinguishable from an impossible one."""
        try:
            return self.probs[self.class_ids.index(class_id)]
        except ValueError:
            raise KeyError(
                f"class {class_id} is not among this model's {len(self.class_ids)}"
            ) from None


@dataclass(frozen=True)
class Crop:
    """A model-ready tensor plus the geometry it came from. `truncated` marks crops larger than the canvas."""

    tensor: torch.Tensor
    crop_mode: CropMode
    canvas: tuple[int, int]
    source_size: tuple[int, int]
    """Size after clipping to the image, before padding to the canvas."""
    padded: bool
    truncated: bool
    interpolation: str | None = None
    """Set exactly when the crop was resampled: `obb` always, and any mode
    under `scaling="fit"`. `None` otherwise, and the check below keeps the two in step."""
    scaled: bool = False
    """Whether the patch was scaled to the canvas rather than padded."""

    def __post_init__(self) -> None:
        resamples = self.crop_mode is CropMode.OBB or self.scaled
        if not resamples and self.interpolation is not None:
            raise ValueError(
                f"{self.crop_mode.value} without scaling does not resample, so it cannot "
                "record an interpolation"
            )
        if resamples and self.interpolation is None:
            raise ValueError(f"{self.crop_mode.value} resampled but records no interpolation")


class PreprocSpec(BaseModel):
    """Photometry and normalisation, stored with the checkpoint."""

    model_config = ConfigDict(frozen=True)

    mean: tuple[float, ...]
    std: tuple[float, ...]
    canvas: tuple[int, int]
    interpolation: str = "bilinear"
    scaling: str = "pad"
    """How the patch reached the canvas: `pad` (no scaling) or `fit`."""
    channels: int = Field(ge=3, le=4)
    color: Literal["rgb", "gray"] = "rgb"
    """Input colour: `gray` means BT.601 luma on all three channels (`modelspec.color`)."""

    @model_validator(mode="after")
    def _consistent(self) -> PreprocSpec:
        if len(self.mean) != len(self.std):
            raise ValueError(f"{len(self.mean)} means but {len(self.std)} standard deviations")
        if len(self.mean) != self.channels:
            raise ValueError(
                f"{len(self.mean)} normalisation constants for {self.channels} channels"
            )
        if any(s <= 0.0 for s in self.std):
            raise ValueError("a standard deviation of zero would divide by zero")
        return self
