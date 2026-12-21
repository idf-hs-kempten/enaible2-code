"""The parameters of one crop: crop mode, box transform and mask transform, combined freely."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from enaible2_core.contracts.enums import BoxTransform, CropMode, MaskTransform

Scaling = Literal["pad", "fit", "global"]
"""How a crop is placed on the canvas.

`pad` never scales (smaller crops are padded, larger ones centre-cropped), `fit` scales the
longer side to the canvas, `global` places the crop on the reference canvas and scales the
whole canvas by `canvas / reference`. The policy travels with the checkpoint.
"""

DEFAULT_CANVAS = (768, 768)


@dataclass(frozen=True)
class CropSpec:
    """Everything that decides what a crop looks like, apart from the pixels."""

    crop_mode: CropMode = CropMode.AABB
    box_transform: BoxTransform = BoxTransform.IDENTITY
    mask_transform: MaskTransform = MaskTransform.IDENTITY
    canvas: tuple[int, int] = DEFAULT_CANVAS
    """(height, width). Not a resize target (guarantee G1)."""
    scaling: Scaling = "pad"

    reference: tuple[int, int] = DEFAULT_CANVAS
    """Reference canvas for `scaling="global"`; ignored otherwise.

    The crop is placed on it, then scaled by `canvas / reference`.
    """
    dilate_pixels: float = 0.0
    jitter_pixels: float = 0.0
    mask_radius: int = 1
    """Structuring element radius for erode, dilate and feather."""
    dropout_fraction: float = 0.0
    noise_fraction: float = 0.0
    fill: int = 0
    interpolation: str = "bilinear"
    """Used by `obb` only; every other mode is resampling-free."""

    def __post_init__(self) -> None:
        if self.box_transform is BoxTransform.DILATE and self.dilate_pixels <= 0:
            raise ValueError("box_transform=dilate without dilate_pixels does nothing")
        if self.box_transform is BoxTransform.JITTER and self.jitter_pixels <= 0:
            raise ValueError("box_transform=jitter without jitter_pixels does nothing")
        if self.mask_transform in (MaskTransform.ERODE, MaskTransform.DILATE) and (
            self.mask_radius < 1
        ):
            raise ValueError(f"mask_radius {self.mask_radius} must be at least 1")
        if any(side <= 0 for side in self.canvas):
            raise ValueError(f"canvas {self.canvas} must be positive")
        if self.scaling == "global":
            if any(side <= 0 for side in self.reference):
                raise ValueError(f"reference {self.reference} must be positive")
            # One factor for both axes; anything else distorts the aspect ratio.
            if self.reference[0] * self.canvas[1] != self.reference[1] * self.canvas[0]:
                raise ValueError(
                    f"scaling=global needs one aspect ratio: canvas {self.canvas} and "
                    f"reference {self.reference} give two different factors"
                )
            if self.canvas[0] > self.reference[0]:
                raise ValueError(
                    f"scaling=global only downscales: canvas {self.canvas} is larger than "
                    f"the reference canvas {self.reference}"
                )

    @property
    def is_stochastic(self) -> bool:
        """Whether this spec needs a generator to be reproducible (guarantee G2)."""
        return self.box_transform is BoxTransform.JITTER or self.mask_transform in (
            MaskTransform.DROPOUT,
            MaskTransform.NOISE,
        )

    @property
    def channels(self) -> int:
        return self.crop_mode.channels
