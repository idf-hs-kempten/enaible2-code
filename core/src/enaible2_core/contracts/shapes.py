"""Geometric primitives in absolute pixels, origin top-left, y downwards."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class BBox(BaseModel):
    """Axis-aligned box, `xyxy`, absolute pixels. Degenerate boxes raise."""

    model_config = ConfigDict(frozen=True)

    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def _ordered_and_non_degenerate(self) -> BBox:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                f"degenerate box ({self.x1}, {self.y1}, {self.x2}, {self.y2}): "
                "x2 > x1 and y2 > y1 required"
            )
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def clip_to(self, size: tuple[int, int]) -> BBox:
        """Clip to `(height, width)`. Raises if nothing of the box remains inside."""
        height, width = size
        x1, x2 = (max(0.0, min(v, float(width))) for v in (self.x1, self.x2))
        y1, y2 = (max(0.0, min(v, float(height))) for v in (self.y1, self.y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"box {self} lies entirely outside an image of size {size}")
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def dilate(self, pixels: float) -> BBox:
        """Grow on all sides. Clipping to the image is the caller's step, not this one."""
        return BBox(
            x1=self.x1 - pixels,
            y1=self.y1 - pixels,
            x2=self.x2 + pixels,
            y2=self.y2 + pixels,
        )


class OrientedBox(BaseModel):
    """Rotated rectangle: centre, size and the angle of the width axis.

    `angle` is in radians from the x-axis towards +y, reduced to `[0, pi)`.
    """

    model_config = ConfigDict(frozen=True)

    cx: float
    cy: float
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    angle: float

    @field_validator("angle")
    @classmethod
    def _canonical_angle(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"angle must be finite, got {value}")
        reduced = value % math.pi
        # For a tiny negative input the remainder rounds up to exactly pi, which is
        # outside the half-open interval this promises.
        return 0.0 if reduced >= math.pi else reduced

    def corners(self) -> tuple[tuple[float, float], ...]:
        """The four corners, counter-clockwise from the one at (-w/2, -h/2) unrotated."""
        cos, sin = math.cos(self.angle), math.sin(self.angle)
        half_w, half_h = self.width / 2, self.height / 2
        return tuple(
            (self.cx + dx * cos - dy * sin, self.cy + dx * sin + dy * cos)
            for dx, dy in (
                (-half_w, -half_h),
                (half_w, -half_h),
                (half_w, half_h),
                (-half_w, half_h),
            )
        )


class RLEMask(BaseModel):
    """Binary mask in COCO compressed RLE, kept as ASCII text so it survives JSON."""

    model_config = ConfigDict(frozen=True)

    size: tuple[int, int]
    """(height, width) of the image, not of the box (COCO convention)."""
    counts: str

    @model_validator(mode="after")
    def _positive_size(self) -> RLEMask:
        height, width = self.size
        if height <= 0 or width <= 0:
            raise ValueError(f"mask size {self.size} must be positive in both dimensions")
        if not self.counts:
            raise ValueError("empty RLE counts")
        return self
