"""Configuration of the scene generator. Frozen dataclasses, hashed into the corpus
fingerprint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Inputs:
    """Where the material comes from, relative to the generator root."""

    sprites: Path = Path("datasets/assets/sprites")
    sprite_records: Path = Path("datasets/assets/sprites.records.json")
    backgrounds: Path = Path("datasets/assets/backgrounds")


@dataclass(frozen=True)
class Placement:
    """Objects per scene and how much they may overlap (oriented IoU)."""

    max_objects_range: tuple[int, int] = (2, 10)
    max_placement_attempts: int = 1000
    iou_threshold: float = 0.3


@dataclass(frozen=True)
class Contours:
    """Polygon extraction from the background plate and the sprite alpha."""

    polygon_threshold: int = 110
    """Grey level above which a background pixel belongs to the usable plate."""
    alpha_threshold: int = 254
    """Alpha level that counts as solid when the sprite's oriented box is measured."""


@dataclass(frozen=True)
class Diversity:
    """How the free draw picks sprites; `class_balanced` draws the class first."""

    class_balanced: bool = False

    @property
    def active(self) -> bool:
        return self != Diversity()


@dataclass(frozen=True)
class Emission:
    """How a scene image is written: JPEG q95 with 4:2:0, like a station capture."""

    images_dirname: str = "images"
    image_format: str = "jpg"
    image_quality: int = 95
    jpeg_subsampling: str = "4:2:0"


@dataclass(frozen=True)
class GeneratorConfig:
    inputs: Inputs = field(default_factory=Inputs)
    placement: Placement = field(default_factory=Placement)
    contours: Contours = field(default_factory=Contours)
    diversity: Diversity = field(default_factory=Diversity)
    emission: Emission = field(default_factory=Emission)

    def __post_init__(self) -> None:
        low, high = self.placement.max_objects_range
        if low < 1 or high < low:
            raise ValueError(f"max_objects_range {self.placement.max_objects_range} is not a range")
