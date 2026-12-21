"""Domain models (pydantic), free of Qt.

A bag is identified by its article number, a part by its class number. The class number
is internal; operators see P numbers and part numbers.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .text import PART_NUMBER_MAX_LENGTH


class BagPart(BaseModel):
    """A single part type contained in a bag, with its target quantity."""

    class_number: int = Field(ge=0)
    qty: int = Field(gt=0)


class Bag(BaseModel):
    """An assembly bag (a kit of parts with target quantities)."""

    id: str = Field(min_length=1)
    """The article number: primary key, immutable."""
    p_number: int = Field(gt=0)
    description: str = ""
    """Optional; article and P number identify the bag."""
    parts: list[BagPart] = Field(default_factory=list)
    updated: str = ""
    locally_edited: bool = False

    @property
    def type_count(self) -> int:
        return len(self.parts)

    @property
    def total_qty(self) -> int:
        return sum(p.qty for p in self.parts)


class Part(BaseModel):
    """A single part type (screw, nut, washer, …) known to the system."""

    class_number: int = Field(ge=0)
    """Primary key, immutable, never reused; internal only."""
    part_number: str = Field(min_length=1, max_length=PART_NUMBER_MAX_LENGTH)
    """Free text as displayed, e.g. ``100-001``. Unique (ignoring case and spacing)."""
    description: str = ""
    updated: str = ""
    images: int = 0
    instances: int = 0
    trained: bool = False
    locally_edited: bool = False
    retaught_at: str = ""
    """When the part's images last changed (added or deleted). Display only; the station
    clock is not trusted."""
    retaught_base_bundle: str | None = None
    """Bundle active when the images changed. The part needs retraining until the
    active bundle changes and lists this class in ``new_classes`` (fallback for
    bundles without ``capture_sets``)."""
