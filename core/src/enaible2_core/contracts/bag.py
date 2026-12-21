"""Bill of materials and per-photograph observation. Everything works on `class_id`."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from enaible2_core.contracts.instances import ClassifiedInstance


class BOMEntry(BaseModel):
    """One line of a bill of materials: how many of one class belong in the bag."""

    model_config = ConfigDict(frozen=True)

    class_id: int = Field(ge=0)
    quantity: int = Field(gt=0)


class BOM(BaseModel):
    """Target contents of a bag, by internal class number."""

    model_config = ConfigDict(frozen=True)

    entries: tuple[BOMEntry, ...]

    @model_validator(mode="after")
    def _one_line_per_class(self) -> BOM:
        seen = [e.class_id for e in self.entries]
        if len(set(seen)) != len(seen):
            raise ValueError("a class appears twice; merge the quantities instead")
        if not self.entries:
            raise ValueError("an empty bill of materials cannot be inspected against")
        return self

    @property
    def class_ids(self) -> tuple[int, ...]:
        return tuple(e.class_id for e in self.entries)

    @property
    def total(self) -> int:
        return sum(e.quantity for e in self.entries)

    def quantity_of(self, class_id: int) -> int:
        """How many of this class the bag should contain. Absent means zero."""
        return next((e.quantity for e in self.entries if e.class_id == class_id), 0)


class BagObservation(BaseModel):
    """One photograph of one bag."""

    model_config = ConfigDict(frozen=True)

    capture_id: str
    shot_index: int = Field(ge=0)
    """0 is taken before the first shake, so the shots are not exchangeable."""
    image_id: str
    instances: tuple[ClassifiedInstance, ...] = ()
    """Empty is valid and means an empty bag observation, not a missing measurement."""
