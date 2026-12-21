"""The sprite library: cut-out parts with their alpha mask and per-sprite quality.

Faulty sprites are flagged in `qc`, not deleted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SpriteQC(BaseModel):
    """What was measured about one cutout when it entered the library."""

    model_config = ConfigDict(frozen=True)

    has_alpha: bool
    area_px: int = Field(ge=0)
    components: int = Field(ge=0)
    border_touch_fraction: float = Field(ge=0.0, le=1.0)
    """Property, not defect: it cannot tell a tight crop from a cut-off part."""
    fill_fraction: float = Field(ge=0.0, le=1.0)
    violations: tuple[str, ...] = ()


class SpriteRecord(BaseModel):
    """One cutout, its provenance and its measured quality."""

    model_config = ConfigDict(frozen=True)

    content_hash: str
    class_id: int = Field(ge=0)
    scene: str
    """The photograph this was cut from."""
    file: str
    source_library: str
    original_path: str
    """Path in the source library, so a sprite can be traced back after renaming."""
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    qc: SpriteQC
    round: int = Field(default=0, ge=0)
    """Teach-in round: 0 for the factory library, otherwise the training job in which the
    capture first appeared. Corpus sampling may weight newer rounds higher. Records
    without the field are round 0."""


class SpriteLibrary(BaseModel):
    """The sprites of one library; each may appear only once."""

    model_config = ConfigDict(frozen=True)

    records: tuple[SpriteRecord, ...]

    @model_validator(mode="after")
    def _no_sprite_twice(self) -> SpriteLibrary:
        hashes = [record.content_hash for record in self.records]
        if len(set(hashes)) != len(hashes):
            raise ValueError("the same sprite appears twice; content addressing should prevent it")
        return self

    @classmethod
    def load(cls, path: Path) -> SpriteLibrary:
        payload: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
        return cls(records=tuple(SpriteRecord.model_validate(entry) for entry in payload))
