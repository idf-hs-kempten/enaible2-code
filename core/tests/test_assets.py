from __future__ import annotations

import json
from pathlib import Path

import pytest

from enaible2_core.assets import SpriteLibrary, SpriteQC, SpriteRecord


def _qc(**overrides: object) -> SpriteQC:
    fields: dict[str, object] = {
        "has_alpha": True,
        "area_px": 100,
        "components": 1,
        "border_touch_fraction": 0.0,
        "fill_fraction": 0.5,
    }
    fields.update(overrides)
    return SpriteQC(**fields)  # type: ignore[arg-type]


def _record(class_id: int, scene: str, name: str, **qc: object) -> SpriteRecord:
    return SpriteRecord(
        content_hash=name,
        class_id=class_id,
        scene=scene,
        file=f"{class_id}/{name}.png",
        source_library="test",
        original_path=f"old/{name}.png",
        width=10,
        height=20,
        qc=_qc(**qc),
    )


def _library() -> SpriteLibrary:
    return SpriteLibrary(
        records=(
            _record(3, "photo-a", "aa"),
            _record(3, "photo-a", "bb"),
            _record(3, "photo-b", "cc"),
            _record(12, "photo-c", "dd", components=2, violations=("two components",)),
        )
    )


class TestLibrary:
    def test_the_same_sprite_twice_raises(self) -> None:
        record = _record(3, "photo-a", "aa")
        with pytest.raises(ValueError, match="appears twice"):
            SpriteLibrary(records=(record, record))


def test_a_fraction_outside_zero_to_one_raises() -> None:
    with pytest.raises(ValueError):
        _qc(border_touch_fraction=1.5)


def test_a_library_round_trips_through_its_json_file(tmp_path: Path) -> None:
    library = _library()
    path = tmp_path / "sprites.records.json"
    path.write_text(
        json.dumps([record.model_dump(mode="json") for record in library.records]),
        encoding="utf-8",
    )
    loaded = SpriteLibrary.load(path)
    assert loaded == library
    assert all(record.round == 0 for record in loaded.records)
