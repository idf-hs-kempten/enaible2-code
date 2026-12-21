from __future__ import annotations

import json
from pathlib import Path

import pytest

from enaible2_train.bag import synth


def _corpus(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "instances.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _row(
    capture: str,
    annotation: int,
    class_id: int,
    article: str = "synth",
    box_source: str = "truth",
) -> dict[str, object]:
    return {
        "capture_id": capture,
        "annotation_id": annotation,
        "class_id": class_id,
        "article": article,
        "shot_index": 0,
        "box_source": box_source,
    }


class TestReadUnits:
    def test_the_bill_of_materials_is_the_counted_truth(self, tmp_path: Path) -> None:
        path = _corpus(
            tmp_path,
            [
                _row("s0", 1, 7),
                _row("s0", 2, 7),
                _row("s0", 3, 9),
            ],
        )
        units = synth.read_units(path)
        assert len(units) == 1
        assert units[0].bom == {7: 2, 9: 1}

    def test_one_unit_per_capture(self, tmp_path: Path) -> None:
        path = _corpus(tmp_path, [_row("s0", 1, 7), _row("s1", 2, 9), _row("s1", 3, 9)])
        units = synth.read_units(path)
        assert [u.capture_id for u in units] == ["s0", "s1"]

    def test_every_instance_becomes_a_part(self, tmp_path: Path) -> None:
        path = _corpus(tmp_path, [_row("s0", 1, 7), _row("s0", 2, 7), _row("s0", 3, 9)])
        unit = synth.read_units(path)[0]
        assert len(unit.shots) == 1
        assert len(unit.shots[0].parts) == sum(unit.bom.values())

    def test_instance_ids_travel_as_strings(self, tmp_path: Path) -> None:
        path = _corpus(tmp_path, [_row("s0", 42, 7)])
        assert synth.read_units(path)[0].shots[0].parts[0].instance_id == "42"

    def test_the_result_is_ordered(self, tmp_path: Path) -> None:
        path = _corpus(tmp_path, [_row("s2", 1, 7), _row("s0", 2, 7), _row("s1", 3, 7)])
        assert [u.capture_id for u in synth.read_units(path)] == ["s0", "s1", "s2"]

    def test_each_part_is_counted_once_despite_two_box_sources(self, tmp_path: Path) -> None:
        path = _corpus(
            tmp_path,
            [
                _row("s0", 1, 7),
                _row("s0", 2, 9),
                _row("s0", 3, 7, box_source="sam3"),
                _row("s0", 4, 9, box_source="sam3"),
            ],
        )
        unit = synth.read_units(path)[0]
        assert unit.bom == {7: 1, 9: 1}
        assert {p.instance_id for p in unit.shots[0].parts} == {"1", "2"}

    def test_sam3_rows_can_be_chosen(self, tmp_path: Path) -> None:
        path = _corpus(
            tmp_path,
            [_row("s0", 1, 7), _row("s0", 2, 9), _row("s0", 3, 7, box_source="sam3")],
        )
        unit = synth.read_units(path, box_source="sam3")[0]
        assert unit.bom == {7: 1}
        assert unit.shots[0].parts[0].instance_id == "3"

    def test_an_unknown_box_source_is_refused(self, tmp_path: Path) -> None:
        path = _corpus(tmp_path, [_row("s0", 1, 7)])
        with pytest.raises(ValueError, match="box source"):
            synth.read_units(path, box_source="yolo")

    def test_a_row_without_box_source_is_refused(self, tmp_path: Path) -> None:
        row = _row("s0", 1, 7)
        del row["box_source"]
        path = _corpus(tmp_path, [row])
        with pytest.raises(ValueError, match="box_source"):
            synth.read_units(path)
