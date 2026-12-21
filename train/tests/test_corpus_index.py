from __future__ import annotations

from typing import Any

import pytest

from enaible2_train.corpus import index as idx


def _scene(scene_id: int = 42) -> dict[str, object]:
    return {
        "scene_id": scene_id,
        "stem": f"c{scene_id:09d}",
        "file_name": f"c{scene_id:09d}.jpg",
        "instances": [
            {"class_id": 3, "bbox": [0.0, 0.0, 50.0, 40.0]},
            {"class_id": 5, "bbox": [100.0, 0.0, 50.0, 40.0]},
            {"class_id": 3, "bbox": [200.0, 0.0, 50.0, 40.0]},
        ],
    }


def test_truth_and_sam3_rows_carry_stable_ids() -> None:
    detections: list[dict[str, object]] = [
        {"box_xywh": [201.0, 1.0, 50.0, 40.0], "score": 0.8},
        {"box_xywh": [0.0, 0.0, 50.0, 40.0]},
    ]
    rows = idx.rows_for_scene(_scene(), detections, superclass_of={3: "screw", 5: "washer"})
    truth = [r["annotation_id"] for r in rows if r["box_source"] == "truth"]
    sam3 = {r["annotation_id"]: r["class_id"] for r in rows if r["box_source"] == "sam3"}
    assert truth == [42001, 42002, 42003]
    assert sam3 == {42501: 3, 42503: 3}, "SAM3 missed the second instance (class 5)"
    assert {r["image_id"] for r in rows} == {42}
    assert {r["capture_id"] for r in rows} == {"c000000042"}


def test_counts_separate_placed_and_matched() -> None:
    rows = idx.rows_for_scene(_scene(), [{"box_xywh": [0.0, 0.0, 50.0, 40.0]}], superclass_of={})
    assert idx.counts(rows, "truth") == {3: 2, 5: 1}
    assert idx.counts(rows, "sam3") == {3: 1}


def _sam3_rows(class_id: int, ids: range) -> list[dict[str, object]]:
    return [{"annotation_id": i, "class_id": class_id, "box_source": "sam3"} for i in ids]


def test_the_cap_keeps_the_lowest_hash_ranks_and_leaves_truth_alone() -> None:
    rows = [
        *_sam3_rows(3, range(1, 101)),
        {"annotation_id": 999, "class_id": 3, "box_source": "truth"},
    ]
    kept, dropped = idx.cap(rows, 30)
    assert dropped == {3: 70}
    assert sum(1 for r in kept if r["box_source"] == "sam3") == 30
    assert any(r["box_source"] == "truth" for r in kept)
    expected = sorted(range(1, 101), key=idx.rank)[:30]
    assert sorted(r["annotation_id"] for r in kept if r["box_source"] == "sam3") == sorted(expected)


def test_the_cap_does_not_depend_on_row_order_or_other_scenes() -> None:
    rows = _sam3_rows(3, range(1, 101))
    forward, _ = idx.cap(rows, 30)
    backward, _ = idx.cap(list(reversed(rows)), 30)
    grown, _ = idx.cap(rows + _sam3_rows(4, range(500, 600)), 30)

    def ids(found: list[dict[str, Any]]) -> list[Any]:
        return sorted(r["annotation_id"] for r in found if r["class_id"] == 3)

    assert ids(forward) == ids(backward) == ids(grown)


def test_the_index_text_is_sorted_and_byte_stable() -> None:
    rows = idx.rows_for_scene(_scene(), [], superclass_of={})
    assert idx.index_text(rows) == idx.index_text(list(reversed(rows)))
    first = idx.split_payload(["b", "a"], name="x", content="abc")
    assert first == idx.split_payload(["a", "b"], name="x", content="abc")
    assert (
        first["split_hash"] != idx.split_payload(["a", "b"], name="x", content="abd")["split_hash"]
    )


def test_the_overlap_is_the_usual_one() -> None:
    assert idx.iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert idx.iou((0, 0, 10, 10), (20, 20, 10, 10)) == 0.0
    assert idx.iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)


def test_a_truth_box_is_handed_out_only_once() -> None:
    truth = [{"bbox": [10, 10, 20, 20], "category_id": 7}]
    detections = [
        {"box_xywh": [10, 10, 20, 20], "score": 0.95},
        {"box_xywh": [11, 11, 20, 20], "score": 0.90},
    ]
    pairs, spurious, missed = idx.match(truth, detections)
    assert len(pairs) == 1 and len(spurious) == 1 and not missed


def test_a_weak_overlap_is_a_different_instance() -> None:
    truth = [{"bbox": [0, 0, 20, 20], "category_id": 7}]
    pairs, spurious, missed = idx.match(truth, [{"box_xywh": [15, 15, 20, 20], "score": 0.9}])
    assert not pairs
    assert len(spurious) == 1 and len(missed) == 1


def test_a_class_without_a_known_superclass_is_marked_unknown() -> None:
    rows = idx.rows_for_scene(_scene(), [], superclass_of={3: "screw"})
    assert {r["class_id"]: r["superclass"] for r in rows} == {3: "screw", 5: "unknown"}
