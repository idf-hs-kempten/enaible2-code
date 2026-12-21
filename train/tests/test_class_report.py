from __future__ import annotations

import json
from pathlib import Path

import pytest
from enaible2_core.bundle import ClassEntry, ClassTable

from enaible2_train.evaluation import class_report
from tests.helpers import CLASSES, instance_rows, tiny_blob, tiny_images, write_jsonl

TABLE = ClassTable(
    class_ids=(0, 1, 2, 99),
    classes=(
        ClassEntry(class_id=0, part_number="100-001", description="Socket screw M3x6"),
        ClassEntry(class_id=1, part_number="100-002", description="Socket screw M3x8"),
        ClassEntry(class_id=2, part_number="100-003"),
        ClassEntry(class_id=99, part_number="200-001", description="Newly taught"),
    ),
)


def test_a_set_reports_recall_support_and_ranked_confusions() -> None:
    truth = (0, 0, 0, 0, 1, 1, 99, 99)
    predicted = (0, 0, 1, 1, 1, 0, 99, 1)
    report = class_report.build(
        {"synth-holdout": class_report.SetPredictions(truth, predicted)},
        (0, 1, 2, 99),
        source={"kind": "test"},
        table=TABLE,
    )
    assert report["schema_version"] == class_report.SCHEMA_VERSION
    entry = report["sets"]["synth-holdout"]
    assert entry["instances"] == 8
    assert entry["per_class"] == {
        "0": {"recall": 0.5, "support": 4},
        "1": {"recall": 0.5, "support": 2},
        "99": {"recall": 0.5, "support": 2},
    }, "a class without support (2) is absent"
    assert entry["confusions"][0] == {"true_id": 0, "pred_id": 1, "count": 2, "share": 0.5}
    assert report["classes"]["99"] == {"part_number": "200-001", "description": "Newly taught"}


def test_at_most_25_confusions_are_kept() -> None:
    ids = tuple(range(40))
    truth = tuple(i for i in ids for _ in range(2))
    predicted = tuple((i + 1 + k) % 40 for i in ids for k in range(2))
    entry = class_report.set_report(class_report.SetPredictions(truth, predicted), ids)
    assert len(entry["confusions"]) == class_report.TOP_CONFUSIONS


def test_the_job_table_comes_from_the_job_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STATION_JOB_DIR", str(tmp_path))
    assert class_report.job_table() is None
    (tmp_path / "classes.json").write_text(TABLE.model_dump_json())
    assert class_report.job_table() == TABLE
    (tmp_path / "classes.json").write_text("{broken")
    assert class_report.job_table() is None, "a broken display file does not fail a run"


def test_the_cli_reports_a_blob_on_two_sets(tmp_path: Path) -> None:
    rows = instance_rows(6)
    unknown = dict(rows[1], annotation_id=10_000, class_id=7)
    real = [
        {k: v for k, v in r.items() if k != "box_source"}
        for r in rows
        if r["box_source"] == "truth"
    ]
    tiny_images(tmp_path / "images", rows)
    synth = write_jsonl(tmp_path / "synth.jsonl", [*rows, unknown])
    real_path = write_jsonl(tmp_path / "real.jsonl", real)
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "grouping_key": "capture_id",
                "assignment": {f"scene_{i:04d}": "dev" if i % 2 else "train" for i in range(6)},
            }
        )
    )
    checkpoint = tiny_blob(tmp_path / "classifier.pt")
    table = tmp_path / "classes.json"
    table.write_text(TABLE.model_dump_json())
    out = tmp_path / "base-class-report.json"

    code = class_report.main(
        [
            "--blob", str(checkpoint), "--out", str(out), "--classes", str(table),
            "--eval", "eval-bags", "--instances", str(real_path),
            "--images-root", str(tmp_path / "images"),
            "--split", str(split), "--split-part", "dev",
            "--eval", "synth-holdout", "--instances", str(synth),
            "--images-root", str(tmp_path / "images"), "--box-source", "sam3",
            "--device", "cpu", "--workers", "0", "--batch-size", "4",
        ]
    )  # fmt: skip
    assert code == 0
    report = json.loads(out.read_text())
    assert report["source"]["kind"] == "blob"
    assert report["class_ids"] == list(CLASSES)
    real_set, holdout = report["sets"]["eval-bags"], report["sets"]["synth-holdout"]
    assert real_set["instances"] == 9, "three dev scenes with three parts each"
    assert holdout["instances"] == 18 and holdout["unseen_classes"] == [7]
    assert report["classes"]["0"]["part_number"] == "100-001"


def test_an_option_before_the_first_eval_is_refused() -> None:
    with pytest.raises(SystemExit):
        class_report.main(["--blob", "b.pt", "--out", "o.json", "--instances", "i.jsonl"])
