"""The class report: candidate against base bundle per class, as a warning only."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import pytest
from conftest import NEW_CLASS, wait_status

from enaible2_core.bundle import ClassEntry, ClassTable, Registry
from enaible2_core.station.api import JobCreate
from training import class_report
from training.runner import Runner
from training.settings import Settings

TABLE = ClassTable(
    class_ids=(0, 1, 90),
    classes=(
        ClassEntry(class_id=0, part_number="100-001", description="M3x6 cylinder head screw"),
        ClassEntry(class_id=1, part_number="100-002", description="M3x8 cylinder head screw"),
        ClassEntry(class_id=90, part_number="100-003", description="new part"),
    ),
)


def block(
    per_class: dict[int, tuple[float, int]], confusions: Sequence[tuple[int, int, int, float]] = ()
) -> dict[str, Any]:
    return {
        "per_class": {str(c): {"recall": r, "support": s} for c, (r, s) in per_class.items()},
        "confusions": [{"true_id": t, "pred_id": p, "count": n, "share": x} for t, p, n, x in confusions],
    }


CANDIDATE = {
    "class_ids": [0, 1, 90],
    "sets": {
        "eval-bags": block({0: (0.80, 200), 1: (0.97, 200)}, [(0, 1, 40, 0.2)]),
        "synth-holdout": block({0: (0.95, 300), 1: (0.96, 300), 90: (0.93, 500)}, [(90, 1, 20, 0.04)]),
    },
}
BASE = {
    "class_ids": [0, 1],
    "sets": {
        "eval-bags": block({0: (0.92, 200), 1: (0.95, 200)}),
        "synth-holdout": block({0: (0.94, 300), 1: (0.99, 300)}),
    },
}


def test_the_worst_set_decides_and_new_classes_have_no_before() -> None:
    report = class_report.combine(CANDIDATE, BASE, table=TABLE, base_bundle="B", warn_class_drop=0.05)
    rows = {row["class_id"]: row for row in report["classes"]}
    assert report["sets"] == ["synth-holdout", "eval-bags"]
    assert rows[0] | {} == {
        "class_id": 0,
        "part_number": "100-001",
        "description": "M3x6 cylinder head screw",
        "before": 0.92,
        "after": 0.8,
        "delta": pytest.approx(-0.12),
        "support": 200,
        "set": "eval-bags",
        "degraded": True,
    }, "lost on eval-bags, even though synth-holdout gains"
    assert rows[1]["delta"] == pytest.approx(-0.03) and not rows[1]["degraded"]
    assert rows[90]["before"] is None and rows[90]["delta"] is None
    assert rows[90]["after"] == 0.93 and rows[90]["set"] == "synth-holdout"
    assert report["degraded"] == [0] and report["base_available"]
    first = report["confusions"][0]
    assert first == {
        "true_id": 0,
        "true_part_number": "100-001",
        "true_description": "M3x6 cylinder head screw",
        "pred_id": 1,
        "pred_part_number": "100-002",
        "pred_description": "M3x8 cylinder head screw",
        "count": 40,
        "share": 0.2,
        "set": "eval-bags",
    }
    assert any("100-001" in line for line in class_report.describe(report))


def test_a_thin_class_is_not_called_degraded() -> None:
    candidate = {"class_ids": [0], "sets": {"eval-bags": block({0: (0.5, 4)})}}
    base = {"class_ids": [0], "sets": {"eval-bags": block({0: (1.0, 4)})}}
    report = class_report.combine(candidate, base, table=TABLE, base_bundle="B", warn_class_drop=0.05)
    assert report["classes"][0]["delta"] == -0.5 and report["degraded"] == []


def test_without_a_base_report_every_before_is_null() -> None:
    report = class_report.combine(CANDIDATE, None, table=TABLE, base_bundle="B", warn_class_drop=0.05)
    assert not report["base_available"] and report["degraded"] == []
    assert all(row["before"] is None for row in report["classes"])
    assert any("[NOTE]" in line for line in class_report.describe(report))


def test_the_dryrun_puts_a_class_report_into_the_bundle(
    runner: Runner, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PTRAIN_FAKE_DEGRADE", "0")
    root = settings.datasets_dir / "eval_bags"
    root.mkdir(parents=True)
    (root / "units.jsonl").write_text("")
    state, _ = runner.create(
        JobCreate(
            job_id="job-report01",
            new_classes=[ClassEntry(class_id=NEW_CLASS, part_number="100-003", description="new part")],
        )
    )
    layout = runner.layout(state.job_id)
    table = ClassTable.model_validate_json(layout.classes_file.read_text())
    assert table.class_ids == (0, 1, NEW_CLASS) and table.display(NEW_CLASS).part_number == "100-003"
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    final = runner.get(state.job_id)
    assert final is not None and final.metrics["degraded_classes"] == 1.0
    assert final.seq == 1
    metrics = json.loads(layout.metrics_file.read_text())
    report = metrics["class_report"]
    assert report["base_bundle"] == final.base_bundle and report["base_available"]
    assert report["degraded"] == [0] and report["warn_class_drop"] == 0.05
    rows = {row["class_id"]: row for row in report["classes"]}
    assert rows[NEW_CLASS]["before"] is None and rows[NEW_CLASS]["part_number"] == "100-003"
    assert rows[1]["delta"] > 0 and rows[0]["part_number"] == "100-001"
    assert report["confusions"] and {"true_part_number", "pred_description"} <= set(report["confusions"][0])
    assert "eval/eval-bags/per_class/0/recall" in metrics["training"], "per-class values are kept"

    bundle = Registry(settings.models_dir).open(final.candidate_bundle_id or "")
    assert bundle.metrics()["class_report"]["degraded"] == [0]
    commits = bundle.manifest.code_commits
    assert commits["train"] == "test" and commits["production-training"] == "test"
    assert set(commits) == {"train", "production-training", "core"}
    log = runner.log_text(state.job_id, None)
    assert "[WARNING] 100-001 (0) recognized worse" in log


def test_a_failed_base_report_costs_no_candidate(
    runner: Runner, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PTRAIN_FAKE_FAIL", "base_class_report")
    state, _ = runner.create(JobCreate(job_id="job-report02", new_classes=[ClassEntry(class_id=NEW_CLASS)]))
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    metrics = json.loads(runner.layout(state.job_id).metrics_file.read_text())
    assert metrics["class_report"]["base_available"] is False
    assert all(row["before"] is None for row in metrics["class_report"]["classes"])
