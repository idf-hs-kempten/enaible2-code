"""The checks only warn: each fires on its own, missing numbers are notes."""

from __future__ import annotations

from typing import Any

from training import gates

POLICY = {"accept_at": 0.95, "final_at": 0.85, "fit": {"edge_near": False, "synth_frr_final": 0.3}}
REPORT = {
    "edge_near": False,
    "measured": {"eval-bags": {"correct": 456, "faulty": 3648, "false_accepts": 0, "frr": 0.15}},
}
SUMMARY = {"metrics": {"eval/holdout/per_class/78/recall": 0.9, "eval/eval-bags/per_class/1/recall": 0.5}}


def _run(**overrides: Any) -> gates.GateResult:
    kwargs: dict[str, Any] = {
        "report": REPORT,
        "policy": POLICY,
        "summary": SUMMARY,
        "baseline_metrics": {"eval_bags_frr": 0.14},
        "new_classes": (78,),
    }
    kwargs.update(overrides)
    return gates.evaluate(**kwargs)


def test_an_unremarkable_candidate_has_no_warnings() -> None:
    result = _run()
    assert all(result.gates.values()) and not result.warnings, result.reasons
    assert result.metrics["eval_bags_frr"] == 0.15
    assert result.metrics["new_class_recall/78"] == 0.9
    assert result.metrics["base_eval_bags_frr"] == 0.14


def test_each_check_warns_on_its_own() -> None:
    edge = _run(report={**REPORT, "edge_near": True})
    assert not edge.gates["pool_fit"] and "edge" in edge.warnings[0]
    uncalibrated = _run(report={**REPORT, "temperature_at_bound": True})
    assert not uncalibrated.gates["calibration"] and "temperature 1" in uncalibrated.warnings[0]
    broken = _run(report={**REPORT, "collapsed": True, "warnings": ["collapsed"]})
    assert not broken.gates["pool_fit"] and "collapsed" in broken.warnings[0]
    collapsed_policy = _run(policy={**POLICY, "fit": {"edge_near": False, "synth_frr_final": 0.95}})
    assert not collapsed_policy.gates["pool_fit"], "collapsed also without `collapsed` in the report"
    bad = {"measured": {"eval-bags": {"false_accepts": 5, "faulty": 4480, "frr": 0.1}}, "edge_near": False}
    result = _run(report=bad)
    assert not result.gates["zero_false_accepts"] and "eval-bags 5 of 4480" in result.warnings[0]
    worse = {"measured": {"eval-bags": {"false_accepts": 0, "frr": 0.18}}, "edge_near": False}
    assert not _run(report=worse).gates["frr_regression"]
    weak = _run(summary={"metrics": {"eval/synth-holdout/per_class/78/recall": 0.6}})
    assert not weak.gates["new_class_recall"] and "class 78 60.0%" in weak.warnings[0]


def test_missing_numbers_are_notes_not_warnings() -> None:
    result = _run(report={}, policy={}, summary={}, baseline_metrics={})
    assert result.gates == {} and result.warnings == []
    assert "no negative cases" in result.reasons["zero_false_accepts"]
    assert any("no recall" in note for note in result.notes)
    no_base = _run(baseline_metrics={"evaluation": {}})
    assert "frr_regression" not in no_base.gates and not no_base.warnings
    assert "no comparison" in no_base.reasons["frr_regression"]


def test_without_an_evaluation_set_there_is_no_frr_check() -> None:
    result = _run(report={"edge_near": False, "measured": {}})
    assert "frr_regression" not in result.gates and "zero_false_accepts" not in result.gates
    assert not result.warnings


def test_baseline_forms() -> None:
    assert gates.baseline_frr({"eval-bags": {"frr": 0.2}}) == 0.2
    assert gates.baseline_frr({"measured": {"eval-bags": {"frr": 0.3}}}) == 0.3
    assert gates.baseline_frr({"pool_fit_report": {"measured": {"eval-bags": {"frr": 0.4}}}}) == 0.4


def test_the_last_epoch_instead_of_the_best_is_a_warning_without_a_gate() -> None:
    result = _run(summary={**SUMMARY, "selection": "last"})
    assert "selection" not in result.gates and all(result.gates.values())
    assert any("last.pt" in warning for warning in result.warnings)
    assert not _run(summary={**SUMMARY, "selection": "best"}).warnings


def test_fixed_thresholds_are_checked_against_the_targets() -> None:
    fit = {"edge_near": True, "synth_frr_final": 0.06, "synth_far_accept": 0.0001, "synth_far_final": 0.0003}
    fixed = {
        "accept_at": 0.9, "final_at": 0.55, "source": "manual",
        "accept_target": 0.00025, "final_target": 0.0004, "fit": fit,
    }  # fmt: skip
    report = {**REPORT, "thresholds": "fixed"}
    held = _run(report=report, policy=fixed)
    assert (
        held.gates["pool_fit"] and held.reasons["pool_fit"] == "Fixed thresholds meet the synthetic targets"
    )
    counts = {"accept": 27, "final": 46, "negatives": 80000}
    missed = _run(report={**report, "above_target": True, "synth_false_accepts": counts}, policy=fixed)
    assert not missed.gates["pool_fit"]
    assert "27 and 46 of 80000" in missed.reasons["pool_fit"]
    over = {**fixed, "fit": {**fit, "synth_far_final": 0.0006}}
    assert not _run(report=report, policy=over).gates["pool_fit"], "recomputed from the policy"
