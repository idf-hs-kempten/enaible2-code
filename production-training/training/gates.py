"""Checks after training. They only warn; every finished run becomes a candidate."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

EVAL_SET = "eval-bags"  # optional real evaluation set; metrics use the eval_bags_ prefix

# Tuned defaults; re-tune on your data.
FRR_WARN = 0.03  # allowed FRR increase over the active bundle
RECALL_WARN = 0.85  # minimum recall of a taught class
COLLAPSE_FRR = 0.9  # same as enaible2_core.bag.pool, for reports without "collapsed"


@dataclass
class GateResult:
    gates: dict[str, bool] = field(default_factory=dict)  # False means warning
    reasons: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # what could not be compared

    def warn(self, name: str, ok: bool, reason: str) -> None:
        self.gates[name] = ok
        self.reasons[name] = reason
        if not ok:
            self.warnings.append(reason)

    def note(self, name: str, reason: str) -> None:
        self.reasons[name] = reason
        self.notes.append(reason)

    def as_json(self) -> dict[str, Any]:
        return {
            "gates": self.gates,
            "reasons": self.reasons,
            "metrics": self.metrics,
            "warnings": self.warnings,
            "notes": self.notes,
        }


def _get(mapping: Any, *keys: str) -> Any:
    for key in keys:
        if isinstance(mapping, Mapping) and key in mapping:
            return mapping[key]
    return None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def measured_sets(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    block = report.get("measured")
    if not isinstance(block, Mapping):
        return {}
    return {str(k): v for k, v in block.items() if isinstance(v, Mapping)}


def collapsed(report: Mapping[str, Any], policy: Mapping[str, Any]) -> bool:
    if isinstance(report.get("collapsed"), bool):
        return bool(report["collapsed"])
    fit = _mapping(policy.get("fit"))
    frr = fit.get("synth_frr_final")
    return isinstance(frr, int | float) and frr > COLLAPSE_FRR


def fixed_thresholds(report: Mapping[str, Any], policy: Mapping[str, Any]) -> bool:
    return report.get("thresholds") == "fixed" or policy.get("source") == "manual"


def above_target(report: Mapping[str, Any], policy: Mapping[str, Any]) -> bool:
    """Whether the thresholds accept more synthetic faulty bags than the targets allow."""
    if isinstance(report.get("above_target"), bool):
        return bool(report["above_target"])
    fit = _mapping(policy.get("fit"))
    pairs = (("synth_far_accept", "accept_target"), ("synth_far_final", "final_target"))
    for rate, target in pairs:
        value, limit = fit.get(rate), policy.get(target)
        if isinstance(value, int | float) and isinstance(limit, int | float) and value > limit + 1e-12:
            return True
    return False


def edge_near(report: Mapping[str, Any], policy: Mapping[str, Any]) -> bool | None:
    values = [_mapping(policy.get("fit")).get("edge_near"), report.get("edge_near")]
    found = [bool(v) for v in values if v is not None]
    return any(found) if found else None


def frr_of(entry: Mapping[str, Any]) -> float | None:
    value = _get(entry, "frr", "frr_final")
    return float(value) if isinstance(value, int | float) else None


def baseline_frr(metrics: Mapping[str, Any]) -> float | None:
    """The evaluation-set FRR from a bundle's metrics.json, in any of its layouts."""
    flat = _get(metrics, "eval_bags_frr", f"{EVAL_SET}/frr")
    if isinstance(flat, int | float):
        return float(flat)
    nested = metrics.get(EVAL_SET)
    if isinstance(nested, Mapping) and frr_of(nested) is not None:
        return frr_of(nested)
    measured = measured_sets(metrics).get(EVAL_SET)
    if measured is not None and frr_of(measured) is not None:
        return frr_of(measured)
    report = metrics.get("pool_fit_report")
    if isinstance(report, Mapping):
        return baseline_frr(report)
    return None


def class_recalls(summary_metrics: Mapping[str, Any], class_id: int) -> dict[str, float]:
    pattern = re.compile(rf"^eval/(?P<set>[^/]+)/per_class/{class_id}/recall$")
    found = {}
    for key, value in summary_metrics.items():
        match = pattern.match(key)
        if match and isinstance(value, int | float):
            found[match.group("set")] = float(value)
    return found


def evaluate(
    *,
    report: Mapping[str, Any],
    policy: Mapping[str, Any],
    summary: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any] | None,
    new_classes: tuple[int, ...],
) -> GateResult:
    result = GateResult()
    _policy_metrics(result, policy)
    _check_pool_fit(result, report, policy)
    _check_calibration(result, report)
    _check_false_accepts(result, measured_sets(report))
    _check_frr(result, measured_sets(report), baseline_metrics or {})
    _check_new_classes(result, _mapping(summary.get("metrics")), new_classes)
    _check_selection(result, summary)
    return result


def _policy_metrics(result: GateResult, policy: Mapping[str, Any]) -> None:
    fit = _mapping(policy.get("fit"))
    for name in ("synth_frr_accept", "synth_frr_final", "synth_far_accept", "synth_far_final"):
        if isinstance(fit.get(name), int | float):
            result.metrics[name] = float(fit[name])
    for name in ("accept_at", "final_at", "temperature", "w_out"):
        if isinstance(policy.get(name), int | float):
            result.metrics[name] = float(policy[name])


def _check_pool_fit(result: GateResult, report: Mapping[str, Any], policy: Mapping[str, Any]) -> None:
    """Collapse, targets of fixed thresholds, edge of fitted ones."""
    broken = collapsed(report, policy)
    fixed = fixed_thresholds(report, policy)
    above = above_target(report, policy)
    near = None if fixed else edge_near(report, policy)
    if broken:
        frr = result.metrics.get("synth_frr_final")
        share = f" ({frr:.0%} of the correct calibration bags)" if frr is not None else ""
        result.warn(
            "pool_fit",
            False,
            f"Pool fit collapsed: final_at rejects almost everything{share}. "
            "The candidate would reject nearly every bag; better not activate it",
        )
    elif above:
        counts = _mapping(report.get("synth_false_accepts"))
        detail = (
            f" ({counts['accept']} and {counts['final']} of {counts['negatives']} synthetic "
            "faulty bags accepted)"
            if {"accept", "final", "negatives"} <= counts.keys()
            else ""
        )
        result.warn(
            "pool_fit",
            False,
            f"The fixed thresholds miss the false-accept target on this model{detail}. "
            "The candidate is more likely to accept faulty bags; check before activating",
        )
    elif fixed:
        result.warn("pool_fit", True, "Fixed thresholds meet the synthetic targets")
    elif near:
        result.warn(
            "pool_fit", False, "Pool fit close to the edge: small changes of w_out flip the thresholds"
        )
    elif near is None:
        result.note("pool_fit", "no edge check in the pool fit report")
    else:
        result.warn("pool_fit", True, "Fit stable, edge far")


def _check_calibration(result: GateResult, report: Mapping[str, Any]) -> None:
    if report.get("temperature_at_bound") is True:
        result.warn(
            "calibration",
            False,
            "The classifier makes no mistake on the calibration crops, so its confidence could not "
            "be calibrated (temperature 1 is used). Check the candidate on real bags",
        )


def _check_false_accepts(result: GateResult, sets: Mapping[str, Mapping[str, Any]]) -> None:
    """False accepts on the bags with a wrong content."""
    counted = {}
    for name, entry in sets.items():
        key = name.replace("-", "_")
        value = entry.get("false_accepts")
        negatives = entry.get("faulty")
        if isinstance(value, int | float):
            counted[name] = (int(value), int(negatives) if isinstance(negatives, int | float) else None)
            result.metrics[f"{key}_false_accepts"] = float(value)
        if isinstance(negatives, int | float):
            result.metrics[f"{key}_negatives"] = float(negatives)
        frr = frr_of(entry)
        if frr is not None:
            result.metrics[f"{key}_frr"] = frr
        far = entry.get("far_upper")
        if isinstance(far, int | float):
            result.metrics[f"{key}_far_upper"] = float(far)
    if not counted:
        result.note("zero_false_accepts", "no negative cases reported (no evaluation set)")
    else:
        bad = {k: v for k, v in counted.items() if v[0] > 0}
        result.warn(
            "zero_false_accepts",
            not bad,
            "False accepts: " + ", ".join(f"{k} {a} of {n}" if n else f"{k} {a}" for k, (a, n) in bad.items())
            if bad
            else "0 false accepts on " + ", ".join(sorted(counted)),
        )


def _check_frr(
    result: GateResult, sets: Mapping[str, Mapping[str, Any]], baseline: Mapping[str, Any]
) -> None:
    """False rejects on the evaluation set against the active bundle."""
    candidate = frr_of(sets[EVAL_SET]) if EVAL_SET in sets else None
    base = baseline_frr(baseline)
    if base is not None:
        result.metrics["base_eval_bags_frr"] = base
    if candidate is None:
        result.note("frr_regression", "no evaluation set measured, no FRR comparison")
    elif base is None:
        result.note(
            "frr_regression",
            f"FRR {EVAL_SET} {candidate:.2%}; the active bundle reports no FRR, no comparison",
        )
    else:
        worse = candidate > base + FRR_WARN + 1e-12
        result.warn(
            "frr_regression",
            not worse,
            f"FRR {EVAL_SET} {candidate:.2%} against {base:.2%} for the active bundle"
            + (f" (more than {FRR_WARN:.0%} worse)" if worse else ""),
        )


def _check_new_classes(result: GateResult, metrics: Mapping[str, Any], new_classes: tuple[int, ...]) -> None:
    """Recall of the taught classes."""
    missing, low, notes = [], [], []
    for class_id in new_classes:
        recalls = class_recalls(metrics, class_id)
        if not recalls:
            missing.append(class_id)
            continue
        worst_set, worst = min(recalls.items(), key=lambda item: item[1])
        result.metrics[f"new_class_recall/{class_id}"] = worst
        notes.append(f"class {class_id}: {worst:.1%} ({worst_set})")
        if worst < RECALL_WARN:
            low.append(f"class {class_id} {worst:.1%} ({worst_set})")
    if missing:
        result.note(
            "new_class_recall_missing", f"no recall measured for class {', '.join(map(str, missing))}"
        )
    if notes:
        result.warn(
            "new_class_recall",
            not low,
            f"taught class recognized poorly: {'; '.join(low)} (warning below {RECALL_WARN:.0%})"
            if low
            else "; ".join(notes),
        )


def _check_selection(result: GateResult, summary: Mapping[str, Any]) -> None:
    """An unreadable best checkpoint falls back to the last epoch."""
    if summary.get("selection") == "last":
        reason = (
            "the best checkpoint was unreadable: the weights of the last epoch (last.pt) "
            "were evaluated and are in the bundle, not those of the best epoch"
        )
        result.reasons["selection"] = reason
        result.warnings.append(reason)
