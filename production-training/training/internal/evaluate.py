"""Stage 7: checks and class report, written to gates.json and metrics.json. Warns only."""

from __future__ import annotations

import json
from typing import Any

from enaible2_core.bundle import BundleError, Registry
from enaible2_core.bundle.io import atomic_write_text
from training import class_report, gates
from training.settings import Settings
from training.spec import JobSpec, Layout, read_json


def _baseline(settings: Settings, spec: JobSpec) -> tuple[str | None, dict[str, Any]]:
    registry = Registry(settings.models_dir)
    for bundle_id in (registry.active_id(), spec.base.bundle_id if spec.base else None):
        if not bundle_id:
            continue
        try:
            return bundle_id, registry.open(bundle_id).metrics()
        except BundleError:
            continue
    return None, {}


def ema_view(summary: dict[str, Any], spec: JobSpec) -> dict[str, Any]:
    """With EMA the averaged model ships, so its metrics replace the raw ones."""
    if not spec.ema_decay or not isinstance(summary.get("metrics"), dict):
        return summary
    metrics = dict(summary["metrics"])
    for name, value in list(metrics.items()):
        parts = name.split("/", 2)
        if len(parts) == 3 and parts[0] == "eval" and parts[1].endswith("-ema"):
            metrics[f"eval/{parts[1][: -len('-ema')]}/{parts[2]}"] = value
    return {**summary, "metrics": metrics, "model": "ema"}


def run(spec: JobSpec, layout: Layout, settings: Settings) -> int:
    report = read_json(layout.pool_dir / "pool_fit_report.json")
    policy = read_json(layout.pool_dir / "pool_policy.json")
    summary = ema_view(read_json(layout.train_run / "summary.json"), spec)
    missing = [name for name, data in (("pool_policy.json", policy), ("summary.json", summary)) if not data]
    if missing:
        print(f"ERROR: {', '.join(missing)} missing, no bundle can be built", flush=True)
        return 1
    baseline_id, baseline = _baseline(settings, spec)
    base_report = read_json(layout.base_class_report) or None
    by_class = class_report.combine(
        read_json(layout.class_report(spec)),
        base_report,
        table=spec.class_table(),
        base_bundle=spec.base.bundle_id if spec.base else "",
        warn_class_drop=spec.warn_class_drop,
    )
    result = gates.evaluate(
        report=report,
        policy=policy,
        summary=summary,
        baseline_metrics=baseline,
        new_classes=spec.new_class_ids,
    )
    result.metrics["degraded_classes"] = float(len(by_class["degraded"]))
    result.warnings += class_report.warnings(by_class)
    if spec.base is not None and base_report is None:
        result.warnings.append(
            f"class report of the base bundle {spec.base.bundle_id} is missing; "
            "per-class regressions were not checked (see the evaluate log)"
        )
    payload = result.as_json() | {"baseline_bundle": baseline_id}
    atomic_write_text(layout.gates_file, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    raw_metrics = summary.get("metrics")
    training_metrics: dict[str, Any] = raw_metrics if isinstance(raw_metrics, dict) else {}
    metrics: dict[str, Any] = dict(result.metrics)
    metrics |= {
        "gates": result.gates,
        "warnings": result.warnings,
        "notes": result.notes,
        "job_id": spec.job_id,
        "base_bundle": spec.base.bundle_id if spec.base else None,
        "baseline_bundle": baseline_id,
        "new_classes": list(spec.new_class_ids),
        "pool_fit_report": report,
        "training": {
            k: v for k, v in training_metrics.items() if k.startswith("eval/") and isinstance(v, int | float)
        },
        "class_report": by_class,
    }
    entry = gates.measured_sets(report).get(gates.EVAL_SET)
    if entry is not None:
        metrics[gates.EVAL_SET] = dict(entry)
    atomic_write_text(layout.metrics_file, json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")

    for name, reason in result.reasons.items():
        ok = result.gates.get(name)
        mark = "NOTE" if ok is None else ("OK" if ok else "WARNING")
        print(f"[{mark}] {name}: {reason}", flush=True)
    for line in class_report.describe(by_class):
        print(line, flush=True)
    return 0
