"""Per-class recall of the candidate against the base bundle, for the GUI. Warns only."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from enaible2_core.bundle.manifest import ClassTable

TOP_CONFUSIONS = 25
MIN_SUPPORT = 20
PREFERRED_SET = "synth-holdout"  # the only set that covers new classes too


def _sets(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw = report.get("sets")
    return {str(k): v for k, v in raw.items() if isinstance(v, Mapping)} if isinstance(raw, Mapping) else {}


def _entry(block: Mapping[str, Any], class_id: int) -> tuple[float, int] | None:
    per_class = block.get("per_class")
    if not isinstance(per_class, Mapping):
        return None
    value = per_class.get(str(class_id))
    if not isinstance(value, Mapping) or not isinstance(value.get("recall"), int | float):
        return None
    return float(value["recall"]), int(value.get("support") or 0)


def combine(
    candidate: Mapping[str, Any],
    base: Mapping[str, Any] | None,
    *,
    table: ClassTable,
    base_bundle: str,
    warn_class_drop: float,
) -> dict[str, Any]:
    """Combine both reports into metrics.json["class_report"].

    Per class, the set with the largest loss counts. A class is degraded when it loses more
    than warn_class_drop with at least MIN_SUPPORT crops on both sides.
    """
    after_sets = _sets(candidate)
    before_sets = _sets(base or {})
    names = list(after_sets) + [n for n in before_sets if n not in after_sets]
    order = sorted(names, key=lambda n: (n != PREFERRED_SET, names.index(n)))
    raw_ids = candidate.get("class_ids")
    class_ids = [int(c) for c in raw_ids] if isinstance(raw_ids, list) else list(table.class_ids)

    classes: list[dict[str, Any]] = []
    for class_id in class_ids:
        entry = table.display(class_id)
        best: dict[str, Any] | None = None
        fallback: dict[str, Any] | None = None
        for name in order:
            after = _entry(after_sets.get(name, {}), class_id)
            if after is None:
                continue
            before = _entry(before_sets.get(name, {}), class_id)
            row = {
                "before": round(before[0], 6) if before else None,
                "after": round(after[0], 6),
                "delta": round(after[0] - before[0], 6) if before else None,
                "support": after[1],
                "set": name,
                "before_support": before[1] if before else 0,
            }
            if before is not None and (best is None or row["delta"] < best["delta"]):
                best = row
            if fallback is None:
                fallback = row
        chosen = (
            best
            or fallback
            or {
                "before": None,
                "after": None,
                "delta": None,
                "support": 0,
                "set": None,
                "before_support": 0,
            }
        )
        delta = chosen["delta"]
        before_support = chosen.pop("before_support")
        degraded = (
            delta is not None
            and delta < -warn_class_drop
            and chosen["support"] >= MIN_SUPPORT
            and before_support >= MIN_SUPPORT
        )
        classes.append(
            {"class_id": class_id, "part_number": entry.part_number, "description": entry.description}
            | chosen
            | {"degraded": bool(degraded)}
        )

    degraded_ids = [
        row["class_id"] for row in sorted((r for r in classes if r["degraded"]), key=lambda r: r["delta"])
    ]
    return {
        "base_bundle": base_bundle,
        "sets": order,
        "warn_class_drop": warn_class_drop,
        "base_available": bool(before_sets),
        "classes": classes,
        "degraded": degraded_ids,
        "confusions": confusions(after_sets, order, table),
    }


def confusions(
    sets: Mapping[str, Mapping[str, Any]], order: list[str], table: ClassTable
) -> list[dict[str, Any]]:
    """The candidate's most frequent confusions over all sets."""
    found: list[dict[str, Any]] = []
    for name in order:
        raw = sets.get(name, {}).get("confusions")
        for pair in raw if isinstance(raw, list) else []:
            if not isinstance(pair, Mapping):
                continue
            true_id, pred_id = int(pair["true_id"]), int(pair["pred_id"])
            truth, predicted = table.display(true_id), table.display(pred_id)
            found.append(
                {
                    "true_id": true_id,
                    "true_part_number": truth.part_number,
                    "true_description": truth.description,
                    "pred_id": pred_id,
                    "pred_part_number": predicted.part_number,
                    "pred_description": predicted.description,
                    "count": int(pair["count"]),
                    "share": float(pair["share"]),
                    "set": name,
                }
            )
    found.sort(key=lambda row: (-row["count"], -row["share"]))
    return found[:TOP_CONFUSIONS]


def warnings(report: Mapping[str, Any]) -> list[str]:
    rows = {row["class_id"]: row for row in report.get("classes", [])}
    lines = []
    for class_id in report.get("degraded", []):
        row = rows[class_id]
        name = row.get("part_number") or f"class {class_id}"
        lines.append(
            f"{name} ({class_id}) recognized worse: {row['before']:.1%} → {row['after']:.1%} "
            f"on {row['set']} ({row['support']} crops)"
        )
    return lines


def describe(report: Mapping[str, Any]) -> list[str]:
    lines = [f"[WARNING] {line}" for line in warnings(report)]
    if not report.get("base_available"):
        lines.append("[NOTE] no class report of the base bundle, candidate values only")
    return lines
