#!/usr/bin/env python3
"""Recompute the decisions of logged inspections under other pool settings.

Every shot row carries the pool evidence after that shot, so inspections can be replayed
under another `w_out`, other thresholds or shot budget without images or a GPU, using the
same rule as the service.

    python scripts/replay_log.py /station/data/log/inspections.db
    python scripts/replay_log.py inspections.db --registry /station/models --w-out 0.01 0.02
    python scripts/replay_log.py inspections.db --registry /station/models --w-out 0.05 --fit-thresholds
    python scripts/replay_log.py inspections.db --accept-at 0.97 --final-at 0.8 --max-shots 3

`--truth correct` treats every bag as correctly packed (the reject rate is then the FRR);
`--truth FILE.csv` reads `inspection_id,label` (1 = correct, 0 = faulty) and also reports FAR.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from enaible2_core.bag import pool
from enaible2_core.bag.policy import EvidenceSet, PoolSettings, refit
from inference.session import evidence_from_json, replay_decision


@dataclass
class Logged:
    inspection_id: str
    bundle_id: str
    decision: str
    max_shots: int
    w_out: float
    accept_at: float
    final_at: float
    kinds: list[str]
    evidences: list[pool.Evidence]


def load(db: Path) -> list[Logged]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    shots: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in conn.execute(
        "SELECT inspection_id, shot_index, kind, evidence FROM shots ORDER BY inspection_id, shot_index"
    ):
        shots[row["inspection_id"]].append(row)
    out: list[Logged] = []
    columns = {r["name"] for r in conn.execute("PRAGMA table_info(inspections)")}
    order = "seq" if "seq" in columns else "created_at, rowid"  # schema 1 had no counter
    for row in conn.execute(f"SELECT * FROM inspections ORDER BY {order}"):
        rows = shots.get(row["id"], [])
        if not rows or row["decision"] in ("need_more",):
            continue
        out.append(
            Logged(
                inspection_id=row["id"],
                bundle_id=row["bundle_id"],
                decision=row["decision"],
                max_shots=int(row["max_shots"] or len(rows)),
                w_out=float(row["w_out"]),
                accept_at=float(row["accept_at"]),
                final_at=float(row["final_at"]),
                kinds=[r["kind"] for r in rows],
                evidences=[evidence_from_json(json.loads(r["evidence"])) for r in rows],
            )
        )
    conn.close()
    return out


def read_truth(spec: str | None, cases: list[Logged]) -> dict[str, int] | None:
    if spec is None:
        return None
    if spec in ("correct", "faulty"):
        return {c.inspection_id: int(spec == "correct") for c in cases}
    with Path(spec).open(newline="", encoding="utf-8") as handle:
        return {r["inspection_id"]: int(r["label"]) for r in csv.DictReader(handle)}


class Thresholds:
    """Thresholds per bundle and settings: refitted from the bundle's evidence, or given."""

    def __init__(self, registry: Path | None) -> None:
        self.registry = registry
        self._evidence: dict[str, EvidenceSet] = {}
        self._fits: dict[tuple[str, str], tuple[float, float]] = {}

    def get(self, case: Logged, settings: PoolSettings | None) -> tuple[float, float, float]:
        if settings is None:
            return case.w_out, case.accept_at, case.final_at
        if settings.accept_at is not None and settings.final_at is not None:
            return settings.w_out, settings.accept_at, settings.final_at
        key = (case.bundle_id, settings.config_hash())
        if key not in self._fits:
            if self.registry is None:
                raise SystemExit("--registry is needed to refit thresholds for another w_out/targets")
            if case.bundle_id not in self._evidence:
                from enaible2_core.bundle import Registry

                bundle = Registry(self.registry).open(case.bundle_id)
                self._evidence[case.bundle_id] = EvidenceSet.load(bundle.evidence_path)
            fitted = refit(self._evidence[case.bundle_id], settings, check_edge=False)
            self._fits[key] = (fitted.accept_at, fitted.final_at)
        accept_at, final_at = self._fits[key]
        return settings.w_out, settings.accept_at or accept_at, settings.final_at or final_at


def replay(
    cases: list[Logged],
    settings: PoolSettings | None,
    thresholds: Thresholds,
    *,
    max_shots: int | None,
    any_shot: bool = False,
    repeat_prior: bool = False,
    truth: dict[str, int] | None,
) -> dict[str, Any]:
    reasons: Counter[str] = Counter()
    accepted = changed = undecided = 0
    shots_used: list[int] = []
    fr = fa = n_pos = n_neg = 0
    for case in cases:
        w_out, accept_at, final_at = thresholds.get(case, settings)
        budget = max_shots or case.max_shots
        evidences = case.evidences[:budget]
        rule = pool.Policy(accept_at=accept_at, final_at=final_at, max_shots=budget)
        decision = replay_decision(
            evidences,
            case.kinds[:budget],
            rule,
            w_out=w_out,
            any_shot=any_shot,
            repeat_prior=repeat_prior,
        )
        if decision is None:
            undecided += 1
            reasons["undecided (more shots than logged)"] += 1
            continue
        reasons[decision.reason] += 1
        accepted += int(decision.accepted)
        shots_used.append(decision.shots_used)
        logged_accept = case.decision == "accept"
        if case.decision in ("accept", "reject") and logged_accept != decision.accepted:
            changed += 1
        if truth is not None and case.inspection_id in truth:
            if truth[case.inspection_id] == 1:
                n_pos += 1
                fr += int(not decision.accepted)
            else:
                n_neg += 1
                fa += int(decision.accepted)
    decided = len(cases) - undecided
    out: dict[str, Any] = {
        "cases": len(cases),
        "accept_rate": accepted / decided if decided else None,
        "mean_shots": sum(shots_used) / len(shots_used) if shots_used else None,
        "changed_vs_log": changed,
        "undecided": undecided,
        "reasons": dict(reasons),
    }
    if truth is not None:
        out["frr"] = fr / n_pos if n_pos else None
        out["far"] = fa / n_neg if n_neg else None
        out["n_correct"], out["n_faulty"] = n_pos, n_neg
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("db", type=Path)
    parser.add_argument("--registry", type=Path, help="model registry root, for refits")
    parser.add_argument("--w-out", type=float, nargs="*", default=[])
    parser.add_argument("--accept-target", type=float)
    parser.add_argument("--final-target", type=float)
    parser.add_argument("--accept-at", type=float)
    parser.add_argument("--final-at", type=float)
    parser.add_argument("--max-shots", type=int)
    parser.add_argument(
        "--fit-thresholds",
        action="store_true",
        help="fit accept_at/final_at against the targets instead of the fixed defaults",
    )
    parser.add_argument(
        "--any-shot", action="store_true", help="let shake frames accept early too (analysis only)"
    )
    parser.add_argument(
        "--repeat-prior",
        action="store_true",
        help="count the multiplicity once per shot (plain product; folded evidence only)",
    )
    parser.add_argument("--truth", help="'correct', 'faulty' or a CSV inspection_id,label")
    parser.add_argument("--json", action="store_true", help="print JSON lines instead of a table")
    args = parser.parse_args(argv)

    cases = load(args.db)
    truth = read_truth(args.truth, cases)
    thresholds = Thresholds(args.registry)
    grid: list[tuple[str, PoolSettings | None]] = [("as logged", None)]
    extra: dict[str, Any] = {}
    for key in ("accept_target", "final_target", "accept_at", "final_at"):
        if getattr(args, key) is not None:
            extra[key] = getattr(args, key)
    fitted = {"accept_at": None, "final_at": None} if args.fit_thresholds else {}
    for w_out in args.w_out or ([pool.DEFAULT_W_OUT] if extra or fitted else []):
        label = " ".join(f"{k}={v:g}" for k, v in extra.items()) + (" fitted" if fitted else "")
        grid.append((f"w_out={w_out:g} {label}".rstrip(), PoolSettings(w_out=w_out, **{**fitted, **extra})))

    rows = []
    for name, settings in grid:
        result = replay(
            cases,
            settings,
            thresholds,
            max_shots=args.max_shots,
            any_shot=args.any_shot,
            repeat_prior=args.repeat_prior,
            truth=truth,
        )
        rows.append({"setting": name, **result})
    if args.json:
        for row in rows:
            print(json.dumps(row))
        return 0
    print(f"{len(cases)} decided inspections from {args.db}")
    header = f"{'setting':44} {'accept':>7} {'FRR':>7} {'FAR':>7} {'shots':>6} {'changed':>8}  reasons"
    print(header)
    print("-" * len(header))
    for row in rows:

        def pct(value: float | None) -> str:
            return "-" if value is None else f"{100 * value:6.2f}%"

        shots = "-" if row["mean_shots"] is None else f"{row['mean_shots']:.2f}"
        print(
            f"{row['setting']:44} {pct(row['accept_rate']):>7} {pct(row.get('frr')):>7} {pct(row.get('far')):>7} "
            f"{shots:>6} {row['changed_vs_log']:>8}  {row['reasons']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
