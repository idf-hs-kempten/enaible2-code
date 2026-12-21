"""Pool fit: temperature, evidence and thresholds of the evidence pool for one blob.

Writes `evidence-synth.npz`, `pool_policy.json` (only on success) and
`pool_fit_report.json`. Exit code 0 on success, 2 when the fit collapses or the edge is
near (not an error with `--warn-only`), 1 otherwise. See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from enaible2_core.bag import pool
from enaible2_core.bag.policy import (
    EDGE_FACTORS,
    EDGE_JUMP,
    EvidenceSet,
    PoolPolicy,
    PoolSettings,
    Sampling,
    above_target,
    collapsed,
    edge_check,
    refit,
)
from enaible2_core.calibration import fit_temperature, softmax
from enaible2_core.contracts.bag import BOM, BagObservation

from enaible2_train.bag import cases as case_builder
from enaible2_train.bag import synth, synth_logits
from enaible2_train.data import atomic

REPORT_SCHEMA_VERSION = 1

DEFAULT_SEED = 42
DEFAULT_SYNTH_BAGS = 6000
DEFAULT_FAULTY_PER_BAG = 8

REAL_SET = "eval-bags"
"""Name of the real evaluation set in `measured`."""

EVIDENCE_FILE = "evidence-synth.npz"
POLICY_FILE = "pool_policy.json"
REPORT_FILE = "pool_fit_report.json"

Item = tuple[str, int, str, BOM, list[BagObservation], int]
"""`(unit, label, fault type, bill of materials, observations, running number)`."""


class FitFailedError(ValueError):
    """The fit collapsed or the edge is near (exit code 2)."""


@dataclass(frozen=True)
class Case:
    """A calibration or measurement case with its prior-free evidence."""

    unit: str
    label: int
    fault: str
    evidence: pool.Evidence


def clopper_pearson(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval."""
    from scipy import stats

    if total == 0:
        return 0.0, 1.0
    low = (
        0.0
        if successes == 0
        else float(stats.beta.ppf(alpha / 2, successes, total - successes + 1))
    )
    high = (
        1.0
        if successes == total
        else float(stats.beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    )
    return low, high


def probability_table(ids: np.ndarray, logits: np.ndarray, temperature: float) -> dict[str, Any]:
    """`annotation_id` -> calibrated probabilities, as `cases.observation_of` reads them."""
    probabilities = softmax(logits, temperature)
    return {str(key): probabilities[row].tolist() for row, key in enumerate(ids)}


def items_of(
    units: Sequence[case_builder.Unit],
    table: dict[str, Any],
    class_ids: tuple[int, ...],
    *,
    seed: int = DEFAULT_SEED,
    faulty_per_bag: int = DEFAULT_FAULTY_PER_BAG,
) -> Iterator[Item]:
    """Every bag as recorded plus up to `faulty_per_bag` injected faults."""
    for n, case in enumerate(
        case_builder.build_cases(units, seed=seed, faulty_per_bag=faulty_per_bag)
    ):
        shots = [case_builder.observation_of(case, shot, table, class_ids) for shot in case.shots]
        yield case.unit_id, case.label, case.fault_type, case_builder.bom_of(case.bom), shots, n


def real_items(
    run: Path,
    temperature: float,
    class_ids: tuple[int, ...],
    *,
    units_path: Path,
    instances_path: Path,
    seed: int = DEFAULT_SEED,
    faulty_per_bag: int = DEFAULT_FAULTY_PER_BAG,
) -> Iterator[Item]:
    """The real set from a training run's `predictions.jsonl` and `logits.npy`.

    The run must have evaluated exactly the crops of `instances_path`.
    """
    with (run / "predictions.jsonl").open(encoding="utf-8") as handle:
        ids = [str(json.loads(line)["annotation_id"]) for line in handle if line.strip()]
    logits = np.load(run / "logits.npy", allow_pickle=False)
    if len(ids) != len(logits):
        raise ValueError(f"{run}: {len(ids)} predictions, {len(logits)} logit rows")
    probabilities = softmax(logits, temperature)
    table = {key: probabilities[row].tolist() for row, key in enumerate(ids)}
    units, _ = case_builder.inspectable(
        case_builder.read_units(units_path, instances_path), class_ids
    )
    units = case_builder.cover(units, table).units
    yield from items_of(units, table, class_ids, seed=seed, faulty_per_bag=faulty_per_bag)


def _evidence_of(item: Item, sampling: Sampling) -> Case:
    unit, label, fault, bom, observations, n = item
    found = pool.evidence(
        observations,
        bom,
        generator=np.random.default_rng([sampling.seed, n]),
        gate=sampling.gate,
        floor=sampling.floor,
        top_k=sampling.top_k,
        n_samples=sampling.n_samples,
        # The fit reads only Q(c*); without the written-out hypotheses a single-shot
        # case needs no tables.
        shown=False,
    )
    return Case(unit=unit, label=int(label), fault=fault, evidence=found)


def evidence_cases(items: Iterable[Item], *, sampling: Sampling, workers: int) -> list[Case]:
    """Evidence of every case, seeded per case with `(sampling.seed, n)`."""
    todo = list(items)
    work = partial(_evidence_of, sampling=sampling)
    if workers <= 1 or len(todo) < 64:
        return [work(item) for item in todo]
    # `fork`: the children inherit the cases instead of receiving them pickled; `imap`
    # keeps the input order.
    with get_context("fork").Pool(workers) as workers_pool:
        return list(workers_pool.imap(work, todo, chunksize=16))


def evidence_set(
    cases: Sequence[Case], *, state_dict_sha256: str, temperature: float, sampling: Sampling
) -> EvidenceSet:
    return EvidenceSet(
        cases=tuple(c.evidence for c in cases),
        labels=np.asarray([c.label for c in cases], dtype=np.int64),
        state_dict_sha256=state_dict_sha256,
        temperature=float(temperature),
        sampling=sampling,
    )


def bags_in(labels: np.ndarray) -> int:
    """Bags of an evidence set (one correct case each; a bag may yield fewer faulty cases)."""
    return int((np.asarray(labels) == 1).sum())


def measure(cases: Sequence[Case], rule: pool.Policy, w_out: float) -> dict[str, Any]:
    """The rule over every complete sequence, separately for correct and faulty cases."""
    decided = [
        pool.rule_over(pool.trace(c.evidence, w_out=w_out), c.evidence.failed, rule) for c in cases
    ]
    label = np.asarray([c.label for c in cases], dtype=np.int64)
    accepted = np.asarray([d.accepted for d in decided], dtype=bool)
    shots = np.asarray([d.shots_used for d in decided], dtype=np.int64)
    correct, faulty = label == 1, label == 0
    n_correct, n_faulty = int(correct.sum()), int(faulty.sum())
    if not n_correct or not n_faulty:
        raise ValueError(f"{n_correct} correct and {n_faulty} faulty cases")

    false_accepts = int((accepted & faulty).sum())
    by_fault: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for case, hit in zip(cases, accepted.tolist(), strict=True):
        if case.label == 0:
            by_fault[case.fault][1] += 1
            by_fault[case.fault][0] += int(hit)

    return {
        "correct": n_correct,
        "faulty": n_faulty,
        "false_accepts": false_accepts,
        "far_upper": round(clopper_pearson(false_accepts, n_faulty)[1], 5),
        "frr": round(int((~accepted & correct).sum()) / n_correct, 4),
        "shots_per_correct_bag": round(float(np.mean(shots[correct])), 2),
        "decided_after_shot_1": round(int((shots[correct] == 1).sum()) / n_correct, 3),
        "accepted_after_shot_1": round(
            int((accepted[correct] & (shots[correct] == 1)).sum()) / n_correct, 3
        ),
        "false_accepts_by_fault": {k: f"{a}/{n}" for k, (a, n) in sorted(by_fault.items())},
    }


def fit_and_check(
    evidence: EvidenceSet, settings: PoolSettings, *, fitted_at: str, strict: bool = True
) -> PoolPolicy:
    """`refit` with the edge check; raises `FitFailedError` unless `strict=False`."""
    try:
        return refit(evidence, settings, fitted_at=fitted_at, check_edge=True, strict=strict)
    except ValueError as error:
        raise FitFailedError(str(error)) from error


def diagnose(evidence: EvidenceSet, settings: PoolSettings) -> dict[str, Any]:
    """What can still be reported after a failed fit."""
    out: dict[str, Any] = {}
    try:
        policy = refit(evidence, settings, check_edge=False)
    except ValueError as error:
        out["fit_error"] = str(error)
        return out
    assert policy.fit is not None
    out["accept_at"] = policy.accept_at
    out["final_at"] = policy.final_at
    out["synth_frr"] = {
        "frr_accept": policy.fit.synth_frr_accept,
        "frr_final": policy.fit.synth_frr_final,
    }
    rows, near = edge_check(
        evidence, settings, (policy.fit.synth_frr_accept, policy.fit.synth_frr_final)
    )
    out["edge"] = rows
    out["edge_near"] = near
    return out


@dataclass(frozen=True)
class RealSet:
    """A labelled set of real bags and the training run that evaluated its crops."""

    run: Path
    """Run directory with `predictions.jsonl` and `logits.npy` of exactly these crops."""
    units: Path
    instances: Path


@dataclass(frozen=True)
class FitInputs:
    checkpoint: Path
    synth_logits: Path
    synth_instances: Path
    out: Path
    synth_bags: int = DEFAULT_SYNTH_BAGS
    allow_fewer_bags: bool = False
    """Take all bags when there are fewer than `synth_bags` instead of failing. A
    synthetic bag is one scene of the calibration corpus."""
    seed: int = DEFAULT_SEED
    faulty_per_bag: int = DEFAULT_FAULTY_PER_BAG
    settings: PoolSettings = field(default_factory=PoolSettings)
    workers: int = 1
    real: RealSet | None = None
    max_shots: int = 3
    warn_only: bool = False
    """Only report a collapse or a near edge (`warnings`) and still write the policy."""


def checkpoint_identity(checkpoint: Path) -> tuple[str, tuple[int, ...]]:
    """`(state_dict_sha256, class_ids)` of a core blob."""
    import torch
    from enaible2_core.artifacts.checkpoint_hash import state_dict_sha256

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "spec" not in blob or "state_dict" not in blob:
        raise ValueError(f"{checkpoint} is not a core blob (spec and state_dict missing)")
    return state_dict_sha256(blob["state_dict"]), tuple(int(c) for c in blob["spec"]["class_ids"])


def _log(message: str) -> None:
    print(message, flush=True)


def run(inputs: FitInputs) -> tuple[int, dict[str, Any]]:
    """The whole fit. Returns `(exit code, report)` and writes all files.

    Unexpected errors are re-raised after the report has been written.
    """
    started = time.monotonic()
    out = inputs.out
    out.mkdir(parents=True, exist_ok=True)
    for stale in (out / POLICY_FILE, out / REPORT_FILE):
        stale.unlink(missing_ok=True)
    fitted_at = datetime.now(UTC).isoformat(timespec="seconds")
    real = inputs.real
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "fitted_at": fitted_at,
        "status": "error",
        "error": None,
        "inputs": {
            "checkpoint": str(inputs.checkpoint),
            "synth_logits": str(inputs.synth_logits),
            "synth_instances": str(inputs.synth_instances),
            "synth_bags": inputs.synth_bags,
            "seed": inputs.seed,
            "faulty_per_bag": inputs.faulty_per_bag,
            "real_run": str(real.run) if real else None,
            "real_units": str(real.units) if real else None,
            "real_instances": str(real.instances) if real else None,
        },
        "settings": inputs.settings.model_dump(mode="json"),
        "config_hash": inputs.settings.config_hash(),
        "edge_factors": list(EDGE_FACTORS),
        "edge_jump_limit": EDGE_JUMP,
        "measured": {},
    }
    try:
        code = _fit(inputs, report, fitted_at)
    except Exception as error:
        report["status"] = "error"
        report["error"] = f"{type(error).__name__}: {error}"
        report["seconds"] = round(time.monotonic() - started, 1)
        try:
            _write_report(out, report)
        except OSError as write_error:
            print(f"report not writable: {write_error}", file=sys.stderr)
        raise
    report["seconds"] = round(time.monotonic() - started, 1)
    _write_report(out, report)
    return code, report


def _write_report(out: Path, report: dict[str, Any]) -> None:
    atomic.write_text(out / REPORT_FILE, json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def _fit(inputs: FitInputs, report: dict[str, Any], fitted_at: str) -> int:
    out = inputs.out
    digest, class_ids = checkpoint_identity(inputs.checkpoint)
    report["state_dict_sha256"] = digest
    report["num_classes"] = len(class_ids)

    ids, logits, truth, meta = synth_logits.read(inputs.synth_logits)
    if logits.shape[1] != len(class_ids):
        raise ValueError(f"{logits.shape[1]} logit columns, the model has {len(class_ids)} classes")
    if meta is not None:
        if meta.get("state_dict_sha256") != digest:
            raise ValueError(
                f"the synthetic logits come from {str(meta.get('state_dict_sha256'))[:12]}…, "
                f"the checkpoint is {digest[:12]}…; recompute them with bag.synth_logits"
            )
        if list(meta.get("class_ids", class_ids)) != list(class_ids):
            raise ValueError("the column order of the logits is not the checkpoint's")
    report["synth_logits_meta_checked"] = meta is not None

    temperature, at_bound = fit_temperature(logits, truth)
    report["temperature_at_bound"] = at_bound
    if at_bound and temperature > 1.0:
        raise ValueError(f"temperature {temperature} lies on the bound of the search")
    if at_bound:
        # Without a single mistake the NLL only falls with T. Such a set does not justify
        # sharper probabilities than the network gives by itself.
        temperature = 1.0
        _log("WARNING: the classifier makes no mistake on the calibration crops; using T = 1")
    report["temperature"] = temperature
    _log(f"temperature (synthetic): {temperature:.6f}")

    sampling = Sampling(seed=inputs.seed)
    report["sampling"] = sampling.model_dump()
    units = synth.read_units(inputs.synth_instances)
    if len(units) < inputs.synth_bags and not inputs.allow_fewer_bags:
        raise ValueError(
            f"{inputs.synth_instances} has {len(units)} bags, {inputs.synth_bags} requested"
        )
    table = probability_table(ids, logits, temperature)
    items = items_of(
        units[: min(inputs.synth_bags, len(units))],
        table,
        class_ids,
        seed=inputs.seed,
        faulty_per_bag=inputs.faulty_per_bag,
    )
    t0 = time.monotonic()
    cases = evidence_cases(items, sampling=sampling, workers=inputs.workers)
    del table
    evidence = evidence_set(
        cases, state_dict_sha256=digest, temperature=temperature, sampling=sampling
    )
    evidence_path = out / EVIDENCE_FILE
    evidence.save(evidence_path)
    _log(f"evidence: {len(cases)} cases in {time.monotonic() - t0:.0f} s -> {evidence_path}")
    report["n_cases"] = len(evidence.cases)
    report["synth_bags_used"] = bags_in(evidence.labels)
    report["n_negative"] = int((evidence.labels == 0).sum())

    try:
        policy = fit_and_check(
            evidence, inputs.settings, fitted_at=fitted_at, strict=not inputs.warn_only
        )
    except FitFailedError as error:
        report["status"] = "fit-failed"
        report["error"] = str(error)
        report["diagnosis"] = diagnose(evidence, inputs.settings)
        return 2
    assert policy.fit is not None
    report["policy"] = {
        "accept_at": policy.accept_at,
        "final_at": policy.final_at,
        "max_shots": inputs.max_shots,
        "temperature": policy.temperature,
        "w_out": policy.w_out,
    }
    report["synth_frr"] = {
        "frr_accept": policy.fit.synth_frr_accept,
        "frr_final": policy.fit.synth_frr_final,
    }
    report["synth_far"] = {
        "far_accept": policy.fit.synth_far_accept,
        "far_final": policy.fit.synth_far_final,
    }
    report["edge"] = policy.fit.edge
    report["edge_near"] = policy.fit.edge_near
    report["collapsed"] = collapsed(policy)
    report["thresholds"] = "fixed" if inputs.settings.manual else "fit"
    report["above_target"] = above_target(policy)
    report["synth_false_accepts"] = {
        "accept": round(policy.fit.synth_far_accept * policy.fit.n_negative),
        "final": round(policy.fit.synth_far_final * policy.fit.n_negative),
        "negatives": policy.fit.n_negative,
    }
    report["warnings"] = [
        name
        for name, hit in (
            ("collapsed", report["collapsed"]),
            ("edge_near", policy.fit.edge_near),
            ("above_target", report["above_target"]),
            ("temperature_at_bound", at_bound),
        )
        if hit
    ]
    for name in report["warnings"]:
        _log(f"WARNING: {name}; the policy is written anyway")
    if report["above_target"]:
        counts = report["synth_false_accepts"]
        _log(
            f"  the fixed thresholds accept {counts['accept']} / {counts['final']} of "
            f"{counts['negatives']} synthetic faulty cases (targets "
            f"{policy.accept_target:.4%} / {policy.final_target:.4%})"
        )
    _log(
        f"thresholds (w_out={policy.w_out:.4g}): accept_at {policy.accept_at:.6f}, "
        f"final_at {policy.final_at:.6f}"
    )

    if inputs.real is not None:
        real_cases = evidence_cases(
            real_items(
                inputs.real.run,
                evidence.temperature,
                class_ids,
                units_path=inputs.real.units,
                instances_path=inputs.real.instances,
                seed=inputs.seed,
                faulty_per_bag=inputs.faulty_per_bag,
            ),
            sampling=sampling,
            workers=inputs.workers,
        )
        found = measure(real_cases, policy.rule(inputs.max_shots), policy.w_out)
        report["measured"][REAL_SET] = found
        _log(
            f"{REAL_SET}: FRR {found['frr']:.2%}, false accepts "
            f"{found['false_accepts']}/{found['faulty']}"
        )

    policy.save(out / POLICY_FILE)
    report["status"] = "ok"
    return 0


def fraction(value: str) -> float:
    """`1/20` or `0.05`."""
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="core classifier blob")
    parser.add_argument(
        "--synth-logits",
        type=Path,
        required=True,
        help="prefix of <p>-ids.npy, <p>-logits.npy, <p>-truth.npy (bag.synth_logits)",
    )
    parser.add_argument(
        "--synth-instances",
        type=Path,
        required=True,
        help="instances.jsonl of the calibration corpus",
    )
    parser.add_argument("--synth-bags", type=int, default=DEFAULT_SYNTH_BAGS)
    parser.add_argument(
        "--allow-fewer-bags",
        action="store_true",
        help="if there are fewer bags (= scenes) than --synth-bags, take all instead of failing",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--faulty-per-bag", type=int, default=DEFAULT_FAULTY_PER_BAG)
    parser.add_argument("--w-out", type=fraction, default=pool.DEFAULT_W_OUT, help="e.g. 1/100")
    parser.add_argument("--accept-target", type=fraction, default=pool.DEFAULT_ACCEPT_TARGET)
    parser.add_argument("--final-target", type=fraction, default=pool.DEFAULT_FINAL_TARGET)
    parser.add_argument(
        "--accept-at",
        type=fraction,
        default=pool.DEFAULT_ACCEPT_AT,
        help="fixed threshold of the early accept",
    )
    parser.add_argument(
        "--final-at", type=fraction, default=pool.DEFAULT_FINAL_AT, help="fixed final threshold"
    )
    parser.add_argument(
        "--fit-thresholds",
        action="store_true",
        help="fit the thresholds to the targets instead of using --accept-at/--final-at",
    )
    parser.add_argument(
        "--max-shots", type=int, default=3, help="photographs per bag, for the measurement"
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    real = parser.add_argument_group("real evaluation set", "optional; give all three or none")
    real.add_argument(
        "--real-run",
        type=Path,
        default=None,
        help="training run directory with predictions.jsonl and logits.npy of the real crops",
    )
    real.add_argument("--units", type=Path, default=None, help="units.jsonl of the real bags")
    real.add_argument(
        "--real-instances", type=Path, default=None, help="instances.jsonl of the real bags"
    )
    parser.add_argument(
        "--warn-only",
        action="store_true",
        help="report a collapse or a near edge under `warnings` and still write the policy",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    given = [args.real_run, args.units, args.real_instances]
    if any(v is not None for v in given) and not all(v is not None for v in given):
        parser.error("--real-run, --units and --real-instances go together")

    try:
        settings = PoolSettings(
            w_out=args.w_out,
            accept_target=args.accept_target,
            final_target=args.final_target,
            accept_at=None if args.fit_thresholds else args.accept_at,
            final_at=None if args.fit_thresholds else args.final_at,
        )
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    inputs = FitInputs(
        checkpoint=args.checkpoint,
        synth_logits=args.synth_logits,
        synth_instances=args.synth_instances,
        out=args.out,
        synth_bags=args.synth_bags,
        allow_fewer_bags=args.allow_fewer_bags,
        seed=args.seed,
        faulty_per_bag=args.faulty_per_bag,
        settings=settings,
        workers=max(1, args.workers),
        real=(
            RealSet(run=args.real_run, units=args.units, instances=args.real_instances)
            if args.real_run is not None
            else None
        ),
        max_shots=args.max_shots,
        warn_only=args.warn_only,
    )
    try:
        code, report = run(inputs)
    except Exception as error:
        print(f"ERROR: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if code == 2:
        print(f"FIT REJECTED: {report['error']}", file=sys.stderr)
    else:
        print(f"written: {args.out / POLICY_FILE}, {args.out / REPORT_FILE}")
    return code


if __name__ == "__main__":
    sys.exit(main())
