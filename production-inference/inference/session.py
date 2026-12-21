"""One inspection as a sequence of shots, decided online by the evidence pool.

After shot k the evidence covers shots 1..k (built incrementally by one
`pool.EvidenceBuilder`), so the answer is causal and the same on every repeat:

    Q_k = pool.trace(evidence_k, w_out)[k]
    decision = pool.rule_step([Q_1..Q_k], failed, policy.rule(max_shots), eligible)

Frames taken while shaking count as evidence but never accept early. The evidence is logged
with every shot, so decisions can be replayed under other settings without images.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np

from enaible2_core.bag import pool
from enaible2_core.bag.policy import PoolPolicy, PoolSettings
from enaible2_core.bundle.manifest import ClassTable
from enaible2_core.contracts import BBox
from enaible2_core.contracts.bag import BOM, BagObservation, BOMEntry
from enaible2_core.contracts.instances import ClassifiedInstance
from enaible2_core.station.api import (
    CountLine,
    DetectionOut,
    InspectionCreate,
    ShotKind,
    ShotResult,
)
from inference.pipeline import ShotAnalysis

TOP_K_LOGGED = 3


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def stable_int(text: str) -> int:
    """A 32-bit integer from a string, identical on every machine and Python run."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def generator_for(seed: int, inspection_id: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), stable_int(inspection_id)])


def observation_of(analysis: ShotAnalysis, *, inspection_id: str, shot_index: int) -> BagObservation:
    class_ids = tuple(int(c) for c in analysis.class_ids)
    instances = []
    for det, row in zip(analysis.detections, analysis.probabilities, strict=True):
        x, y, w, h = det.box_xywh
        instances.append(
            ClassifiedInstance(
                bbox=BBox(x1=x, y1=y, x2=x + max(w, 1e-3), y2=y + max(h, 1e-3)),
                score=det.score,
                source="sam3",
                probs=tuple(float(p) for p in row),
                class_ids=class_ids,
            )
        )
    return BagObservation(
        capture_id=inspection_id,
        shot_index=shot_index,
        image_id=f"{inspection_id}_{shot_index}",
        instances=tuple(instances),
    )


def evidence_to_json(found: pool.Evidence) -> dict[str, Any]:
    """The pool evidence after a shot, as JSON for the data log.

    Complete evidence carries `layers` (per shot the log-sums over all hypotheses by number of
    foreign parts) plus a few written-out hypotheses; folded evidence carries `foreign`. NaN is
    written as `null` and infinities as strings, since JSON has neither.
    """

    def numbers(values: np.ndarray) -> list[float | str | None]:
        return [
            None if np.isnan(v) else float(v) if np.isfinite(v) else ("inf" if v > 0 else "-inf")
            for v in values
        ]

    return {
        "candidates": None if found.candidates is None else found.candidates.tolist(),
        "index": int(found.index),
        "contributions": [None if c is None else numbers(c) for c in found.contributions],
        "failed": [bool(f) for f in found.failed],
        "gate": found.gate,
        "foreign": None
        if found.foreign is None
        else [None if f is None else numbers(f) for f in found.foreign],
        "named": None
        if found.named is None
        else [[[int(c), int(q)] for c, q in parts] for parts in found.named],
        "masses": None if found.masses is None else found.masses.tolist(),
        "layers": None
        if found.layers is None
        else [None if layer is None else numbers(layer) for layer in found.layers],
    }


def evidence_from_json(data: dict[str, Any]) -> pool.Evidence:
    """Inverse of `evidence_to_json`. Entries without `layers` and `named` load as folded evidence."""

    def array(values: list[float | str | None]) -> np.ndarray:
        return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)

    candidates = data.get("candidates")
    foreign = data.get("foreign")
    named = data.get("named")
    masses = data.get("masses")
    layers = data.get("layers")
    return pool.Evidence(
        candidates=None if candidates is None else np.asarray(candidates, dtype=np.int64),
        index=int(data["index"]),
        contributions=tuple(None if c is None else array(c) for c in data["contributions"]),
        failed=tuple(bool(f) for f in data["failed"]),
        gate=data.get("gate", 1.0),
        foreign=None if foreign is None else tuple(None if f is None else array(f) for f in foreign),
        named=None if named is None else tuple(tuple((int(c), int(q)) for c, q in parts) for parts in named),
        masses=None if masses is None else np.asarray(masses, dtype=np.float64),
        layers=None if layers is None else tuple(None if layer is None else array(layer) for layer in layers),
    )


@dataclass
class ShotRecord:
    inspection_id: str
    shot_index: int
    kind: ShotKind
    created_at: str
    confidence: float | None
    count_ok: bool
    n_detections: int
    failed: bool
    evidence: dict[str, Any]
    c_hat: dict[str, Any] | None
    detections: list[dict[str, Any]]
    timings: dict[str, float]
    decision: str
    reason: str | None


@dataclass
class Snapshot:
    """What an inspection was created under; later config or model changes do not reach it."""

    bundle_id: str
    state_dict_sha256: str
    class_table: ClassTable
    model_class_ids: tuple[int, ...]
    policy: PoolPolicy
    policy_source: str
    settings: PoolSettings
    config_hash: str


class InspectionSession:
    def __init__(self, request: InspectionCreate, snapshot: Snapshot, *, max_shots: int) -> None:
        self.request = request
        self.inspection_id = request.inspection_id
        self.snapshot = snapshot
        self.max_shots = max_shots
        self.created_at = now_iso()
        self.touched = time.monotonic()
        self.bom = BOM(entries=tuple(BOMEntry(class_id=ln.class_id, quantity=ln.qty) for ln in request.bom))
        model = set(snapshot.model_class_ids)
        self.unknown_classes = sorted(ln.class_id for ln in request.bom if ln.class_id not in model)
        self.rule = snapshot.policy.rule(max_shots)
        self.observations: list[BagObservation] = []
        self.kinds: list[ShotKind] = []
        self.values: list[float | None] = []
        self.analyses: list[ShotAnalysis] = []
        self.results: list[ShotResult] = []
        self.images: dict[int, bytes] = {}
        self.decision: pool.Decision | None = None
        self._final_state: str | None = None
        self.final_reason: str | None = None
        self._evidence: pool.EvidenceBuilder | None = None
        """Cached pool state of the committed shots (see `_builder`)."""
        # Re-entrant: a future that finished before its done-callback was attached runs the
        # callback in the submitting thread, which still holds this lock.
        self.lock = threading.RLock()
        self.pending: dict[int, Future[ShotResult]] = {}

    # -- state -----------------------------------------------------------------

    @property
    def next_index(self) -> int:
        return len(self.results)

    @property
    def final_state(self) -> str | None:
        return self._final_state

    @final_state.setter
    def final_state(self, value: str | None) -> None:
        self._final_state = value
        if value is not None:
            # Closed for good: no further shot can use the pool state. Every way to close
            # an inspection (decision, abort, fault, expiry) sets this, so none keeps it.
            self._evidence = None

    @property
    def closed(self) -> bool:
        return self.final_state is not None

    def touch(self) -> None:
        self.touched = time.monotonic()

    # -- the pool --------------------------------------------------------------

    def check_order(self) -> None:
        """Raise `pool.OrderTooLargeError` if the pool cannot decide an order of this size."""
        self._builder()

    def _builder(self) -> pool.EvidenceBuilder:
        """The pool state for exactly the committed shots.

        Rebuilt from `observations` when it holds a different number of shots or is broken (for
        example after a shot failed after the builder took it). A rebuild gives the same numbers.
        """
        builder = self._evidence
        if builder is None or builder.broken or len(builder) != len(self.observations):
            sampling = self.snapshot.policy.sampling
            builder = pool.EvidenceBuilder(
                self.bom,
                generator=generator_for(sampling.seed, self.inspection_id),
                gate=sampling.gate,
                floor=sampling.floor,
                top_k=sampling.top_k,
                n_samples=sampling.n_samples,
            )
            self._evidence = None
            for observation in self.observations:
                builder.add(observation)
            self._evidence = builder
        return builder

    def add_shot(self, index: int, kind: ShotKind, analysis: ShotAnalysis) -> tuple[ShotResult, ShotRecord]:
        """Account one shot. The caller holds `self.lock` and has checked the index."""
        if index != self.next_index:
            raise ValueError(f"shot {index} but {self.next_index} expected")
        if self.closed:
            raise ValueError("inspection is closed")
        t0 = time.perf_counter()
        policy = self.snapshot.policy
        observation = observation_of(analysis, inspection_id=self.inspection_id, shot_index=index)
        observations = [*self.observations, observation]
        kinds = [*self.kinds, kind]
        # Same numbers as `pool.evidence(observations, ...)` with the policy's sampling,
        # without recomputing the earlier shots (see `_builder`).
        builder = self._builder()
        try:
            builder.add(observation)
            found = builder.evidence()
        except BaseException:
            self._evidence = None
            raise
        # Causal: the value after shot j stays what it was when shot j arrived. Recomputing
        # it with the grown candidate set could let an earlier shot accept retroactively.
        values = [*self.values, pool.trace(found, w_out=policy.w_out)[-1]]
        eligible = [k == "still" for k in kinds]
        decision = pool.rule_step(values, list(found.failed), self.rule, eligible=eligible)
        explanation = pool.explain(found, self.bom.class_ids, w_out=policy.w_out)
        pool_ms = 1000.0 * (time.perf_counter() - t0)

        bom_lines, foreign, c_hat = self._bom_lines(explanation, analysis)
        timings = {k: round(v, 2) for k, v in analysis.timings_ms.items()}
        timings["pool_ms"] = round(pool_ms, 2)

        state = "need_more"
        reason = None
        if decision is not None:
            state = "accept" if decision.accepted else "reject"
            reason = decision.reason
        count_ok = not found.failed[-1]
        result = ShotResult(
            inspection_id=self.inspection_id,
            shot_index=index,
            kind=kind,
            decision=state,  # type: ignore[arg-type]
            reason=reason,
            confidence=values[-1],
            confidences=list(values),
            accept_at=policy.accept_at,
            final_at=policy.final_at,
            shots_used=decision.shots_used if decision is not None else index + 1,
            max_shots=self.max_shots,
            count_ok=count_ok,
            n_detections=len(analysis.detections),
            count_lines=bom_lines,
            foreign=foreign,
            detections=self._detections_out(analysis),
            timings_ms=timings,
        )
        record = ShotRecord(
            inspection_id=self.inspection_id,
            shot_index=index,
            kind=kind,
            created_at=now_iso(),
            confidence=values[-1],
            count_ok=count_ok,
            n_detections=len(analysis.detections),
            failed=bool(found.failed[-1]),
            evidence=evidence_to_json(found),
            c_hat=c_hat,
            detections=self._detections_log(analysis),
            timings=timings,
            decision=state,
            reason=reason,
        )
        # Commit only after everything above succeeded: a failure leaves the session as it was.
        self.observations = observations
        self.kinds = kinds
        self.values = values
        self.analyses.append(analysis)
        self.results.append(result)
        if decision is not None:
            self.decision = decision
            self.final_state = state
            self.final_reason = reason
        return result, record

    # -- presentation ----------------------------------------------------------

    def _bom_lines(
        self, explanation: pool.Explanation | None, analysis: ShotAnalysis
    ) -> tuple[list[CountLine], int, dict[str, Any] | None]:
        table = self.snapshot.class_table
        lines: list[CountLine] = []
        if explanation is not None:
            best = dict(zip(explanation.class_ids, explanation.best[:-1], strict=True))
            for entry in self.bom.entries:
                display = table.display(entry.class_id)
                lines.append(
                    CountLine(
                        class_id=entry.class_id,
                        part_number=display.part_number,
                        description=display.description,
                        expected=entry.quantity,
                        actual=int(best[entry.class_id]),
                        missing=int(explanation.missing.get(entry.class_id, 0)),
                        extra=int(explanation.extra.get(entry.class_id, 0)),
                    )
                )
            c_hat = {
                "source": "pool",
                "class_ids": list(explanation.class_ids),
                "best": list(explanation.best),
                "best_confidence": explanation.best_confidence,
            }
            return lines, int(explanation.foreign), c_hat

        # No countable shot: show the per-crop argmax counts of this shot.
        top = (
            [int(analysis.class_ids[int(i)]) for i in analysis.probabilities.argmax(axis=1)]
            if len(analysis.detections)
            else []
        )
        counts = Counter(top)
        bom_ids = set(self.bom.class_ids)
        for entry in self.bom.entries:
            display = table.display(entry.class_id)
            actual = counts.get(entry.class_id, 0)
            lines.append(
                CountLine(
                    class_id=entry.class_id,
                    part_number=display.part_number,
                    description=display.description,
                    expected=entry.quantity,
                    actual=actual,
                    missing=max(0, entry.quantity - actual),
                    extra=max(0, actual - entry.quantity),
                )
            )
        foreign = sum(n for c, n in counts.items() if c not in bom_ids)
        return lines, foreign, {"source": "argmax", "counts": {str(k): v for k, v in counts.items()}}

    @staticmethod
    def _detections_out(analysis: ShotAnalysis) -> list[DetectionOut]:
        out: list[DetectionOut] = []
        for i, det in enumerate(analysis.detections):
            row = analysis.probabilities[i]
            col = int(row.argmax())
            out.append(
                DetectionOut(
                    box_xywh=det.box_xywh,
                    superclass=det.superclass,
                    score=det.score,
                    class_id=int(analysis.class_ids[col]),
                    confidence=float(row[col]),
                    p_valid=None if analysis.p_valid is None else float(analysis.p_valid[i]),
                )
            )
        return out

    @staticmethod
    def _detections_log(analysis: ShotAnalysis) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for i, det in enumerate(analysis.detections):
            row = analysis.probabilities[i]
            order = np.argsort(-row)[:TOP_K_LOGGED]
            rows.append(
                {
                    "superclass": det.superclass,
                    "box_xywh": [round(float(v), 2) for v in det.box_xywh],
                    "score": round(float(det.score), 5),
                    "top": [[int(analysis.class_ids[int(j)]), round(float(row[int(j)]), 6)] for j in order],
                    "conf_score": None if analysis.conf_score is None else float(analysis.conf_score[i]),
                    "p_valid": None if analysis.p_valid is None else float(analysis.p_valid[i]),
                    "mask_coverage": det.mask_coverage,
                }
            )
        return rows


def replay_decision(
    evidences: Sequence[pool.Evidence],
    kinds: Sequence[str],
    policy: pool.Policy,
    *,
    w_out: float,
    any_shot: bool = False,
    repeat_prior: bool = False,
) -> pool.Decision | None:
    """Replay the online decision under other settings from the logged evidence.

    `any_shot` lets every frame accept early, not only stills.
    """
    values: list[float | None] = []
    failed: list[bool] = []
    for k, found in enumerate(evidences):
        values.append(pool.trace(found, w_out=w_out, repeat_prior=repeat_prior)[k])
        failed.append(bool(found.failed[k]))
        eligible = None if any_shot else [kind == "still" for kind in kinds[: k + 1]]
        decision = pool.rule_step(values, failed, policy, eligible=eligible)
        if decision is not None:
            return decision
    return None
