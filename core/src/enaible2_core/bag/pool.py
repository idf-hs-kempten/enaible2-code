"""Evidence pool: combines the captures of one bag into Q(c*), the probability that the bag
holds exactly the ordered parts.

Two computations share prior, count gate and decision rule: `complete` (default, exact, no
sampling) and `folded` (sampled candidates, for large orders and gates below 1). The
derivation is in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from enaible2_core.bag import complete, poisson
from enaible2_core.bag.build import build
from enaible2_core.contracts.bag import BOM, BagObservation

LOG_FLOOR = 1e-300
DEFAULT_MAX_BOX = 160_000
"""Largest DP table of the sampled computations, about 5 s per capture.

Every order of up to 17 parts stays below it. An order that could exceed it is refused
(`OrderTooLargeError`): leaving out the hypotheses that do not fit would raise `Q(c*)`.
"""

DEFAULT_W_OUT = 1 / 100
"""Prior factor per foreign part, tuned together with the fixed thresholds.

A foreign class must be supported 100 times better than the ordered one before it flips the
occupancy. Re-check the thresholds on your data when changing it.
"""


class OrderTooLargeError(ValueError):
    """The order has too many parts or part types for the bag decision."""


def refuse_large_order(n_parts: int, n_classes: int, max_box: int = DEFAULT_MAX_BOX) -> None:
    """Refuse an order whose hypotheses do not all fit into DP tables of `max_box` states."""
    box = poisson.largest_box(n_parts, n_classes + 1)
    if box > max_box:
        raise OrderTooLargeError(
            f"{n_parts} parts of {n_classes} types are too many for the bag decision "
            f"({box} states, limit {max_box})"
        )


def log_prior(
    candidates: np.ndarray | Sequence[tuple[int, ...]], *, w_out: float = DEFAULT_W_OUT
) -> np.ndarray:
    """`n_out(c) * ln w_out`, the part of the prior that is not already in the DP.

    The DP posterior `Pr_k(c)` already carries `M(c)`. `n_out` is the foreign column of `build`.
    """
    if not 0.0 < w_out <= 1.0:
        raise ValueError(
            f"w_out {w_out} must lie in (0, 1]: 1.0 is the uniform prior, smaller "
            "penalises foreign parts, 0 would veto every foreign class"
        )
    foreign: np.ndarray = np.asarray(candidates, dtype=np.float64)[:, -1]
    return foreign * float(np.log(w_out))


def log_multiplicity(candidates: np.ndarray | Sequence[tuple[int, ...]]) -> np.ndarray:
    """`ln M(c) = ln(n! / prod_j c_j!)` per candidate, the foreign column counted as one class.

    Exact up to one foreign part; for two or more `r!` makes it a lower bound, which keeps
    their weight an upper bound. Computed from integers so it does not depend on libm.
    """
    rows = np.asarray(candidates, dtype=np.int64)
    out = np.empty(len(rows), dtype=np.float64)
    for r, row in enumerate(rows):
        ways = math.factorial(int(row.sum()))
        for count in row:
            ways //= math.factorial(int(count))
        out[r] = math.log(ways)
    return out


def refuse_gate_with_prior(gate: float | str, w_out: float) -> None:
    """Refuse a gate below 1 combined with a prior below 1.

    The floor `(1 - pi) * u(c)` limits how strongly a capture can argue against `c*`, while
    the foreign-part penalty is unbounded, so the fitted thresholds collapse to 1. `"entropy"`
    counts as a gate below 1.
    """
    damped = gate == "entropy" or float(gate) < 1.0
    if damped and w_out < 1.0:
        raise ValueError(
            f"gate={gate!r} together with w_out={w_out}: the thresholds collapse to 1 and "
            "every bag is rejected (see refuse_gate_with_prior). Use either gate=1.0 with "
            "a prior or w_out=1.0 with a gate"
        )


def _gated(raw: np.ndarray, gate: float | str) -> np.ndarray:
    uniform = 1.0 / len(raw)
    total = raw.sum()
    share = raw / total if total > 0 else np.full(len(raw), uniform)

    if gate == "entropy":
        max_entropy = float(np.log(len(raw))) if len(raw) > 1 else 0.0
        entropy = float(-(share * np.log(np.maximum(share, LOG_FLOOR))).sum())
        pi = 1.0 - entropy / max_entropy if max_entropy > 0 else 1.0
        pi = min(max(pi, 0.0), 1.0)
    else:
        pi = float(gate)
    return np.log(np.maximum((1.0 - pi) * uniform + pi * share, LOG_FLOOR))


def _foreign_probs(
    observation: BagObservation, prepared: Any, bom_class_ids: Sequence[int]
) -> np.ndarray:
    """`p_i(X)` per crop and foreign class, scaled so each row sums to the foreign column."""
    matrix = prepared.probabilities
    instances = observation.instances
    known = instances[0].class_ids
    bom = set(int(c) for c in bom_class_ids)
    foreign_ids = [c for c in known if c not in bom]
    full = np.zeros((len(instances), len(foreign_ids)), dtype=np.float64)
    for r, inst in enumerate(instances):
        if inst.class_ids == known:
            probs = np.asarray(inst.probs, dtype=np.float64)
            full[r] = probs[[known.index(c) for c in foreign_ids]]
        else:
            lookup = dict(zip(inst.class_ids, inst.probs, strict=True))
            full[r] = [lookup.get(c, 0.0) for c in foreign_ids]
    mass = full.sum(axis=1, keepdims=True)
    scale = np.divide(matrix[:, -1:], mass, out=np.zeros_like(mass), where=mass > 0)
    full *= scale
    return full


def _leave_one_out(prepared: Any, counts: tuple[int, ...]) -> np.ndarray:
    """`DP(all crops except i, BOM columns)(counts)` per crop i (the expensive part)."""
    bom_part = prepared.probabilities[:, :-1]
    return np.array(
        [
            poisson.prob_exact_counts(np.delete(bom_part, i, axis=0), counts)
            for i in range(len(bom_part))
        ],
        dtype=np.float64,
    )


def _foreign_from(
    full: np.ndarray, loo: Sequence[np.ndarray], n_candidates: int, total: float
) -> np.ndarray:
    """The foreign terms from `_foreign_probs` and one `_leave_one_out` per candidate."""
    out = np.empty((len(loo), full.shape[1]), dtype=np.float64)
    for j, leave_one_out in enumerate(loo):
        if total > 0:
            out[j] = np.log(np.maximum(full.T @ leave_one_out, LOG_FLOOR)) - np.log(total)
        else:
            # As in `_gated`: uniform without mass, spread evenly over the X.
            out[j] = -np.log(n_candidates) - np.log(max(1, full.shape[1]))
    return out


def _logsumexp(values: np.ndarray) -> float:
    top = float(values.max())
    if not np.isfinite(top):
        return top
    return top + float(np.log(np.exp(values - top).sum()))


@dataclass(frozen=True)
class Evidence:
    """What the captures say about one unit, without the prior (the expensive part)."""

    candidates: np.ndarray | None
    """`(candidates, classes + 1)`, last column foreign. `None` if no capture counted."""
    index: int
    """Row of the ordered occupancy in `candidates`."""
    contributions: tuple[np.ndarray | None, ...]
    """Log contribution per capture, in capture order; `None` for count-gate failures."""
    failed: tuple[bool, ...]
    """Per capture: did it miss the part count?"""
    gate: float | str = 1.0
    """The gate the contributions were computed with; `trace` needs it for `refuse_gate_with_prior`."""
    foreign: tuple[np.ndarray | None, ...] | None = None
    """Consistent foreign class per capture (cumulative), for candidates with one foreign part.

    NaN for the others; `None` while fewer than two captures have counted or for folded evidence
    without it. Folded evidence only.
    """
    named: tuple[tuple[tuple[int, int], ...], ...] | None = None
    """Foreign parts per candidate as `(class_id, count)`; `None` for folded evidence."""
    masses: np.ndarray | None = None
    """Per crop of the first counted capture: mass on the BOM and foreign mass."""
    layers: tuple[np.ndarray | None, ...] | None = None
    """Complete evidence: per capture the `ln` sum of all hypotheses with `r = 0..n` foreign parts.

    Cumulative and prior-free; an entry is `None` for count-gate failures. With complete
    evidence `candidates` are a few written-out hypotheses (row 0 is `c*`). Calibration cases
    loaded from a file are single captures and carry `masses` instead of `layers`.
    """


def evidence(
    observations: Sequence[BagObservation],
    bom: BOM,
    *,
    generator: np.random.Generator,
    gate: float | str = 1.0,
    floor: float = 1e-6,
    top_k: int | None = None,
    n_samples: int | None = None,
    consistent_foreign: bool = True,
    method: str | None = None,
    shown: bool = True,
) -> Evidence:
    """The evidence over the captures, in capture order (via `EvidenceBuilder`)."""
    builder = EvidenceBuilder(
        bom,
        generator=generator,
        gate=gate,
        floor=floor,
        top_k=top_k,
        n_samples=n_samples,
        consistent_foreign=consistent_foreign,
        method=method,
    )
    for observation in observations:
        builder.add(observation)
    return builder.evidence(shown=shown)


@dataclass
class _Shot:
    """What remains of one capture: depends only on the capture itself, never changed later."""

    observation: BagObservation
    prepared: Any
    failed: bool
    dp: dict[tuple[int, ...], float]
    """`Pr(count = c)` of this capture per candidate."""
    loo: dict[tuple[int, ...], np.ndarray]
    """`_leave_one_out` per candidate with exactly one foreign part."""
    full: np.ndarray | None = None
    """`_foreign_probs`, computed on first use."""


class FoldedEvidenceBuilder:
    """Folded evidence with sampled candidates, one capture after another.

    Everything that depends on the whole candidate set is recomputed in `evidence()` in the
    same order as a batch run, so the result is bit-identical to `evidence(all captures)`.
    After an exception in `add` the builder is `broken` and refuses further calls.
    An order that does not fit `max_box` raises `OrderTooLargeError`.
    """

    def __init__(
        self,
        bom: BOM,
        *,
        generator: np.random.Generator,
        gate: float | str = 1.0,
        floor: float = 1e-6,
        top_k: int = 20,
        n_samples: int = 20_000,
        consistent_foreign: bool = True,
        max_box: int = DEFAULT_MAX_BOX,
    ) -> None:
        refuse_large_order(int(bom.total), len(bom.class_ids), max_box)
        self.bom = bom
        self.generator = generator
        self.gate = gate
        self.floor = floor
        self.top_k = top_k
        self.n_samples = n_samples
        self.consistent_foreign = consistent_foreign
        self.broken = False
        self._shots: list[_Shot] = []
        self._target: tuple[int, ...] | None = None
        self._candidates: set[tuple[int, ...]] = set()

    def __len__(self) -> int:
        return len(self._shots)

    def _usable(self) -> None:
        if self.broken:
            raise RuntimeError("FoldedEvidenceBuilder failed in add: rebuild it")

    def add(self, observation: BagObservation) -> None:
        """Append a capture. Samples candidates but computes no DP yet."""
        self._usable()
        try:
            prepared = build(observation, self.bom, floor=self.floor)
            failed = not (prepared.reachable and prepared.n_instances)
            found: set[tuple[int, ...]] = set()
            target = self._target
            if not failed:
                if target is None:
                    target = prepared.target
                # One generator for all counted captures, in order.
                found.update(
                    counts
                    for counts, _frequency in poisson.sample_top_candidates(
                        prepared.probabilities,
                        generator=self.generator,
                        n_samples=self.n_samples,
                        top_k=self.top_k,
                    )
                )
        except BaseException:
            self.broken = True
            raise
        if not failed:
            assert target is not None
            self._target = target
            self._candidates |= {target, *found}
        self._shots.append(_Shot(observation, prepared, failed, {}, {}))

    def _dp(self, shot: _Shot, candidate: tuple[int, ...]) -> float:
        value = shot.dp.get(candidate)
        if value is None:
            value = shot.dp[candidate] = poisson.prob_exact_counts(
                shot.prepared.probabilities, candidate
            )
        return value

    def _foreign(
        self, shot: _Shot, cands: list[tuple[int, ...]], rows: list[int], total: float
    ) -> np.ndarray:
        if shot.full is None:
            shot.full = _foreign_probs(shot.observation, shot.prepared, self.bom.class_ids)
        loo = []
        for row in rows:
            candidate = cands[row]
            vector = shot.loo.get(candidate)
            if vector is None:
                vector = shot.loo[candidate] = _leave_one_out(shot.prepared, candidate[:-1])
            loo.append(vector)
        return _foreign_from(shot.full, loo, len(cands), total)

    def evidence(self) -> Evidence:
        """The evidence over all captures added so far, as the batch `evidence(...)`."""
        self._usable()
        failed = tuple(s.failed for s in self._shots)
        if self._target is None:
            return Evidence(None, -1, tuple(None for _ in self._shots), failed, self.gate)

        cands = sorted(self._candidates)
        consistent = self.consistent_foreign and self.gate == 1.0
        rows = [r for r, c in enumerate(cands) if c[-1] == 1] if consistent else []
        contributions: list[np.ndarray | None] = []
        foreign: list[np.ndarray | None] = []
        summed: np.ndarray | None = None
        counted = 0
        for shot in self._shots:
            if shot.failed:
                contributions.append(None)
            else:
                raw = np.array([self._dp(shot, c) for c in cands], dtype=np.float64)
                contributions.append(_gated(raw, self.gate))
                counted += 1
                if rows:
                    terms = self._foreign(shot, cands, rows, float(raw.sum()))
                    summed = terms if summed is None else summed + terms
            if summed is None or counted < 2:
                # With one counted capture the consistent form equals the folded
                # contribution; use the contribution itself so results stay
                # bit-identical to single-capture calibration data.
                foreign.append(None)
            else:
                cumulative = np.full(len(cands), np.nan)
                cumulative[rows] = [_logsumexp(v) for v in summed]
                foreign.append(cumulative)
        return Evidence(
            candidates=np.array(cands, dtype=np.int64),
            index=cands.index(self._target),
            contributions=tuple(contributions),
            failed=failed,
            gate=self.gate,
            foreign=tuple(foreign) if consistent else None,
        )


FOLDED_TOP_K = 20
FOLDED_N_SAMPLES = 20_000
"""Candidates and draws of the folded computation."""


class EvidenceBuilder:
    """The evidence of one inspection, one capture after another.

    `method=None` picks `"complete"` when the order fits under `complete.MAX_STATES`, the gate
    is 1 and `consistent_foreign` holds, and `"folded"` otherwise. `generator`, `top_k` and
    `n_samples` only matter for the folded computation. Adding captures one by one gives the
    same result as `evidence()` over all of them. An order too large for the chosen method
    raises `OrderTooLargeError`.
    """

    def __init__(
        self,
        bom: BOM,
        *,
        generator: np.random.Generator,
        gate: float | str = 1.0,
        floor: float = 1e-6,
        top_k: int | None = None,
        n_samples: int | None = None,
        consistent_foreign: bool = True,
        max_box: int = DEFAULT_MAX_BOX,
        method: str | None = None,
        max_states: int = complete.MAX_STATES,
    ) -> None:
        plain = gate == 1.0 and consistent_foreign
        fits = complete.n_states(int(bom.total), len(bom.class_ids)) <= max_states
        if method is None:
            method = "complete" if plain and fits else "folded"
        if method not in ("complete", "folded"):
            raise ValueError(f"method {method!r}: 'complete' or 'folded'")
        if method == "complete" and not plain:
            raise ValueError(
                f"gate={gate!r}, consistent_foreign={consistent_foreign}: only the folded "
                "computation supports a gate below 1 or a folded foreign column"
            )
        self.bom = bom
        self.gate = gate
        self.method = method
        self._impl: Any
        if method == "complete":
            self._impl = complete.CompleteBuilder(bom, floor=floor, max_states=max_states)
        else:
            self._impl = FoldedEvidenceBuilder(
                bom,
                generator=generator,
                gate=gate,
                floor=floor,
                top_k=FOLDED_TOP_K if top_k is None else top_k,
                n_samples=FOLDED_N_SAMPLES if n_samples is None else n_samples,
                consistent_foreign=consistent_foreign,
                max_box=max_box,
            )

    @property
    def broken(self) -> bool:
        return bool(self._impl.broken)

    @broken.setter
    def broken(self, value: bool) -> None:
        self._impl.broken = bool(value)

    def __len__(self) -> int:
        return len(self._impl)

    def add(self, observation: BagObservation) -> None:
        """Append a capture."""
        self._impl.add(observation)

    def evidence(self, *, shown: bool = True) -> Evidence:
        """The evidence over all captures so far.

        `shown=False` skips the written-out hypotheses; `trace` does not need them.
        """
        if self.method == "folded":
            found: Evidence = self._impl.evidence()
            return found
        if self._impl.broken:
            raise RuntimeError("EvidenceBuilder failed in add: rebuild it")
        failed = tuple(self._impl.failed)
        snap = self._impl.snapshot(shown=shown)
        if snap["candidates"] is None:
            return Evidence(None, -1, tuple(None for _ in failed), failed, 1.0)
        return Evidence(
            candidates=snap["candidates"],
            index=0,
            contributions=snap["contributions"],
            failed=failed,
            gate=1.0,
            named=snap["named"],
            masses=snap["masses"],
            layers=snap["layers"],
        )


def _normalised(log_q: np.ndarray) -> np.ndarray:
    posterior: np.ndarray = np.exp(log_q - log_q.max())
    return posterior / float(posterior.sum())


def _single_steps(found: Evidence, w_out: float) -> list[np.ndarray | None]:
    """`Q` after each capture of a stored calibration case: one counted capture, no layers.

    The sum over all hypotheses factorises over the crops, so `masses` is enough.
    """
    assert found.candidates is not None and found.masses is not None
    log_p = found.candidates[:, -1].astype(np.float64) * float(np.log(w_out))
    total = float(np.log(found.masses[:, 0] + w_out * found.masses[:, 1]).sum())
    last: np.ndarray | None = None
    out: list[np.ndarray | None] = []
    for part in found.contributions:
        if part is not None:
            if last is not None:
                raise ValueError("evidence of several captures needs its layers")
            last = np.exp(log_p + part - total)
        out.append(last)
    return out


def _complete_steps(found: Evidence, w_out: float) -> list[np.ndarray | None]:
    """`Q` of the written-out hypotheses after each capture, for complete evidence.

    The denominator is the sum over all hypotheses, `sum_r w_out ** r * exp(layers[k][r])`.
    """
    assert found.candidates is not None and found.layers is not None
    log_w = float(np.log(w_out))
    foreign = found.candidates[:, -1].astype(np.float64)
    log_p = np.where(foreign > 0, foreign * log_w, 0.0)
    last: np.ndarray | None = None
    out: list[np.ndarray | None] = []
    for part, layer in zip(found.contributions, found.layers, strict=True):
        if part is not None:
            assert layer is not None
            ranks = np.arange(len(layer), dtype=np.float64)
            total = _logsumexp(layer + np.where(ranks > 0, ranks * log_w, 0.0))
            known = ~np.isnan(part)
            log_q = np.where(known, log_p + np.where(known, part, 0.0), -np.inf)
            last = np.exp(log_q - total) if np.isfinite(total) else np.zeros(len(part))
        out.append(last)
    return out


def _q_steps(
    found: Evidence, w_out: float, *, repeat_prior: bool = False
) -> list[np.ndarray | None]:
    """`Q` over the candidates after each capture: complete or folded, as the evidence says."""
    if found.named is not None:
        if repeat_prior:
            raise ValueError(
                "repeat_prior applies to folded evidence only; complete evidence always "
                "counts the multiplicity once"
            )
        if found.layers is not None:
            return _complete_steps(found, w_out)
        return _single_steps(found, w_out)
    return [
        None if step is None else _normalised(step)
        for step in _log_q_steps(found, w_out, repeat_prior=repeat_prior)
    ]


def _log_q_steps(
    found: Evidence, w_out: float, *, repeat_prior: bool = False
) -> list[np.ndarray | None]:
    """Unnormalised `ln Q` after each capture, for folded evidence.

    Prior, contributions, the consistent foreign class and the divisor `M(c) ** (K - 1)` all
    meet here. With one counted capture nothing is subtracted, so the value stays
    bit-identical to the one the thresholds were fitted on.
    """
    assert found.candidates is not None
    log_p = log_prior(found.candidates, w_out=w_out)
    # A gate below 1 mixes a uniform floor into every contribution; the derivation does not
    # hold there, so it stays the plain product (as for the consistent foreign class).
    once = not repeat_prior and found.gate == 1.0
    log_m = log_multiplicity(found.candidates) if once else None
    log_q = log_p
    out: list[np.ndarray | None] = []
    counted = 0
    for k, part in enumerate(found.contributions):
        if part is not None:
            log_q = log_q + part
            counted += 1
        if not counted:
            out.append(None)
            continue
        step = log_q
        cumulative = found.foreign[k] if found.foreign is not None else None
        if cumulative is not None:
            rows = ~np.isnan(cumulative)
            step = log_q.copy()
            step[rows] = log_p[rows] + cumulative[rows]
        if log_m is not None and counted > 1:
            step = step - (counted - 1) * log_m
        out.append(step)
    return out


def trace(
    found: Evidence, *, w_out: float = DEFAULT_W_OUT, repeat_prior: bool = False
) -> list[float | None]:
    """`Q(c*)` after each capture; `None` while no capture has counted."""
    refuse_gate_with_prior(found.gate, w_out)
    if found.candidates is None:
        return [None] * len(found.failed)
    return [
        None if step is None else float(step[found.index])
        for step in _q_steps(found, w_out, repeat_prior=repeat_prior)
    ]


DEFAULT_ACCEPT_TARGET = 0.00025
"""Target false-accept rate for `accept_at`. Tuned for our setup; re-tune on your data."""

DEFAULT_FINAL_TARGET = 0.0004
"""Target false-accept rate for `final_at`. Tuned for our setup; re-tune on your data."""

DEFAULT_ACCEPT_AT = 0.9
"""Fixed early-accept threshold on `Q(c*)` after a counted capture.

`Q` is nearly bimodal on calibration data, so a fixed value carries across models better
than a fit. Tuned for our setup; re-tune on your data.
"""

DEFAULT_FINAL_AT = 0.55
"""Fixed threshold after the last counted capture.

Above 0.5, so an accepted bag always has `c*` as its most probable occupancy.
"""

COLLAPSE_FRR = 0.9
"""False-reject rate of the calibration cases at `final_at` above which a fit counts
as collapsed. A healthy fit lies far below, a collapsed one near 100 %."""


@dataclass(frozen=True)
class Policy:
    """The decision rule over a sequence of captures. Thresholds come from the model's `PoolPolicy`."""

    accept_at: float
    final_at: float
    max_shots: int = 3

    def __post_init__(self) -> None:
        if not 0.0 <= self.final_at <= self.accept_at <= 1.0:
            raise ValueError(
                f"final_at {self.final_at} must not exceed accept_at {self.accept_at}; "
                "otherwise the late decision would be stricter than the early one and a "
                "second capture would never pay off"
            )
        if self.max_shots < 1:
            raise ValueError(f"{self.max_shots} captures decide nothing")


@dataclass(frozen=True)
class Decision:
    """What the rule decided, and on what."""

    accepted: bool
    shots_used: int
    reason: str
    """`early-accept`, `final-accept`, `final-reject` or `count-failures`, the last only
    when no capture showed the part count of the bill of materials."""
    confidence: float
    """The confidence the decision was made on; 0.0 if no capture counted."""


def threshold_for_far(
    scores: np.ndarray, labels: np.ndarray, target_far: float
) -> dict[str, float | int]:
    """The smallest threshold whose false-accept rate meets the target.

    If the target is unreachable the threshold rejects everything.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if scores.shape != labels.shape or scores.ndim != 1 or scores.size == 0:
        raise ValueError(f"{scores.shape} scores against {labels.shape} labels")
    negative = np.sort(scores[labels == 0])
    positive = np.sort(scores[labels == 1])
    n_neg, n_pos = len(negative), len(positive)

    candidates = np.unique(scores)
    far = (n_neg - np.searchsorted(negative, candidates, side="left")) / max(1, n_neg)
    feasible = np.where(far <= target_far)[0]
    if len(feasible) == 0:
        threshold = float(np.nextafter(candidates[-1], np.inf))
        accepted = 0
    else:
        threshold = float(candidates[feasible[0]])
        accepted = int(n_neg - np.searchsorted(negative, threshold, side="left"))
    return {
        "target_far": target_far,
        "threshold": threshold,
        "far": accepted / max(1, n_neg),
        "frr": float(np.searchsorted(positive, threshold, side="left") / max(1, n_pos)),
        "n_neg": n_neg,
        "n_pos": n_pos,
        "accepted_negatives": accepted,
    }


def fit_policy(
    confidences_of_cases: np.ndarray,
    labels: np.ndarray,
    *,
    accept_target: float = DEFAULT_ACCEPT_TARGET,
    final_target: float = DEFAULT_FINAL_TARGET,
    max_shots: int = 3,
    allow_collapse: bool = False,
) -> Policy:
    """Fit both thresholds by Neyman-Pearson on a calibration set.

    `labels` are 1 for correct and 0 for defective cases. Raises `ValueError` if even
    `final_at` rejects more than `COLLAPSE_FRR` of the correct cases, unless
    `allow_collapse` is set.
    """
    accept = threshold_for_far(confidences_of_cases, labels, accept_target)
    final = threshold_for_far(confidences_of_cases, labels, final_target)
    if final["frr"] > COLLAPSE_FRR and not allow_collapse:
        raise ValueError(
            f"thresholds collapsed: final_at {final['threshold']:.12f} rejects "
            f"{final['frr']:.1%} of the correct calibration cases (limit "
            f"{COLLAPSE_FRR:.0%}). The target {final_target} can only be met by rejecting "
            "almost everything on these confidences; check prior, gate and calibration"
        )
    return Policy(
        accept_at=float(accept["threshold"]),
        final_at=float(final["threshold"]),
        max_shots=max_shots,
    )


def rule_over(values: Sequence[float | None], failed: Sequence[bool], policy: Policy) -> Decision:
    """The decision rule on a complete confidence sequence.

    Only counted captures can accept early; rejection happens after the last capture.
    """
    last = min(policy.max_shots, len(values))
    for k in range(1, last + 1):
        value = values[k - 1]
        if not failed[k - 1] and value is not None and value >= policy.accept_at:
            return Decision(True, k, "early-accept", value)
    return _final(values, last, policy)


def _final(values: Sequence[float | None], last: int, policy: Policy) -> Decision:
    """The verdict after the last capture when nothing was accepted early."""
    if last == 0:
        return Decision(False, 0, "count-failures", 0.0)
    value = values[last - 1]
    if value is None:
        # No capture was countable. `final-reject` would be the right verdict but the
        # wrong reason: the part count never matched, which points at detection.
        return Decision(False, last, "count-failures", 0.0)
    if value >= policy.final_at:
        return Decision(True, last, "final-accept", value)
    return Decision(False, last, "final-reject", value)


def rule_step(
    values: Sequence[float | None],
    failed: Sequence[bool],
    policy: Policy,
    *,
    eligible: Sequence[bool] | None = None,
) -> Decision | None:
    """`rule_over` applied after each image; `None` means take another.

    `eligible[k]` says whether image k may accept early (only still images do); `None`
    allows every image.
    """
    k = len(values)
    if k == 0 or len(failed) != k:
        raise ValueError(f"{k} confidences for {len(failed)} count results")
    if eligible is not None and len(eligible) != k:
        raise ValueError(f"{len(eligible)} eligibility flags for {k} images")
    last = min(policy.max_shots, k)
    for i in range(1, last + 1):
        value = values[i - 1]
        may_accept = eligible is None or eligible[i - 1]
        if may_accept and not failed[i - 1] and value is not None and value >= policy.accept_at:
            return Decision(True, i, "early-accept", value)
    if k < policy.max_shots:
        return None
    return _final(values, last, policy)


def posterior(
    found: Evidence, *, w_out: float = DEFAULT_W_OUT, repeat_prior: bool = False
) -> np.ndarray | None:
    """`Q` over all candidates after all captures of the evidence; `None` without a count."""
    refuse_gate_with_prior(found.gate, w_out)
    if found.candidates is None:
        return None
    # Count-gate failures after the last counted capture change nothing.
    steps = [s for s in _q_steps(found, w_out, repeat_prior=repeat_prior) if s is not None]
    return steps[-1]


@dataclass(frozen=True)
class Explanation:
    """The most probable occupancy against the order, to show missing and extra parts."""

    class_ids: tuple[int, ...]
    target: tuple[int, ...]
    best: tuple[int, ...]
    best_confidence: float
    missing: dict[int, int]
    extra: dict[int, int]
    foreign: int
    foreign_classes: tuple[tuple[int, int], ...] = ()
    """Which foreign classes `ĉ` contains, as `(class_id, count)`. With complete evidence
    named when `ĉ` has exactly one foreign part; empty for two or more and for folded
    evidence, where only the number is known (`foreign`)."""


def explain(
    found: Evidence,
    class_ids: Sequence[int],
    *,
    w_out: float = DEFAULT_W_OUT,
    repeat_prior: bool = False,
) -> Explanation | None:
    """`ĉ` against `c*`, per BOM class. `None` if no capture was countable."""
    q = posterior(found, w_out=w_out, repeat_prior=repeat_prior)
    if q is None or found.candidates is None:
        return None
    ids = tuple(int(c) for c in class_ids)
    if found.candidates.shape[1] != len(ids) + 1:
        raise ValueError(f"{found.candidates.shape[1] - 1} columns for {len(ids)} classes")
    best_row = int(np.argmax(q))
    best = tuple(int(v) for v in found.candidates[best_row])
    target = tuple(int(v) for v in found.candidates[found.index])
    missing = {c: target[j] - best[j] for j, c in enumerate(ids) if target[j] > best[j]}
    extra = {c: best[j] - target[j] for j, c in enumerate(ids) if best[j] > target[j]}
    return Explanation(
        class_ids=ids,
        target=target,
        best=best,
        best_confidence=float(q[best_row]),
        missing=missing,
        extra=extra,
        foreign=best[-1],
        foreign_classes=() if found.named is None else tuple(found.named[best_row]),
    )
