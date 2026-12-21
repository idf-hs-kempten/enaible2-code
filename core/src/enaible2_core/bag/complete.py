"""Complete pool evidence: every hypothesis is weighed, nothing is sampled.

Hypotheses are layered by the number of foreign parts; one DP pass per shot over the count
levels gives `ln PB` for all of them. See docs/ARCHITECTURE.md for the formulas and cost.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from enaible2_core.bag import poisson
from enaible2_core.bag.build import build
from enaible2_core.contracts.bag import BOM, BagObservation

MAX_STATES = 250_000
"""Above this many states `C(n + m, m)` the complete computation is not used. Covers 18
parts in 6 classes (134,596 states) at about 0.2 s per shot."""

SHOWN_PER_LAYER = 3
"""Written-out hypotheses of the layers `r = 0` and `r = 1`; of each layer `r >= 2` the
best one. The Q-maximal hypothesis is among them for any prior."""


def n_states(n: int, m: int) -> int:
    """Number of DP states: counts of at most `n` parts over `m` classes."""
    return math.comb(n + m, m)


@functools.lru_cache(maxsize=16)
def levels(n: int, m: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Per level `L = 0..n`: the counts with `L` parts, the step to the next level and `ln M`.

    `step[L][i, a]` is the row in `states[L + 1]` that state `i` becomes when one crop goes to
    class `a`. Counts are encoded as base-`n + 1` numbers and kept sorted.
    """
    base = n + 1
    weights = base ** np.arange(m, dtype=np.int64)
    keys = [np.zeros(1, dtype=np.int64)]
    step = []
    for _ in range(n):
        moved = keys[-1][:, None] + weights[None, :]
        following = np.unique(moved)
        step.append(np.searchsorted(following, moved))
        keys.append(following)
    states = [(key[:, None] // weights[None, :]) % base for key in keys]
    lgamma = np.array([math.lgamma(v + 1) for v in range(n + 1)])
    log_m = [
        lgamma[n] - lgamma[n - level] - lgamma[state].sum(axis=1)
        for level, state in enumerate(states)
    ]
    return states, step, log_m


def tables(
    listed: np.ndarray, foreign: np.ndarray, n: int, m: int
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """`ln PB` of one shot for all hypotheses.

    Returns layer 0 on level `n`, layer 1 on level `n - 1` as `(states, F)`, and the folded
    layer per level `0..n - 2`.
    """
    states, step, _ = levels(n, m)
    folded_column = foreign.sum(axis=1)
    top = n - 2
    fold = [np.zeros(len(states[level])) for level in range(top + 1)]
    if fold:
        fold[0][0] = 1.0
    plain = np.ones(1)  # r = 0: on level i after i crops
    single: np.ndarray | None = None  # r = 1: on level i - 1 after i crops
    for i in range(n):
        for level in range(min(i + 1, top), -1, -1):
            grown = fold[level] * folded_column[i]
            if level > 0:
                for a in range(m):
                    grown[step[level - 1][:, a]] += fold[level - 1] * listed[i, a]
            fold[level] = grown
        # The crop is the foreign part (from r = 0 on the same level) or a BOM part.
        moved = plain[:, None] * foreign[i][None, :]
        if single is not None:
            for a in range(m):
                moved[step[i - 1][:, a]] += single * listed[i, a]
        ahead = np.zeros(len(states[i + 1]))
        for a in range(m):
            ahead[step[i][:, a]] += plain * listed[i, a]
        plain, single = ahead, moved
    assert single is not None
    with np.errstate(divide="ignore"):
        return np.log(plain), np.log(single), [np.log(layer) for layer in fold]


def layers_single(masses: np.ndarray) -> np.ndarray:
    """The layer sums after one shot in closed form (Poisson-binomial in the foreign masses)."""
    poly = np.ones(1)
    for inside, outside in masses:
        poly = np.convolve(poly, np.array([inside, outside]))
    with np.errstate(divide="ignore"):
        result: np.ndarray = np.log(poly)
    return result


def _logsumexp(values: np.ndarray) -> float:
    if values.size == 0:
        return -math.inf
    top = float(values.max())
    if not math.isfinite(top):
        return top
    return top + float(np.log(np.exp(values - top).sum()))


class CompleteBuilder:
    """The complete evidence of one inspection, one shot after another.

    The state is the cumulative `ln PB` table of all hypotheses (about 15 MB for 18 parts in
    6 classes, independent of the number of shots). After an exception in `add` the builder
    is `broken`.
    """

    def __init__(self, bom: BOM, *, floor: float = 1e-6, max_states: int = MAX_STATES) -> None:
        from enaible2_core.bag import pool

        self.bom = bom
        self.floor = floor
        self.n = int(bom.total)
        self.m = len(bom.class_ids)
        size = n_states(self.n, self.m)
        if size > max_states:
            raise pool.OrderTooLargeError(
                f"{self.n} parts in {self.m} classes: {size} states, more than {max_states}"
            )
        self.failed: list[bool] = []
        self.broken = False
        self._target: tuple[int, ...] | None = None
        self._foreign_ids: tuple[int, ...] = ()
        self._masses: np.ndarray | None = None
        self._first: tuple[np.ndarray, np.ndarray] | None = None
        """The first counted shot, while its tables have not been computed yet."""
        self._plain: np.ndarray | None = None
        self._single: np.ndarray | None = None
        self._fold: np.ndarray | None = None
        self._counted = 0
        self._layers: list[np.ndarray | None] = []
        self._weights: list[float | None] = []
        self._now: tuple[int, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None
        """The weights of all hypotheses at `counted`, shared by `_sums` and `_best`."""

    def __len__(self) -> int:
        return len(self.failed)

    def add(self, observation: BagObservation) -> None:
        if self.broken:
            raise RuntimeError("CompleteBuilder failed in add: rebuild it")
        try:
            self._add(observation)
        except BaseException:
            self.broken = True
            raise

    def _add(self, observation: BagObservation) -> None:
        from enaible2_core.bag import pool

        prepared = build(observation, self.bom, floor=self.floor)
        if not (prepared.reachable and prepared.n_instances):
            self.failed.append(True)
            self._layers.append(None)
            self._weights.append(None)
            return
        matrix = prepared.probabilities
        listed = np.ascontiguousarray(matrix[:, :-1])
        foreign = pool._foreign_probs(observation, prepared, self.bom.class_ids)
        if self._counted == 0:
            inside = set(int(c) for c in self.bom.class_ids)
            self._foreign_ids = tuple(
                int(c) for c in observation.instances[0].class_ids if int(c) not in inside
            )
            self._target = tuple(int(v) for v in prepared.target[:-1])
            self._masses = np.column_stack([listed.sum(axis=1), matrix[:, -1]])
            self._first = (listed, foreign)
            hit = poisson.prob_exact_counts(matrix, prepared.target)
            weight = math.log(hit) if hit > 0.0 else -math.inf
            layers = layers_single(self._masses)
        else:
            self._materialise()
            self._accumulate(listed, foreign)
            layers, weight = self._sums(self._counted + 1)
        self._counted += 1
        self.failed.append(False)
        self._layers.append(layers)
        self._weights.append(float(weight))

    def _materialise(self) -> None:
        """Compute the tables of the first counted shot if that has not happened yet."""
        if self._first is None:
            return
        listed, foreign = self._first
        self._first = None
        self._accumulate(listed, foreign)

    def _accumulate(self, listed: np.ndarray, foreign: np.ndarray) -> None:
        plain, single, fold = tables(listed, foreign, self.n, self.m)
        folded = np.concatenate(fold) if fold else np.zeros(0)
        if self._plain is None:
            self._plain, self._single, self._fold = plain, single, folded
        else:
            assert self._single is not None and self._fold is not None
            self._plain = self._plain + plain
            self._single = self._single + single
            self._fold = self._fold + folded

    def _weights_now(self, counted: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Prior-free `ln` weights of all hypotheses: `sum_k ln PB_k - (K - 1) * ln M`."""
        if self._now is not None and self._now[0] == counted:
            return self._now[1]
        assert self._plain is not None and self._single is not None and self._fold is not None
        _, _, log_m = levels(self.n, self.m)
        k = counted - 1
        if k == 0:
            now = (self._plain, self._single, self._fold)
        else:
            tail = np.concatenate(log_m[: self.n - 1]) if self.n >= 2 else np.zeros(0)
            now = (
                self._plain - k * log_m[self.n],
                self._single - k * log_m[self.n - 1][:, None],
                self._fold - k * tail,
            )
        self._now = (counted, now)
        return now

    def _target_row(self) -> int:
        states, _, _ = levels(self.n, self.m)
        assert self._target is not None
        hit = np.flatnonzero((states[self.n] == np.array(self._target)).all(axis=1))
        return int(hit[0])

    def _sums(self, counted: int) -> tuple[np.ndarray, float]:
        states, _, _ = levels(self.n, self.m)
        plain, single, fold = self._weights_now(counted)
        layers = np.full(self.n + 1, -np.inf)
        layers[0] = _logsumexp(plain)
        layers[1] = _logsumexp(single.ravel())
        at = 0
        for level in range(self.n - 1):
            size = len(states[level])
            layers[self.n - level] = _logsumexp(fold[at : at + size])
            at += size
        return layers, float(plain[self._target_row()])

    def snapshot(self, *, shown: bool = True) -> dict[str, Any]:
        """What `pool.Evidence` carries; `shown=False` leaves out all hypotheses except `c*`."""
        if self._counted == 0:
            return {"candidates": None}
        assert self._target is not None
        rows: list[tuple[int, ...]] = [(*self._target, 0)]
        names: list[tuple[tuple[int, int], ...]] = [()]
        final: list[float] = [float(next(w for w in reversed(self._weights) if w is not None))]
        if shown:
            self._materialise()
            for row, name, value in self._best():
                if row == rows[0] and not name:
                    continue
                rows.append(row)
                names.append(name)
                final.append(value)
        last = max(k for k, failed in enumerate(self.failed) if not failed)
        contributions: list[np.ndarray | None] = []
        for k, logged in enumerate(self._weights):
            if logged is None:
                contributions.append(None)
            elif k == last:
                contributions.append(np.array(final, dtype=np.float64))
            else:
                column = np.full(len(rows), np.nan)
                column[0] = logged
                contributions.append(column)
        return {
            "candidates": np.array(rows, dtype=np.int64).reshape(len(rows), self.m + 1),
            "named": tuple(names),
            "contributions": tuple(contributions),
            "layers": tuple(None if layer is None else layer.copy() for layer in self._layers),
            "masses": self._masses,
        }

    def _best(self) -> list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], float]]:
        """The best hypotheses per layer, with their prior-free `ln` weight."""
        states, _, _ = levels(self.n, self.m)
        plain, single, fold = self._weights_now(self._counted)
        out: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], float]] = []
        for i in _top(plain, SHOWN_PER_LAYER):
            out.append(((*(int(v) for v in states[self.n][i]), 0), (), float(plain[i])))
        if single.size:
            flat = single.ravel()
            for j in _top(flat, SHOWN_PER_LAYER):
                i, x = divmod(int(j), single.shape[1])
                out.append(
                    (
                        (*(int(v) for v in states[self.n - 1][i]), 1),
                        ((self._foreign_ids[x], 1),),
                        float(flat[j]),
                    )
                )
        at = 0
        for level in range(self.n - 1):
            size = len(states[level])
            part = fold[at : at + size]
            at += size
            for i in _top(part, 1):
                row = (*(int(v) for v in states[level][i]), self.n - level)
                out.append((row, (), float(part[i])))
        return out


def _top(values: np.ndarray, count: int) -> list[int]:
    """Indices of the `count` largest finite values, descending."""
    finite = np.flatnonzero(np.isfinite(values))
    if finite.size == 0:
        return []
    count = min(count, finite.size)
    picked = finite[np.argpartition(values[finite], -count)[-count:]]
    return [int(i) for i in picked[np.argsort(-values[picked])]]
