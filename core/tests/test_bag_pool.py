from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enaible2_core.bag import complete, poisson, pool
from enaible2_core.contracts.bag import BOM, BagObservation, BOMEntry
from enaible2_core.contracts.instances import ClassifiedInstance
from enaible2_core.contracts.shapes import BBox

CLASSES = (1, 2, 3)


def _obs(*rows: tuple[float, ...]) -> BagObservation:
    return BagObservation(
        capture_id="b",
        shot_index=0,
        image_id="i",
        instances=tuple(
            ClassifiedInstance(
                bbox=BBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0),
                source="test",
                probs=r,
                class_ids=CLASSES,
            )
            for r in rows
        ),
    )


def _bom(**counts: int) -> BOM:
    return BOM(entries=tuple(BOMEntry(class_id=int(k[1:]), quantity=v) for k, v in counts.items()))


def _order(quantities: Sequence[int]) -> BOM:
    return BOM(entries=tuple(BOMEntry(class_id=i, quantity=q) for i, q in enumerate(quantities)))


def _rng() -> np.random.Generator:
    return np.random.default_rng(0)


GOOD = (0.98, 0.01, 0.01)
TWO = (0.01, 0.98, 0.01)


class TestPool:
    def test_a_matching_bag_puts_the_order_on_top(self) -> None:
        q = pool.trace(pool.evidence([_obs(GOOD, TWO)], _bom(c1=1, c2=1), generator=_rng()))
        assert q[-1] is not None and q[-1] > 0.9

    def test_a_swapped_part_loses_the_rank(self) -> None:
        found = pool.evidence([_obs(GOOD, GOOD)], _bom(c1=1, c2=1), generator=_rng())
        explained = pool.explain(found, (1, 2))
        assert explained is not None and explained.best != explained.target

    def test_gate_and_prior_are_refused_together(self) -> None:
        with pytest.raises(ValueError, match="gate"):
            pool.refuse_gate_with_prior(0.5, 0.05)
        pool.refuse_gate_with_prior(1.0, 0.05)
        pool.refuse_gate_with_prior(0.5, 1.0)


class TestThresholdForFar:
    def test_smallest_threshold_meeting_the_target(self) -> None:
        scores = np.array([0.1, 0.2, 0.3, 0.9, 0.95, 0.99])
        labels = np.array([0, 0, 0, 1, 1, 1])
        found = pool.threshold_for_far(scores, labels, 0.0)
        assert found["threshold"] == pytest.approx(0.9)
        assert found["frr"] == 0.0

    def test_unreachable_target_rejects_everything(self) -> None:
        scores = np.array([0.5, 0.5])
        labels = np.array([0, 1])
        found = pool.threshold_for_far(scores, labels, 0.0)
        assert found["threshold"] > 0.5
        assert found["frr"] == 1.0


POLICY = pool.Policy(accept_at=0.9, final_at=0.5, max_shots=4)

values = st.lists(
    st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)), min_size=1, max_size=6
)


class TestRuleStep:
    @settings(max_examples=300, deadline=None)
    @given(values=values, data=st.data())
    def test_agrees_with_rule_over_on_a_complete_sequence(
        self, values: list[float | None], data: st.DataObject
    ) -> None:
        failed = data.draw(st.lists(st.booleans(), min_size=len(values), max_size=len(values)))
        offline = pool.rule_over(values, failed, POLICY)
        # Feed the shots one by one; the first non-None decision is the online verdict.
        online = None
        for k in range(1, len(values) + 1):
            online = pool.rule_step(values[:k], failed[:k], POLICY)
            if online is not None:
                break
        if online is None:
            # Fewer shots than max_shots and nothing decisive: rule_over decides at the end,
            # the station would take another picture.
            assert len(values) < POLICY.max_shots
            return
        assert online == offline

    def test_waits_before_the_last_shot(self) -> None:
        assert pool.rule_step([0.6], [False], POLICY) is None

    def test_shake_frames_may_not_accept_early_when_restricted(self) -> None:
        decided = pool.rule_step([0.95], [False], POLICY, eligible=[False])
        assert decided is None
        decided = pool.rule_step([0.95, 0.95], [False, False], POLICY, eligible=[False, True])
        assert decided is not None and decided.reason == "early-accept" and decided.shots_used == 2

    def test_rejects_only_after_the_last_shot(self) -> None:
        # Count failures are counted at once, the reject waits until max_shots.
        for k in range(2, POLICY.max_shots):
            assert pool.rule_step([None] * k, [True] * k, POLICY) is None
        decided = pool.rule_step([None] * 4, [True] * 4, POLICY)
        assert (
            decided is not None and decided.reason == "count-failures" and decided.shots_used == 4
        )

    def test_count_failures_do_not_reject(self) -> None:
        # Two occluded shake frames before a counted shot: the counted shot decides.
        decided = pool.rule_step([None, None, 0.95], [True, True, False], POLICY)
        assert decided is not None and decided.reason == "early-accept" and decided.shots_used == 3
        decided = pool.rule_step([None, None, 0.6, 0.6], [True, True, False, False], POLICY)
        assert decided is not None and decided.reason == "final-accept"

    def test_a_shot_with_the_wrong_count_does_not_accept(self) -> None:
        # Its value is the one of the last counted shot; the shot itself showed otherwise.
        assert pool.rule_step([0.8, 0.95], [False, True], POLICY) is None
        decided = pool.rule_step([0.8, 0.95, 0.95], [False, True, False], POLICY)
        assert decided is not None and decided.reason == "early-accept" and decided.shots_used == 3

    def test_no_counted_shot_rejects_after_the_last(self) -> None:
        decided = pool.rule_step([None] * 4, [True] * 4, POLICY)
        assert decided is not None and decided.reason == "count-failures"
        # A late counted shot is enough to be judged against final_at.
        decided = pool.rule_step([None, None, None, 0.6], [True, True, True, False], POLICY)
        assert decided is not None and decided.reason == "final-accept"


class TestExplain:
    def test_names_the_missing_and_the_extra_part(self) -> None:
        bom = _bom(c1=1, c2=1)
        found = pool.evidence([_obs(GOOD, GOOD)], bom, generator=_rng())
        explained = pool.explain(found, bom.class_ids, w_out=1.0)
        assert explained is not None
        assert explained.best[:2] == (2, 0)
        assert explained.missing == {2: 1}
        assert explained.extra == {1: 1}

    def test_nothing_countable_explains_nothing(self) -> None:
        bom = _bom(c1=1, c2=1, c3=1)
        found = pool.evidence([_obs(GOOD)], bom, generator=_rng())
        assert pool.explain(found, bom.class_ids) is None


WIDE = (1, 2, 3, 4)
"""With the BOM {1, 2} two foreign classes remain, so folded and consistent differ."""


def _wide(*rows: tuple[float, ...]) -> BagObservation:
    return BagObservation(
        capture_id="b",
        shot_index=0,
        image_id="i",
        instances=tuple(
            ClassifiedInstance(
                bbox=BBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0), source="test", probs=r, class_ids=WIDE
            )
            for r in rows
        ),
    )


def _full_matrix(observation: BagObservation) -> np.ndarray:
    return np.array([i.probs for i in observation.instances], dtype=np.float64)


def _brute_force(found: pool.Evidence, shots: list[BagObservation], w_out: float) -> float:
    assert found.candidates is not None
    log_q = []
    for c in found.candidates:
        b, n_out = tuple(int(v) for v in c[:-1]), int(c[-1])
        if n_out == 1:
            per_x = [
                np.prod([poisson.prob_exact_counts(_full_matrix(o), (*b, *e)) for o in shots])
                for e in ((1, 0), (0, 1))
            ]
            log_q.append(np.log(w_out) + np.log(sum(per_x)))
        else:
            folded = [
                poisson.prob_exact_counts(
                    np.column_stack([_full_matrix(o)[:, :2], _full_matrix(o)[:, 2:].sum(1)]),
                    tuple(int(v) for v in c),
                )
                for o in shots
            ]
            log_q.append(n_out * np.log(w_out) + np.log(np.prod(folded)))
    q = np.exp(np.array(log_q) - max(log_q))
    return float(q[found.index] / q.sum())


# Ordered: 1x class 1, 1x class 2. The second part reads as 3 on image 1 and as 4 on
# image 2.
ONE = (0.94, 0.02, 0.02, 0.02)
AS_3 = (0.02, 0.10, 0.86, 0.02)
AS_4 = (0.02, 0.10, 0.02, 0.86)


def _folded(*args: Any, **kwargs: Any) -> pool.Evidence:
    return pool.evidence(*args, method="folded", **kwargs)


class TestConsistentForeign:
    bom = _bom(c1=1, c2=1)

    def test_one_shot_is_unchanged(self) -> None:
        shots = [_wide(ONE, AS_3)]
        a = _folded(shots, self.bom, generator=_rng())
        b = _folded(shots, self.bom, generator=_rng(), consistent_foreign=False)
        assert a.foreign is not None and b.foreign is None
        # Bit-identical, not merely close: thresholds sit on exact score values.
        assert pool.trace(a, w_out=1 / 20) == pool.trace(b, w_out=1 / 20)

    @pytest.mark.parametrize("w_out", [1.0, 1 / 20])
    def test_matches_the_unfolded_computation(self, w_out: float) -> None:
        shots = [_wide(ONE, AS_3), _wide(AS_4, ONE), _wide(ONE, (0.02, 0.9, 0.04, 0.04))]
        found = _folded(shots, self.bom, generator=_rng())
        # `repeat_prior`: this checks the foreign term, and `_brute_force` is the plain
        # product. The divisor `M(c) ** (K - 1)` is checked by `TestPriorOnce`.
        assert pool.trace(found, w_out=w_out, repeat_prior=True)[-1] == pytest.approx(
            _brute_force(found, shots, w_out), rel=1e-9
        )

    def test_changing_foreign_classes_no_longer_add_up(self) -> None:
        shots = [_wide(ONE, AS_3), _wide(ONE, AS_4)]
        # The effect holds for any prior; the factor-3 bound is chosen for w_out = 1/20.
        consistent = pool.trace(_folded(shots, self.bom, generator=_rng()), w_out=1 / 20)[-1]
        folded = pool.trace(
            _folded(shots, self.bom, generator=_rng(), consistent_foreign=False), w_out=1 / 20
        )[-1]
        assert consistent is not None and folded is not None
        assert consistent > 3 * folded

    def test_never_below_the_folded_value(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(20):
            rows = rng.dirichlet(np.full(4, 0.4), size=(3, 2))
            shots = [_wide(*(tuple(r / r.sum()) for r in shot)) for shot in rows]
            a = pool.trace(_folded(shots, self.bom, generator=_rng()))
            b = pool.trace(_folded(shots, self.bom, generator=_rng(), consistent_foreign=False))
            for x, y in zip(a, b, strict=True):
                assert x is not None and y is not None and x >= y * (1 - 1e-12)

    def test_count_failures_carry_the_previous_value(self) -> None:
        shots = [_wide(ONE, AS_3), _wide(ONE), _wide(ONE, AS_4)]
        found = _folded(shots, self.bom, generator=_rng())
        assert found.foreign is not None and found.failed == (False, True, False)
        q = pool.trace(found)
        assert q[0] == q[1]
        assert pool.posterior(found) is not None

    @pytest.mark.parametrize("gate", [0.5, "entropy"])
    def test_a_gate_below_one_stays_folded(self, gate: float | str) -> None:
        shots = [_wide(ONE, AS_3), _wide(ONE, AS_4)]
        found = _folded(shots, self.bom, generator=_rng(), gate=gate)
        assert found.foreign is None
        assert pool.trace(found, w_out=1.0)[-1] is not None

    def test_the_evidence_file_refuses_what_it_cannot_hold(self, tmp_path: Path) -> None:
        from enaible2_core.bag.policy import EvidenceSet, Sampling

        single = _folded([_wide(ONE, AS_3)], self.bom, generator=_rng())
        EvidenceSet((single,), np.array([1]), "0" * 64, 1.0, Sampling()).save(tmp_path / "a.npz")
        multi = _folded([_wide(ONE, AS_3), _wide(ONE, AS_4)], self.bom, generator=_rng())
        with pytest.raises(ValueError, match="foreign"):
            EvidenceSet((multi,), np.array([1]), "0" * 64, 1.0, Sampling()).save(tmp_path / "b.npz")


def _identical(a: pool.Evidence, b: pool.Evidence) -> None:
    assert a.named == b.named
    if a.layers is None or b.layers is None:
        assert a.layers is None and b.layers is None
    else:
        for x, y in zip(a.layers, b.layers, strict=True):
            assert (x is None and y is None) or (
                x is not None and y is not None and np.array_equal(x, y)
            )
    assert (a.masses is None and b.masses is None) or (
        a.masses is not None and b.masses is not None and np.array_equal(a.masses, b.masses)
    )
    assert (a.index, a.failed, a.gate) == (b.index, b.failed, b.gate)
    if a.candidates is None or b.candidates is None:
        assert a.candidates is None and b.candidates is None
    else:
        assert np.array_equal(a.candidates, b.candidates)
    assert len(a.contributions) == len(b.contributions)
    for x, y in zip(a.contributions, b.contributions, strict=True):
        if x is None or y is None:
            assert x is None and y is None
        else:
            assert np.array_equal(x, y, equal_nan=True)
    if a.foreign is None or b.foreign is None:
        assert a.foreign is None and b.foreign is None
    else:
        for f, g in zip(a.foreign, b.foreign, strict=True):
            if f is None or g is None:
                assert f is None and g is None
            else:
                assert np.array_equal(f, g, equal_nan=True)


class TestEvidenceBuilder:
    bom = _bom(c1=2, c2=1)

    @staticmethod
    def _shots(seed: int) -> list[BagObservation]:
        rng = np.random.default_rng(seed)
        shots = []
        for _ in range(6):
            # Mostly three parts (the target count), sometimes two or four: count-gate failures.
            n = int(rng.choice([2, 3, 3, 3, 4]))
            rows = rng.dirichlet(np.full(4, 0.3), size=n)
            shots.append(_wide(*(tuple(float(v) for v in r / r.sum()) for r in rows)))
        return shots

    @pytest.mark.parametrize("seed", range(12))
    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"method": "folded"},
            {"consistent_foreign": False},
            {"gate": 0.5},
            {"gate": "entropy"},
            {"method": "folded", "top_k": 3},
        ],
    )
    def test_every_prefix_equals_the_batch(self, seed: int, options: dict[str, Any]) -> None:
        shots = self._shots(seed)
        builder = pool.EvidenceBuilder(self.bom, generator=np.random.default_rng(seed), **options)
        for k, shot in enumerate(shots, 1):
            builder.add(shot)
            batch = pool.evidence(
                shots[:k], self.bom, generator=np.random.default_rng(seed), **options
            )
            _identical(builder.evidence(), batch)
            assert len(builder) == k

    def test_no_counted_shot_yet(self) -> None:
        builder = pool.EvidenceBuilder(self.bom, generator=_rng())
        builder.add(_wide(ONE))
        found = builder.evidence()
        assert found.candidates is None and found.failed == (True,)

    def test_a_failed_add_makes_it_unusable(self) -> None:
        builder = pool.EvidenceBuilder(_bom(c9=1), generator=_rng())
        with pytest.raises(KeyError):
            builder.add(_wide(ONE))
        assert builder.broken and len(builder) == 0
        with pytest.raises(RuntimeError, match="rebuild"):
            builder.add(_wide(ONE))
        with pytest.raises(RuntimeError, match="rebuild"):
            builder.evidence()


def _bayes(found: pool.Evidence, shots: list[BagObservation], w_out: float) -> list[float]:
    assert found.candidates is not None
    classes = shots[0].instances[0].class_ids
    n = len(shots[0].instances)
    weight = {c: 1.0 if k < len(classes) - 1 else w_out for k, c in enumerate(classes)}
    orders = list(itertools.permutations(range(n)))
    out = []
    for upto in range(1, len(shots) + 1):
        mass: dict[tuple[int, ...], float] = {}
        for z in itertools.product(range(len(classes)), repeat=n):
            value = math.prod(weight[classes[j]] for j in z)
            for shot in shots[:upto]:
                rows = [i.probs for i in shot.instances]
                value *= sum(
                    math.prod(rows[order[j]][z[j]] for j in range(n)) for order in orders
                ) / len(orders)
            counts = tuple(z.count(k) for k in range(len(classes)))
            mass[counts] = mass.get(counts, 0.0) + value
        total = sum(mass[tuple(int(v) for v in c)] for c in found.candidates)
        out.append(mass[tuple(int(v) for v in found.candidates[found.index])] / total)
    return out


class TestPriorOnce:
    def test_multiplicity_is_the_multinomial_coefficient(self) -> None:
        got = pool.log_multiplicity([(8, 8, 0), (7, 8, 1), (7, 7, 2)])
        assert np.exp(got) == pytest.approx([12870, 102960, 411840], rel=1e-12)
        assert pool.log_multiplicity([(4, 0)])[0] == 0.0
        assert np.exp(pool.log_multiplicity([(1, 1, 1, 1, 0)])[0]) == pytest.approx(24, rel=1e-12)

    @pytest.mark.parametrize("w_out", [1.0, 1 / 100])
    def test_matches_the_enumerated_posterior(self, w_out: float) -> None:
        rng = np.random.default_rng(3)
        bom = _bom(c1=2, c2=1)
        for _ in range(5):
            shots = [
                _obs(*(tuple(r) for r in rng.dirichlet(np.full(3, 0.7), size=3))) for _ in range(3)
            ]
            found = _folded(shots, bom, generator=_rng())
            assert pool.trace(found, w_out=w_out) == pytest.approx(
                _bayes(found, shots, w_out), rel=1e-9
            )

    def test_the_plain_product_is_not_that_posterior(self) -> None:
        # Open is whether the third part is class 2: (2, 1) against (3, 0), M = 3 against 1.
        shots = [_obs(GOOD, GOOD, (0.5, 0.45, 0.05))] * 3
        found = _folded(shots, _bom(c1=2, c2=1), generator=_rng())
        exact = _bayes(found, shots, 1 / 100)
        plain = pool.trace(found, w_out=1 / 100, repeat_prior=True)
        assert plain[0] == pytest.approx(exact[0], rel=1e-9)
        assert plain[-1] is not None and abs(plain[-1] - exact[-1]) > 1e-3

    def test_one_shot_is_unchanged(self) -> None:
        found = _folded([_obs(GOOD, (0.5, 0.45, 0.05))], _bom(c1=1, c2=1), generator=_rng())
        # Bit-identical: the thresholds are checked on single shots.
        assert pool.trace(found) == pool.trace(found, repeat_prior=True)
        a, b = pool.posterior(found), pool.posterior(found, repeat_prior=True)
        assert a is not None and b is not None and (a == b).all()

    def test_shots_without_information_do_not_move_q(self) -> None:
        two = (5, 6)
        blank = BagObservation(
            capture_id="b",
            shot_index=0,
            image_id="i",
            instances=tuple(
                ClassifiedInstance(
                    bbox=BBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0),
                    source="test",
                    probs=(0.5, 0.5),
                    class_ids=two,
                )
                for _ in range(4)
            ),
        )
        bom = BOM(entries=(BOMEntry(class_id=5, quantity=3), BOMEntry(class_id=6, quantity=1)))
        found = _folded([blank] * 6, bom, generator=_rng())
        assert pool.trace(found) == pytest.approx([4 / 16] * 6, rel=1e-12)
        plain = pool.trace(found, w_out=1.0, repeat_prior=True)
        assert plain[-1] is not None and plain[-1] < 0.1

    def test_count_failures_do_not_count_as_shots(self) -> None:
        shots = [_obs(GOOD, TWO, GOOD), _obs(GOOD, TWO), _obs(GOOD, (0.5, 0.45, 0.05), TWO)]
        found = _folded(shots, _bom(c1=2, c2=1), generator=_rng())
        assert found.failed == (False, True, False)
        counted = [shots[0], shots[2]]
        assert pool.trace(found)[-1] == pytest.approx(
            _bayes(
                _folded(counted, _bom(c1=2, c2=1), generator=_rng()),
                counted,
                pool.DEFAULT_W_OUT,
            )[-1],
            rel=1e-9,
        )

    def test_explain_follows_the_same_posterior(self) -> None:
        shots = [_obs(GOOD, GOOD, TWO), _obs(GOOD, (0.5, 0.45, 0.05), TWO)]
        bom = _bom(c1=2, c2=1)
        found = _folded(shots, bom, generator=_rng())
        q = pool.posterior(found)
        explained = pool.explain(found, bom.class_ids)
        assert q is not None and explained is not None
        assert explained.best_confidence == pytest.approx(float(q.max()), rel=1e-12)

    def test_a_gated_pool_keeps_the_product(self) -> None:
        shots = [_obs(GOOD, GOOD, TWO), _obs(GOOD, (0.5, 0.45, 0.05), TWO)]
        found = _folded(shots, _bom(c1=2, c2=1), generator=_rng(), gate=0.5)
        assert pool.trace(found, w_out=1.0) == pool.trace(found, w_out=1.0, repeat_prior=True)


def _all_occupancies(
    shots: list[BagObservation], listed: int, w_out: float
) -> list[dict[tuple[int, ...], float]]:
    classes = len(shots[0].instances[0].class_ids)
    n = len(shots[0].instances)
    orders = list(itertools.permutations(range(n)))
    out = []
    for upto in range(1, len(shots) + 1):
        mass: dict[tuple[int, ...], float] = {}
        for z in itertools.product(range(classes), repeat=n):
            value = math.prod(1.0 if j < listed else w_out for j in z)
            for shot in shots[:upto]:
                rows = [i.probs for i in shot.instances]
                value *= sum(
                    math.prod(rows[order[j]][z[j]] for j in range(n)) for order in orders
                ) / len(orders)
            counts = tuple(z.count(k) for k in range(classes))
            mass[counts] = mass.get(counts, 0.0) + value
        out.append(mass)
    return out


TWO4 = (0.02, 0.94, 0.02, 0.02)


def _hypotheses(shots: list[BagObservation], w_out: float) -> dict[tuple[Any, ...], float]:
    k = len(shots)
    full = [_full_matrix(o) for o in shots]
    folded = [np.column_stack([m[:, :2], m[:, 2:].sum(axis=1)]) for m in full]
    out: dict[tuple[Any, ...], float] = {}
    for c1 in range(4):
        for c2 in range(4 - c1):
            r = 3 - c1 - c2
            m = math.factorial(3) / (math.factorial(c1) * math.factorial(c2) * math.factorial(r))
            scale = m ** (1 - k) * w_out**r
            if r == 0:
                out[(c1, c2)] = scale * math.prod(
                    poisson.prob_exact_counts(f, (c1, c2, 0, 0)) for f in full
                )
            elif r == 1:
                for x, unit in ((3, (1, 0)), (4, (0, 1))):
                    out[(c1, c2, x)] = scale * math.prod(
                        poisson.prob_exact_counts(f, (c1, c2, *unit)) for f in full
                    )
            else:
                out[(c1, c2, "r", r)] = scale * math.prod(
                    poisson.prob_exact_counts(f, (c1, c2, r)) for f in folded
                )
    return out


class TestComplete:
    bom = _bom(c1=2, c2=1)

    @staticmethod
    def _shots(seed: int, k: int = 3) -> list[BagObservation]:
        rng = np.random.default_rng(seed)
        return [
            _wide(*(tuple(r) for r in rng.dirichlet(np.full(4, 0.6), size=3))) for _ in range(k)
        ]

    def test_it_is_the_default(self) -> None:
        builder = pool.EvidenceBuilder(self.bom, generator=_rng())
        assert builder.method == "complete"
        found = pool.evidence(self._shots(0), self.bom, generator=_rng())
        assert found.layers is not None and found.foreign is None

    def test_levels_enumerate_every_count_once(self) -> None:
        for n, m in ((1, 1), (3, 2), (5, 3), (6, 4)):
            states, step, log_m = complete.levels(n, m)
            assert sum(len(s) for s in states) == complete.n_states(n, m)
            for level, state in enumerate(states):
                assert (state.sum(axis=1) == level).all()
                assert len({tuple(row) for row in state.tolist()}) == len(state)
                expected = [
                    math.log(
                        math.factorial(n)
                        / (math.factorial(n - level) * math.prod(math.factorial(v) for v in row))
                    )
                    for row in state.tolist()
                ]
                assert log_m[level] == pytest.approx(expected, rel=1e-12, abs=1e-12)
            for level in range(n):
                for a in range(m):
                    moved = states[level].copy()
                    moved[:, a] += 1
                    assert np.array_equal(states[level + 1][step[level][:, a]], moved)

    def test_tables_equal_the_plain_dp(self) -> None:
        rng = np.random.default_rng(4)
        for trial in range(40):
            n, m, f = int(rng.integers(1, 6)), int(rng.integers(1, 4)), int(rng.integers(1, 4))
            full = rng.dirichlet(np.full(m + f, 0.4), size=n)
            if trial % 4 == 0:
                full[0, 0] = 0.0  # exact zeros: ruled-out hypotheses
            listed, foreign = full[:, :m], full[:, m:]
            folded = np.column_stack([listed, foreign.sum(axis=1)])
            states, _, _ = complete.levels(n, m)
            plain, single, fold = complete.tables(listed, foreign, n, m)
            with np.errstate(divide="ignore"):
                for i, c in enumerate(states[n].tolist()):
                    want = poisson.prob_exact_counts(full, (*c, *([0] * f)))
                    assert np.exp(plain[i]) == pytest.approx(want, rel=1e-10, abs=1e-300)
                for i, c in enumerate(states[n - 1].tolist()):
                    for x in range(f):
                        unit = [int(j == x) for j in range(f)]
                        want = poisson.prob_exact_counts(full, (*c, *unit))
                        assert np.exp(single[i, x]) == pytest.approx(want, rel=1e-10, abs=1e-300)
                for level, part in enumerate(fold):
                    for i, c in enumerate(states[level].tolist()):
                        want = poisson.prob_exact_counts(folded, (*c, n - level))
                        assert np.exp(part[i]) == pytest.approx(want, rel=1e-10, abs=1e-300)

    @pytest.mark.parametrize("w_out", [1.0, 1 / 100])
    @pytest.mark.parametrize("seed", range(4))
    def test_first_shot_is_exact_over_all_occupancies(self, seed: int, w_out: float) -> None:
        shots = self._shots(seed, 1)
        found = pool.evidence(shots, self.bom, generator=_rng())
        every = _all_occupancies(shots, 2, w_out)[0]
        got = pool.trace(found, w_out=w_out)[0]
        assert got == pytest.approx(every[(2, 1, 0, 0)] / sum(every.values()), rel=1e-9)
        stored = replace(found, layers=None)  # as loaded from an evidence file
        assert got == pytest.approx(pool.trace(stored, w_out=w_out)[0], rel=1e-12)

    @pytest.mark.parametrize("seed", range(4))
    def test_layers_of_one_shot_have_a_closed_form(self, seed: int) -> None:
        shots = self._shots(seed, 1)
        lazy = pool.evidence(shots, self.bom, generator=_rng(), shown=False)
        assert lazy.candidates is not None and len(lazy.candidates) == 1
        assert lazy.layers is not None and lazy.layers[0] is not None
        weights = _hypotheses(shots, 1.0)
        for r in range(4):
            want = sum(v for key, v in weights.items() if 3 - key[0] - key[1] == r)
            assert np.exp(lazy.layers[0][r]) == pytest.approx(want, rel=1e-9)
        full = pool.evidence(shots, self.bom, generator=_rng())
        assert pool.trace(full) == pytest.approx(pool.trace(lazy), rel=1e-12)

    @pytest.mark.parametrize("w_out", [1.0, 1 / 100, 1 / 20])
    @pytest.mark.parametrize("seed", range(4))
    def test_every_shot_matches_its_definition(self, seed: int, w_out: float) -> None:
        shots = self._shots(seed, 4)
        got = pool.trace(pool.evidence(shots, self.bom, generator=_rng()), w_out=w_out)
        for k in range(1, 5):
            weights = _hypotheses(shots[:k], w_out)
            assert got[k - 1] == pytest.approx(weights[(2, 1)] / sum(weights.values()), rel=1e-9)

    @pytest.mark.parametrize("w_out", [1.0, 1 / 100])
    @pytest.mark.parametrize("seed", range(8))
    def test_never_above_the_exact_posterior(self, seed: int, w_out: float) -> None:
        shots = self._shots(seed, 3)
        got = pool.trace(pool.evidence(shots, self.bom, generator=_rng()), w_out=w_out)
        every = _all_occupancies(shots, 2, w_out)
        for k in range(3):
            exact = every[k][(2, 1, 0, 0)] / sum(every[k].values())
            value = got[k]
            assert value is not None and value <= exact * (1 + 1e-9)

    def test_it_does_not_depend_on_the_generator(self) -> None:
        shots = self._shots(3)
        a = pool.evidence(shots, self.bom, generator=np.random.default_rng(1), top_k=3)
        b = pool.evidence(shots, self.bom, generator=np.random.default_rng(2), n_samples=7)
        _identical(a, b)

    def test_the_shown_hypotheses_carry_the_best_one(self) -> None:
        for seed in range(6):
            shots = self._shots(seed, 3)
            found = pool.evidence(shots, self.bom, generator=_rng())
            assert found.candidates is not None and found.named is not None
            for w_out in (1.0, 1 / 100):
                weights = _hypotheses(shots, w_out)
                total = sum(weights.values())
                q = pool.posterior(found, w_out=w_out)
                assert q is not None and q.sum() <= 1.0 + 1e-9
                assert q.max() == pytest.approx(max(weights.values()) / total, rel=1e-9)
                assert q[found.index] == pytest.approx(weights[(2, 1)] / total, rel=1e-9)

    def test_explain_names_the_foreign_class(self) -> None:
        shots = [_wide(ONE, ONE, AS_3), _wide(ONE, AS_3, ONE)]
        found = pool.evidence(shots, self.bom, generator=_rng())
        # Without a prior: class 3 is supported 8.6 times better than the ordered 2.
        explained = pool.explain(found, self.bom.class_ids, w_out=1.0)
        assert explained is not None
        assert explained.best == (2, 0, 1) and explained.foreign_classes == ((3, 1),)
        assert explained.missing == {2: 1} and explained.foreign == 1
        accepted = pool.explain(found, self.bom.class_ids, w_out=1e-6)
        assert accepted is not None and accepted.best == (2, 1, 0) and not accepted.missing

    def test_two_foreign_parts_have_no_names(self) -> None:
        shots = [_wide(ONE, AS_3, AS_4), _wide(AS_4, ONE, AS_3)]
        found = pool.evidence(shots, _bom(c1=1, c2=2), generator=_rng())
        explained = pool.explain(found, (1, 2), w_out=1.0)
        assert explained is not None
        assert explained.best == (1, 0, 2) and explained.foreign_classes == ()
        assert explained.foreign == 2 and explained.missing == {2: 2}

    def test_the_station_and_the_batch_see_the_same_q(self) -> None:
        for seed in range(6):
            shots = TestEvidenceBuilder._shots(seed)
            builder = pool.EvidenceBuilder(self.bom, generator=_rng())
            online = []
            for shot in shots:
                builder.add(shot)
                online.append(pool.trace(builder.evidence())[-1])
            assert pool.trace(pool.evidence(shots, self.bom, generator=_rng())) == online
            assert pool.trace(
                pool.evidence(shots, self.bom, generator=_rng(), shown=False)
            ) == pytest.approx(online, rel=1e-12)

    def test_count_failures_are_not_shots(self) -> None:
        shots = [_wide(ONE, ONE, TWO4), _wide(ONE, ONE), _wide(ONE, TWO4, ONE)]
        found = pool.evidence(shots, self.bom, generator=_rng())
        assert found.failed == (False, True, False)
        assert found.layers is not None and found.layers[1] is None
        q = pool.trace(found)
        assert q[0] == q[1]
        counted = pool.trace(pool.evidence([shots[0], shots[2]], self.bom, generator=_rng()))
        assert q[2] == pytest.approx(counted[1], rel=1e-12)

    def test_many_shots_stay_finite(self) -> None:
        shots = [_wide(ONE, ONE, TWO4), _wide(ONE, TWO4, ONE), _wide(TWO4, ONE, ONE)] * 4
        q = pool.trace(pool.evidence(shots[:11], self.bom, generator=_rng()))
        assert all(v is not None and 0.0 < v <= 1.0 for v in q)
        assert q[-1] == pytest.approx(1.0, abs=1e-9)
        wrong = pool.trace(pool.evidence(shots[:11], _bom(c1=1, c2=2), generator=_rng()))
        assert wrong[-1] is not None and wrong[-1] < 1e-9

    def test_repeat_prior_belongs_to_folded_evidence(self) -> None:
        found = pool.evidence(self._shots(0), self.bom, generator=_rng())
        with pytest.raises(ValueError, match="repeat_prior"):
            pool.trace(found, repeat_prior=True)

    def test_a_large_order_falls_back_to_the_folded_computation(self) -> None:
        builder = pool.EvidenceBuilder(self.bom, generator=_rng(), max_states=5)
        assert builder.method == "folded"
        builder.add(self._shots(0, 1)[0])
        assert builder.evidence().layers is None
        with pytest.raises(ValueError, match="states"):
            pool.EvidenceBuilder(self.bom, generator=_rng(), max_states=5, method="complete")
        assert pool.EvidenceBuilder(self.bom, generator=_rng(), gate=0.5).method == "folded"
        with pytest.raises(ValueError, match="folded"):
            pool.EvidenceBuilder(self.bom, generator=_rng(), gate=0.5, method="complete")

    def test_an_order_too_large_for_both_computations_is_refused(self) -> None:
        for quantities in ([6] * 7, [3] * 10, [1] * 20, [2] * 12):
            with pytest.raises(pool.OrderTooLargeError):
                pool.EvidenceBuilder(_order(quantities), generator=_rng())

    def test_every_order_of_up_to_17_parts_is_accepted(self) -> None:
        for n in range(1, 18):
            for m in range(1, n + 1):
                assert poisson.largest_box(n, m + 1) <= pool.DEFAULT_MAX_BOX
        for quantities in ([10] * 4, [4] * 7):
            pool.EvidenceBuilder(_order(quantities), generator=_rng())

    def test_largest_box_bounds_every_count_vector(self) -> None:
        for n in range(7):
            vectors = [c for c in itertools.product(range(n + 1), repeat=3) if sum(c) == n]
            assert poisson.largest_box(n, 3) == max(math.prod(v + 1 for v in c) for c in vectors)

    @pytest.mark.parametrize("foreign", [0, 1, 2])
    def test_a_foreign_part_in_a_large_order_is_not_accepted(self, foreign: int) -> None:
        classes = tuple(range(12))
        truth = [i for i in range(8) for _ in range(3)]
        seen = [8 + k for k in range(foreign)] + truth[foreign:]
        shot = BagObservation(
            capture_id="b",
            shot_index=0,
            image_id="i",
            instances=tuple(
                ClassifiedInstance(
                    bbox=BBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0),
                    source="test",
                    probs=tuple(0.9989 if c == s else 0.0001 for c in classes),
                    class_ids=classes,
                )
                for s in seen
            ),
        )
        q = pool.trace(pool.evidence([shot], _order([3] * 8), generator=_rng()))[-1]
        assert q is not None
        assert q > 0.9 if foreign == 0 else q < 0.05

    def test_the_evidence_file_holds_single_shots(self, tmp_path: Path) -> None:
        from enaible2_core.bag.policy import EvidenceSet, Sampling

        single = pool.evidence(self._shots(0, 1), self.bom, generator=_rng(), shown=False)
        shown = pool.evidence(self._shots(1, 1), self.bom, generator=_rng())
        nothing = pool.evidence([_wide(ONE)], self.bom, generator=_rng())
        original = EvidenceSet(
            (single, shown, nothing), np.array([1, 1, 0]), "0" * 64, 1.0, Sampling()
        )
        loaded = EvidenceSet.load(original.save(tmp_path / "a.npz"))
        for w_out in (1.0, 1 / 100, 1 / 20):
            assert loaded.final_confidences(w_out) == pytest.approx(
                original.final_confidences(w_out), rel=1e-12
            )
        multi = pool.evidence(self._shots(0, 2), self.bom, generator=_rng())
        with pytest.raises(ValueError, match="single shots"):
            EvidenceSet((multi,), np.array([1]), "0" * 64, 1.0, Sampling()).save(tmp_path / "b.npz")
        mixed = _folded(self._shots(0, 1), self.bom, generator=_rng())
        with pytest.raises(ValueError, match="one method"):
            EvidenceSet((single, mixed), np.array([1, 1]), "0" * 64, 1.0, Sampling()).save(
                tmp_path / "c.npz"
            )

    def test_several_captures_without_layers_are_refused(self) -> None:
        found = pool.evidence(self._shots(0, 2), self.bom, generator=_rng())
        with pytest.raises(ValueError, match="layers"):
            pool.trace(replace(found, layers=None))
