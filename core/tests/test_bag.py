from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enaible2_core.bag import poisson
from enaible2_core.bag.build import build
from enaible2_core.contracts import (
    BOM,
    BagObservation,
    BBox,
    BOMEntry,
    ClassifiedInstance,
)

CLASSES = (3, 12, 41)


def _instance(probs: tuple[float, ...], class_ids: tuple[int, ...] = CLASSES) -> ClassifiedInstance:
    return ClassifiedInstance(
        bbox=BBox(x1=0, y1=0, x2=10, y2=10),
        source="test",
        probs=probs,
        class_ids=class_ids,
    )


def _observation(*probs: tuple[float, ...]) -> BagObservation:
    return BagObservation(
        capture_id="c",
        shot_index=0,
        image_id="i",
        instances=tuple(_instance(p) for p in probs),
    )


def _bom(**quantities: int) -> BOM:
    return BOM(
        entries=tuple(
            BOMEntry(class_id=int(key.removeprefix("c")), quantity=value)
            for key, value in quantities.items()
        )
    )


def _unscaled_dp(matrix: np.ndarray, counts: tuple[int, ...]) -> float:
    instances, classes = matrix.shape
    state = np.zeros(tuple(value + 1 for value in counts))
    state[(0,) * classes] = 1.0
    destination = [
        tuple(slice(1, None) if axis == j else slice(None) for axis in range(classes))
        for j in range(classes)
    ]
    source = [
        tuple(slice(0, -1) if axis == j else slice(None) for axis in range(classes))
        for j in range(classes)
    ]
    for instance in range(instances):
        following = np.zeros_like(state)
        for j in range(classes):
            following[destination[j]] += state[source[j]] * matrix[instance, j]
        state = following
    return float(state[counts])


def _brute_force(matrix: np.ndarray, counts: tuple[int, ...]) -> float:
    instances, classes = matrix.shape
    total = 0.0
    for assignment in itertools.product(range(classes), repeat=instances):
        occupancy = [0] * classes
        for class_index in assignment:
            occupancy[class_index] += 1
        if tuple(occupancy) == counts:
            total += math.prod(matrix[i, j] for i, j in enumerate(assignment))
    return total


class TestExactLaw:
    @given(
        instances=st.integers(min_value=1, max_value=6),
        classes=st.integers(min_value=2, max_value=3),
        seed=st.integers(min_value=0, max_value=2**16),
    )
    @settings(max_examples=25, deadline=None)
    def test_the_dynamic_program_agrees_with_brute_force(
        self, instances: int, classes: int, seed: int
    ) -> None:
        rng = np.random.default_rng(seed)
        matrix = rng.dirichlet(np.ones(classes), size=instances)
        counts = tuple(
            int(v) for v in np.bincount(rng.integers(0, classes, instances), minlength=classes)
        )
        assert poisson.prob_exact_counts(matrix, counts) == pytest.approx(
            _brute_force(matrix, counts), rel=1e-9, abs=1e-15
        )

    @given(
        instances=st.integers(min_value=1, max_value=8),
        seed=st.integers(min_value=0, max_value=2**16),
    )
    @settings(max_examples=20, deadline=None)
    def test_probabilities_over_all_occupancies_sum_to_one(self, instances: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        matrix = rng.dirichlet(np.ones(3), size=instances)
        total = sum(
            poisson.prob_exact_counts(matrix, counts)
            for counts in itertools.product(range(instances + 1), repeat=3)
            if sum(counts) == instances
        )
        assert total == pytest.approx(1.0, abs=1e-9)

    def test_a_long_chain_of_confident_instances_stays_exact(self) -> None:
        matrix = np.tile(np.array([0.9, 0.05, 0.05]), (40, 1))
        assert poisson.prob_exact_counts(matrix, (40, 0, 0)) == pytest.approx(0.9**40, rel=1e-9)

    @pytest.mark.parametrize("instances", [20, 60, 140])
    def test_the_renormalisation_changes_nothing_at_realistic_sizes(self, instances: int) -> None:
        matrix = np.tile(np.array([0.4, 0.3, 0.2, 0.1]), (instances, 1))
        quarter = instances // 4
        counts = (quarter, quarter, quarter, instances - 3 * quarter)
        assert poisson.prob_exact_counts(matrix, counts) == pytest.approx(
            _unscaled_dp(matrix, counts), rel=1e-13
        )

    def test_counts_that_cannot_be_reached_raise(self) -> None:
        matrix = np.tile(np.array([0.5, 0.5]), (4, 1))
        with pytest.raises(ValueError, match="counts sum to 3 but there are 4"):
            poisson.prob_exact_counts(matrix, (2, 1))


class TestSampling:
    @staticmethod
    def _matrix() -> np.ndarray:
        return np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])

    def test_the_same_generator_state_gives_the_same_candidates(self) -> None:
        first = poisson.sample_top_candidates(
            self._matrix(), generator=np.random.default_rng(4), n_samples=2000
        )
        second = poisson.sample_top_candidates(
            self._matrix(), generator=np.random.default_rng(4), n_samples=2000
        )
        assert first == second

    def test_the_most_sampled_occupancy_is_the_most_probable_one(self) -> None:
        matrix = self._matrix()
        candidates = poisson.sample_top_candidates(
            matrix, generator=np.random.default_rng(1), n_samples=40_000, top_k=3
        )
        exact = {
            counts: poisson.prob_exact_counts(matrix, counts)
            for counts in itertools.product(range(4), repeat=3)
            if sum(counts) == 3
        }
        assert candidates[0][0] == max(exact, key=lambda k: exact[k])
        assert candidates[0][1] == pytest.approx(exact[candidates[0][0]], abs=0.02)


class TestBuild:
    def test_rows_sum_to_one_and_the_last_column_is_foreign_mass(self) -> None:
        observation = _observation((0.6, 0.3, 0.1), (0.2, 0.2, 0.6))
        prepared = build(observation, _bom(c3=1, c12=1))
        assert prepared.probabilities.shape == (2, 3)
        assert prepared.probabilities.sum(axis=1) == pytest.approx(np.ones(2))
        # Class 41 is not in the BOM, so its mass becomes foreign.
        assert prepared.probabilities[:, -1] == pytest.approx(np.array([0.1, 0.6]))

    def test_the_target_carries_a_zero_for_the_foreign_column(self) -> None:
        prepared = build(_observation((0.6, 0.3, 0.1)), _bom(c3=1))
        assert prepared.target == (1, 0)

    def test_reachability_reports_the_wrong_number_of_parts(self) -> None:
        bom = _bom(c3=1, c12=1)
        assert build(_observation((0.6, 0.3, 0.1), (0.2, 0.7, 0.1)), bom).reachable
        assert not build(_observation((0.6, 0.3, 0.1)), bom).reachable

    def test_a_bom_class_the_model_cannot_produce_raises(self) -> None:
        with pytest.raises(KeyError, match="does not produce"):
            build(_observation((0.6, 0.3, 0.1)), _bom(c99=1))

    def test_an_empty_observation_builds_an_empty_matrix(self) -> None:
        prepared = build(BagObservation(capture_id="c", shot_index=0, image_id="i"), _bom(c3=2))
        assert prepared.n_instances == 0
        assert not prepared.reachable
