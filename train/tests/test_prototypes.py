from __future__ import annotations

import numpy as np
import pytest

from enaible2_train.training import prototypes as proto

DIM = 24
CLASSES = 5


def by_class(seed: int = 0, empty: tuple[int, ...] = (3,)) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for index in range(CLASSES):
        if index in empty:
            out.append(np.empty((0, DIM), dtype=np.float32))
            continue
        centre = rng.normal(scale=4.0, size=DIM).astype(np.float32)
        out.append((centre + rng.normal(scale=0.5, size=(30, DIM))).astype(np.float32))
    return out


def fitted(seed: int = 0) -> tuple[proto.Prototypes, np.ndarray, np.ndarray]:
    embeddings = by_class(seed)
    prototypes = proto.fit(embeddings)
    chol = proto.cholesky_factor(prototypes.precision).astype(np.float32)
    present = np.where(prototypes.present)[0]
    projected = (np.nan_to_num(prototypes.class_means[present]).astype(np.float64) @ chol).astype(
        np.float32
    )
    return prototypes, chol, projected


def score_quadratic(features: np.ndarray, prototypes: proto.Prototypes) -> np.ndarray:
    """The unfactorised reference form."""
    best = np.full(features.shape[0], np.inf, dtype=np.float64)
    for mean in prototypes.class_means[np.where(prototypes.present)[0]]:
        difference = features - mean
        best = np.minimum(best, np.sum((difference @ prototypes.precision) * difference, axis=1))
    return (-best).astype(np.float32)


def test_a_class_without_support_gets_no_prototype() -> None:
    prototypes = proto.fit(by_class())
    assert not prototypes.present[3]
    assert np.isnan(prototypes.class_means[3]).all()


def test_the_projected_score_equals_the_quadratic_one() -> None:
    prototypes, chol, projected = fitted()
    features = np.concatenate([e for e in by_class() if e.size])[:50]
    fast = proto.score_projected(features, chol, projected)
    reference = score_quadratic(features, prototypes)
    np.testing.assert_allclose(fast, reference, rtol=1e-3, atol=1e-2)


def test_the_projection_is_x_at_l_and_not_the_other_way_round() -> None:
    prototypes, chol, projected = fitted()
    features = np.concatenate([e for e in by_class() if e.size])[:20]
    right = proto.score_projected(features, chol, projected)
    wrong_means = np.nan_to_num(prototypes.class_means[np.where(prototypes.present)[0]]) @ chol.T
    wrong = proto.score_projected(features, chol.T, wrong_means.astype(np.float32))
    assert not np.allclose(right, wrong)


def test_a_crop_from_the_fitted_distribution_scores_higher_than_noise() -> None:
    _, chol, projected = fitted()
    inside = np.concatenate([e for e in by_class() if e.size])[:50]
    outside = np.random.default_rng(1).normal(scale=40.0, size=(50, DIM)).astype(np.float32)
    assert (
        proto.score_projected(inside, chol, projected).mean()
        > proto.score_projected(outside, chol, projected).mean()
    )


def test_a_dimension_mismatch_is_named_rather_than_broadcast() -> None:
    _, chol, projected = fitted()
    with pytest.raises(ValueError, match="to match the prototypes"):
        proto.score_projected(np.zeros((4, DIM + 1), np.float32), chol, projected)
    with pytest.raises(ValueError, match="must be square"):
        proto.score_projected(np.zeros((4, DIM), np.float32), chol[:, :3], projected)


def test_an_empty_feature_set_returns_nothing_rather_than_failing() -> None:
    _, chol, projected = fitted()
    assert proto.score_projected(np.empty((0, DIM), np.float32), chol, projected).size == 0


def test_a_broken_fit_refuses_to_produce_a_score() -> None:
    with pytest.raises(RuntimeError, match="not positive definite"):
        proto.cholesky_factor(-np.eye(4, dtype=np.float32))


def test_p_valid_counts_a_tie_as_better_and_reaches_both_ends() -> None:
    reference = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert proto.p_valid(np.array([2.0]), reference)[0] == pytest.approx(0.5)
    assert proto.p_valid(np.array([0.0]), reference)[0] == pytest.approx(0.0)
    assert proto.p_valid(np.array([9.0]), reference)[0] == pytest.approx(1.0)


def test_p_valid_is_monotone_in_the_score() -> None:
    reference = np.sort(np.random.default_rng(0).normal(size=200).astype(np.float32))
    scores = np.linspace(-3, 3, 50, dtype=np.float32)
    values = proto.p_valid(scores, reference)
    assert np.all(np.diff(values) >= 0)


def test_the_blob_carries_the_hash_of_the_weights_it_was_fitted_on() -> None:
    prototypes = proto.fit(by_class())
    blob = proto.blob(
        prototypes,
        class_ids=tuple(range(CLASSES)),
        id_scores_sorted=np.array([1.0, 2.0], dtype=np.float32),
        state_dict_sha256="sha256:" + "a" * 64,
    )
    assert blob["state_dict_sha256"].endswith("a" * 64)
    assert blob["schema_version"] == proto.SCHEMA_VERSION
    assert blob["proj_means_present"].shape == (int(prototypes.present.sum()), DIM)
    assert blob["id_split"] == "dev"


def test_the_blob_scores_the_same_way_the_reference_form_does() -> None:
    prototypes, _, _ = fitted()
    blob = proto.blob(
        prototypes,
        class_ids=tuple(range(CLASSES)),
        id_scores_sorted=np.empty(0, dtype=np.float32),
        state_dict_sha256="sha256:" + "a" * 64,
    )
    features = np.concatenate([e for e in by_class() if e.size])[:20]
    np.testing.assert_allclose(
        proto.score_projected(
            features, np.asarray(blob["chol_L"]), np.asarray(blob["proj_means_present"])
        ),
        score_quadratic(features, prototypes),
        rtol=1e-3,
        atol=1e-2,
    )
