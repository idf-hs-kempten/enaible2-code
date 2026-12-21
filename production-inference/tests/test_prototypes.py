"""Arithmetic of the Mahalanobis crop-confidence reader: pure numerics, no torch.load, CUDA or images."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from inference.prototypes import (
    Prototypes,
    p_valid_from_reference,
    state_dict_sha256,
)

DIM = 24
N_CLASSES = 5


def _spd(dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim))
    return (a @ a.T + dim * np.eye(dim)).astype(np.float32)


def _build(precision: np.ndarray, means: np.ndarray, present: np.ndarray) -> dict:
    chol = np.linalg.cholesky(precision.astype(np.float64))
    idx = np.where(present)[0].astype(np.int32)
    proj = (np.nan_to_num(means[idx]).astype(np.float64) @ chol).astype(np.float32)
    return {
        "schema_version": 1,
        "dim": means.shape[1],
        "n_classes": means.shape[0],
        "class_names": [str(i) for i in range(means.shape[0])],
        "present": present,
        "class_means": means,
        "precision": precision,
        "chol_L": chol.astype(np.float32),
        "proj_means_present": proj,
        "present_idx": idx,
        "id_scores_sorted": np.empty(0, dtype=np.float32),
    }


def _naive_score(x: np.ndarray, means: np.ndarray, precision: np.ndarray, present: np.ndarray):
    best = np.full(x.shape[0], np.inf)
    for mu in means[np.where(present)[0]]:
        d = x - mu
        best = np.minimum(best, np.einsum("nd,de,ne->n", d, precision, d))
    return -best


def test_cholesky_matches_quadratic_form() -> None:
    rng = np.random.default_rng(1)
    precision = _spd(DIM)
    means = rng.standard_normal((N_CLASSES, DIM)).astype(np.float32) * 2.0
    present = np.ones(N_CLASSES, dtype=bool)
    proto = _build(precision, means, present)

    x = rng.standard_normal((32, DIM)).astype(np.float32)
    got = Prototypes.from_blob(
        {"prototypes": proto, "state_dict": {}, "class_names": proto["class_names"]},
        feature_dim=DIM,
        device="cpu",
        verify_hash=False,
    ).score(torch.from_numpy(x))
    want = _naive_score(x.astype(np.float64), means.astype(np.float64), precision.astype(np.float64), present)

    assert np.allclose(got, want, rtol=1e-4, atol=1e-3), f"max abs {np.abs(got - want).max():.3e}"


def test_absent_classes_excluded() -> None:
    rng = np.random.default_rng(2)
    precision = _spd(DIM)
    means = rng.standard_normal((N_CLASSES, DIM)).astype(np.float32) * 5.0
    present = np.ones(N_CLASSES, dtype=bool)
    present[2] = False
    means[2] = np.nan  # exactly how fit_prototypes marks an unsupported class

    proto = _build(precision, means, present)
    protos = Prototypes.from_blob(
        {"prototypes": proto, "state_dict": {}, "class_names": proto["class_names"]},
        feature_dim=DIM,
        device="cpu",
        verify_hash=False,
    )
    assert protos.n_present == N_CLASSES - 1, "the absent class was not excluded"

    near_origin = torch.zeros(1, DIM) + 1e-3
    score = protos.score(near_origin)
    assert np.isfinite(score).all(), "NaN leaked from an absent class"

    # With only the real (far-from-origin) prototypes left, a point at the origin must be far from
    # all of them. A phantom origin prototype would drive this to ~0.
    expected = _naive_score(
        near_origin.numpy().astype(np.float64),
        means.astype(np.float64),
        precision.astype(np.float64),
        present,
    )
    assert np.allclose(score, expected, rtol=1e-4, atol=1e-3)
    assert score[0] < -1.0, "a near-origin point scored as if a prototype sat at the origin"


def test_no_prototypes_returns_none() -> None:
    assert (
        Prototypes.from_blob({"state_dict": {}, "class_names": ["0"]}, feature_dim=DIM, device="cpu") is None
    )


def test_hash_mismatch_raises() -> None:
    precision = _spd(DIM)
    means = np.zeros((N_CLASSES, DIM), dtype=np.float32)
    proto = _build(precision, means, np.ones(N_CLASSES, dtype=bool))
    proto["state_dict_sha256"] = "0" * 64

    with pytest.raises(RuntimeError, match="do not belong to these weights"):
        Prototypes.from_blob(
            {
                "prototypes": proto,
                "state_dict": {"w": torch.zeros(2, 2)},
                "class_names": proto["class_names"],
            },
            feature_dim=DIM,
            device="cpu",
        )


def test_dim_mismatch_raises() -> None:
    precision = _spd(DIM)
    proto = _build(precision, np.zeros((N_CLASSES, DIM), dtype=np.float32), np.ones(N_CLASSES, dtype=bool))
    with pytest.raises(RuntimeError, match="different backbones"):
        Prototypes.from_blob(
            {"prototypes": proto, "state_dict": {}, "class_names": proto["class_names"]},
            feature_dim=DIM + 8,
            device="cpu",
        )


def test_descending_reference_raises() -> None:
    precision = _spd(DIM)
    proto = _build(precision, np.zeros((N_CLASSES, DIM), dtype=np.float32), np.ones(N_CLASSES, dtype=bool))
    proto["id_scores_sorted"] = np.array([5.0, 3.0, 1.0], dtype=np.float32)
    with pytest.raises(RuntimeError, match="not ascending"):
        Prototypes.from_blob(
            {"prototypes": proto, "state_dict": {}, "class_names": proto["class_names"]},
            feature_dim=DIM,
            device="cpu",
            verify_hash=False,
        )


def test_id_quantile_matches_searchsorted() -> None:
    ref = np.sort(np.random.default_rng(3).standard_normal(500).astype(np.float32))
    probe = np.array([ref[0] - 1, ref[0], ref[249], ref[-1], ref[-1] + 1], dtype=np.float32)

    got = p_valid_from_reference(probe, ref)
    want = (np.searchsorted(ref, probe, side="right") / len(ref)).astype(np.float32)

    assert np.array_equal(got, want)
    assert got[0] == 0.0, "worse than every reference crop must map to exactly 0.0"
    assert got[-1] == 1.0, "better than every reference crop must map to exactly 1.0"
    assert np.all(np.diff(got) >= 0), "the mapping must be monotone"


def test_p_valid_is_a_quantile() -> None:
    ref = np.sort(np.random.default_rng(4).standard_normal(10_000).astype(np.float32))
    assert abs(float(p_valid_from_reference(np.percentile(ref, 5), ref)) - 0.05) < 1e-3
    assert abs(float(p_valid_from_reference(np.percentile(ref, 50), ref)) - 0.50) < 1e-3


def test_state_dict_hash_is_stable() -> None:
    sd = {"b": torch.randn(3, 4), "a": torch.randn(5), "n": torch.tensor(7)}
    base = state_dict_sha256(sd)

    assert state_dict_sha256({k: sd[k] for k in reversed(list(sd))}) == base
    noncontig = dict(sd, b=sd["b"].t().contiguous().t())
    assert not noncontig["b"].is_contiguous()
    assert state_dict_sha256(noncontig) == base

    perturbed = {k: v.clone() for k, v in sd.items()}
    perturbed["a"][0] += 1e-6
    assert state_dict_sha256(perturbed) != base


def test_bfloat16_hashes_without_crashing() -> None:
    t = torch.randn(4).bfloat16()
    assert state_dict_sha256({"x": t}) != state_dict_sha256({"x": t.view(torch.int16)})


def test_empty_features_score_empty() -> None:
    precision = _spd(DIM)
    proto = _build(precision, np.zeros((N_CLASSES, DIM), dtype=np.float32), np.ones(N_CLASSES, dtype=bool))
    protos = Prototypes.from_blob(
        {"prototypes": proto, "state_dict": {}, "class_names": proto["class_names"]},
        feature_dim=DIM,
        device="cpu",
        verify_hash=False,
    )
    assert protos.score(torch.empty(0, DIM)).shape == (0,)
    assert protos.to_p_valid(np.empty(0, dtype=np.float32)) is None  # no reference stored
