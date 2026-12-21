from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from enaible2_core.bag import pool
from enaible2_core.bag.policy import (
    CouplingError,
    EvidenceSet,
    PoolPolicy,
    PoolSettings,
    Sampling,
    collapsed,
    policy_path_for,
    refit,
)

HASH = "a" * 64
FIT: dict[str, Any] = {"accept_at": None, "final_at": None}
"""Settings overrides that make `refit` fit the thresholds instead of using fixed ones."""


def _case(rng: np.random.Generator, good: bool, shots: int = 1) -> pool.Evidence:
    candidates = np.array([[1, 1, 0], [2, 0, 0], [1, 0, 1]], dtype=np.int64)
    parts = []
    for _ in range(shots):
        strength = rng.uniform(2.0, 6.0) if good else rng.uniform(-3.0, 1.0)
        logits = np.array([strength, 0.0, rng.uniform(-1.0, 1.0)])
        parts.append(logits - np.log(np.exp(logits).sum()))
    return pool.Evidence(candidates, 0, tuple(parts), (False,) * shots, 1.0)


def _set(n_good: int = 400, n_bad: int = 1600, seed: int = 0) -> EvidenceSet:
    rng = np.random.default_rng(seed)
    cases = [_case(rng, True) for _ in range(n_good)] + [_case(rng, False) for _ in range(n_bad)]
    labels = np.array([1] * n_good + [0] * n_bad)
    return EvidenceSet(tuple(cases), labels, HASH, 0.95, Sampling())


class TestEvidencePersistence:
    def test_round_trip_is_exact(self, tmp_path: Path) -> None:
        original = _set(20, 20)
        failing = pool.Evidence(None, -1, (None,), (True,), 1.0)
        original = EvidenceSet(
            (*original.cases, failing),
            np.append(original.labels, 0),
            HASH,
            0.95,
            Sampling(),
        )
        loaded = EvidenceSet.load(original.save(tmp_path / "e.npz"))
        assert len(loaded.cases) == len(original.cases)
        assert loaded.state_dict_sha256 == HASH and loaded.temperature == 0.95
        np.testing.assert_array_equal(
            loaded.final_confidences(0.05), original.final_confidences(0.05)
        )
        assert loaded.cases[-1].candidates is None and loaded.cases[-1].failed == (True,)

    def test_no_pickle_is_needed(self, tmp_path: Path) -> None:
        path = _set(5, 5).save(tmp_path / "e.npz")
        with np.load(path, allow_pickle=False) as data:
            assert "candidates" in data


class TestRefit:
    def test_fit_meets_the_targets_on_the_calibration_set(self) -> None:
        policy = refit(
            _set(), PoolSettings(accept_target=0.01, final_target=0.02, **FIT), check_edge=False
        )
        assert policy.fit is not None
        assert policy.fit.synth_far_accept <= 0.01
        assert policy.fit.synth_far_final <= 0.02
        assert policy.source == "fit"
        assert policy.final_at <= policy.accept_at

    def test_manual_thresholds_are_taken_and_reported(self) -> None:
        settings = PoolSettings(accept_at=0.99, final_at=0.7)
        policy = refit(_set(), settings)
        assert (policy.accept_at, policy.final_at, policy.source) == (0.99, 0.7, "manual")
        assert policy.fit is not None and 0.0 <= policy.fit.synth_frr_final <= 1.0

    def test_a_collapsing_setting_is_refused(self) -> None:
        with pytest.raises(ValueError):
            refit(_set(), PoolSettings(accept_at=1.0, final_at=1.0))

    def test_not_strict_returns_a_collapsed_fit(self) -> None:
        # Training warns about a collapse and still builds the candidate.
        policy = refit(_set(), PoolSettings(accept_at=1.0, final_at=1.0), strict=False)
        assert collapsed(policy)
        assert policy.fit is not None and policy.fit.synth_frr_final > pool.COLLAPSE_FRR

    def test_not_strict_returns_a_fitted_collapse(self) -> None:
        # No good case is separable: the fitted final_at rejects (nearly) all of them.
        rng = np.random.default_rng(3)
        cases = tuple(_case(rng, False) for _ in range(2000))
        labels = np.array([1] * 400 + [0] * 1600)
        evidence = EvidenceSet(cases, labels, HASH, 0.95, Sampling())
        with pytest.raises(ValueError):
            refit(evidence, PoolSettings(accept_target=0.0001, final_target=0.0002, **FIT))
        settings = PoolSettings(accept_target=0.0001, final_target=0.0002, **FIT)
        policy = refit(evidence, settings, strict=False)
        assert collapsed(policy)
        assert policy.fit is not None and policy.fit.edge

    def test_not_strict_records_a_near_edge(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from enaible2_core.bag import policy as module

        monkeypatch.setattr(module, "edge_check", lambda *_: ([{"w_out": 0.01, "jump": 0.3}], True))
        settings = PoolSettings(accept_target=0.01, final_target=0.02, **FIT)
        with pytest.raises(ValueError):
            refit(_set(), settings)
        policy = refit(_set(), settings, strict=False)
        assert policy.fit is not None and policy.fit.edge_near
        assert not collapsed(policy)

    def test_config_hash_follows_the_threshold_fields(self) -> None:
        a = PoolSettings().config_hash()
        assert a != PoolSettings(w_out=0.1).config_hash()

    def test_unknown_keys_are_refused(self) -> None:
        with pytest.raises(ValueError):
            PoolSettings.model_validate({"w_out": 0.1, "typo": 1})

    def test_refits_have_their_own_file(self, tmp_path: Path) -> None:
        assert policy_path_for(tmp_path, PoolSettings()) != policy_path_for(
            tmp_path, PoolSettings(w_out=0.1)
        )


class TestPolicyFile:
    def test_round_trip_and_coupling(self, tmp_path: Path) -> None:
        policy = refit(
            _set(), PoolSettings(accept_target=0.01, final_target=0.02), check_edge=False
        )
        loaded = PoolPolicy.load(policy.save(tmp_path / "pool_policy.json"))
        assert loaded == policy
        loaded.require_coupled(HASH)
        with pytest.raises(CouplingError):
            loaded.require_coupled("b" * 64)

    def test_gate_with_prior_is_not_loadable(self) -> None:
        with pytest.raises(ValueError):
            PoolPolicy(
                state_dict_sha256=HASH,
                temperature=1.0,
                w_out=0.05,
                accept_target=0.1,
                final_target=0.1,
                accept_at=0.9,
                final_at=0.5,
                sampling=Sampling(gate=0.5),
                config_hash="x",
            )
