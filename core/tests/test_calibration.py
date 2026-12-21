from __future__ import annotations

import numpy as np
import pytest

from enaible2_core.calibration import fit_temperature, softmax


def _nll(z: np.ndarray, y: np.ndarray, t: float) -> float:
    p = softmax(z, t)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def test_the_fit_is_the_minimum_of_the_nll() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, size=2000)
    z = rng.normal(size=(2000, 5))
    z[np.arange(2000), y] += 2.0
    z *= 2.5  # overconfident: the optimum lies above 1
    t, at_bound = fit_temperature(z, y)
    assert not at_bound and t > 1.0
    for other in (t * 0.97, t * 1.03):
        assert _nll(z, y, t) <= _nll(z, y, other)


def test_separable_data_ends_on_the_bound() -> None:
    z = np.array([[10.0, 0.0], [0.0, 10.0]])
    _t, at_bound = fit_temperature(z, np.array([0, 1]))
    assert at_bound


@pytest.mark.parametrize(
    ("z", "y"),
    [
        (np.zeros(3), np.zeros(3, dtype=int)),
        (np.zeros((2, 2)), np.array([0, 2])),
        (np.array([[np.nan, 0.0]]), np.array([0])),
    ],
)
def test_malformed_input_is_refused(z: np.ndarray, y: np.ndarray) -> None:
    with pytest.raises(ValueError):
        fit_temperature(z, y)
