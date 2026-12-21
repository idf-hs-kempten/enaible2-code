"""Temperature scaling in numpy, without torch, so the station can refit the pool.

Newton on the inverse temperature `b = 1/T` with a bisection bracket, in float64. The NLL is
convex in `b`, so the fit is fast and deterministic.
"""

from __future__ import annotations

import numpy as np

TEMPERATURE_BOUNDS = (1e-2, 1e2)
"""Where the search stops; a fit ending on a bound means the data wanted more."""


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Row-wise softmax of `logits / temperature`, in float64."""
    if temperature <= 0.0:
        raise ValueError(f"temperature {temperature} must be positive")
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    result: np.ndarray = exp / exp.sum(axis=1, keepdims=True)
    return result


def _gradient_and_curvature(z: np.ndarray, z_true: np.ndarray, b: float) -> tuple[float, float]:
    p = softmax(b * z)
    mean = (p * z).sum(axis=1)
    variance = (p * z * z).sum(axis=1) - mean * mean
    return float((mean - z_true).mean()), float(np.clip(variance, 0.0, None).mean())


def fit_temperature(
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    steps: int = 100,
    tolerance: float = 1e-10,
) -> tuple[float, bool]:
    """Fit `T` by minimising the NLL; returns `(temperature, ended_on_a_bound)`."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets).astype(np.int64)
    if z.ndim != 2:
        raise ValueError(f"expected a logit matrix, got shape {z.shape}")
    if len(z) != len(y) or len(z) == 0:
        raise ValueError(f"{len(z)} logits for {len(y)} targets")
    if not np.isfinite(z).all():
        raise ValueError("logits contain NaN or infinity")
    if int(y.min()) < 0 or int(y.max()) >= z.shape[1]:
        raise ValueError(f"targets must be column indices in [0, {z.shape[1]})")
    z_true = z[np.arange(len(z)), y]

    t_low, t_high = TEMPERATURE_BOUNDS
    low, high = 1.0 / t_high, 1.0 / t_low
    at_bound = False
    b = 1.0
    start = _gradient_and_curvature(z, z_true, b)[0]
    if abs(start) <= tolerance:
        pass
    elif start > 0.0 and _gradient_and_curvature(z, z_true, low)[0] >= 0.0:
        b, at_bound = low, True
    elif start < 0.0 and _gradient_and_curvature(z, z_true, high)[0] <= 0.0:
        b, at_bound = high, True
    else:
        for _ in range(steps):
            grad, curvature = _gradient_and_curvature(z, z_true, b)
            if abs(grad) <= tolerance:
                break
            if grad > 0.0:
                high = b
            else:
                low = b
            step = b - grad / curvature if curvature > 0.0 else float("nan")
            b = step if low < step < high else 0.5 * (low + high)
            if high - low <= tolerance * b:
                break
    return 1.0 / b, at_bound
