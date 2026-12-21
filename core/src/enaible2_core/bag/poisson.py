"""Poisson-multinomial law over class counts.

Every instance has its own class posterior, so the exact probability of a count vector comes
from a DP over the box of reachable counts (`prod(c_j + 1)` cells). The state is rescaled
after every instance to avoid underflow.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Matrix = npt.NDArray[np.float64]
Counts = tuple[int, ...]


def largest_box(instances: int, classes: int) -> int:
    """The most DP states (`prod(c_j + 1)`) any count vector of `instances` parts can need."""
    each, rest = divmod(instances, classes)
    return int((each + 2) ** rest * (each + 1) ** (classes - rest))


def prob_exact_counts(probabilities: Matrix, counts: Counts) -> float:
    """Exact `Pr(N = counts)`. Raises if the counts do not add up to the number of instances."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    target = tuple(int(value) for value in counts)
    instances, classes = matrix.shape
    if sum(target) != instances:
        raise ValueError(f"counts sum to {sum(target)} but there are {instances} instances")
    if classes != len(target):
        raise ValueError(f"{classes} columns but {len(target)} counts")

    state = np.zeros(tuple(value + 1 for value in target))
    state[(0,) * classes] = 1.0
    log_scale = 0.0

    # Adding one instance to class j shifts the state array by one along axis j.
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
        total = state.sum()
        if total == 0.0:
            return 0.0
        state /= total
        log_scale += float(np.log(total))

    value = state[target]
    return float(np.exp(np.log(value) + log_scale)) if value > 0.0 else 0.0


def _sample_occupancies(
    matrix: Matrix,
    *,
    generator: np.random.Generator,
    n_samples: int,
) -> npt.NDArray[np.int64]:
    """Draw the class of every instance `n_samples` times; returns the count vectors."""
    instances, classes = matrix.shape

    # One flat searchsorted over all rows at once: each row gets its own slot of the
    # threshold array, which is far faster than sampling row by row.
    cumulative = np.cumsum(matrix, axis=1)
    cumulative[:, -1] = 1.0
    offset = np.arange(instances)
    thresholds = (cumulative + offset[:, None]).ravel()
    draws = generator.random((n_samples, instances)) + offset[None, :]

    positions = np.searchsorted(thresholds, draws.ravel(), side="right").reshape(
        n_samples, instances
    )
    drawn = positions - offset[None, :] * classes
    np.clip(drawn, 0, classes - 1, out=drawn)

    flat = (np.arange(n_samples)[:, None] * classes + drawn).ravel()
    counts = np.bincount(flat, minlength=n_samples * classes).reshape(n_samples, classes)
    return counts.astype(np.int64, copy=False)


def sample_top_candidates(
    probabilities: Matrix,
    *,
    generator: np.random.Generator,
    n_samples: int = 200_000,
    top_k: int = 20,
) -> list[tuple[Counts, float]]:
    """The most frequent occupancies by Monte-Carlo, with their sampled frequency."""
    matrix = np.asarray(probabilities, dtype=np.float64)
    instances, classes = matrix.shape
    occupancies = _sample_occupancies(matrix, generator=generator, n_samples=n_samples)

    dimensions = (instances + 1,) * classes
    if (instances + 1) ** classes <= np.iinfo(np.int64).max:
        codes = np.ravel_multi_index(occupancies.T, dimensions)
        unique_codes, frequency = np.unique(codes, return_counts=True)
        order = np.argsort(frequency)[::-1][:top_k]
        vectors = np.array(np.unravel_index(unique_codes[order], dimensions)).T
        return [
            (tuple(int(x) for x in vectors[row]), int(frequency[order[row]]) / n_samples)
            for row in range(len(order))
        ]

    unique, frequency = np.unique(occupancies, axis=0, return_counts=True)
    order = np.argsort(frequency)[::-1][:top_k]
    return [
        (tuple(int(x) for x in unique[index]), int(frequency[index]) / n_samples) for index in order
    ]
