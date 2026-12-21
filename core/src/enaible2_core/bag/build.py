"""The DP matrix: one column per BOM class plus one foreign column for everything else."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from enaible2_core.bag.poisson import Counts, Matrix
from enaible2_core.contracts.bag import BOM, BagObservation

DEFAULT_FLOOR = 1e-6
"""Probability given to a BOM class the model cannot produce. Not zero: a zero column
makes every occupancy containing that class impossible, so a bag missing an unknown
part would score the same as a perfect one."""


@dataclass(frozen=True)
class BagMatrix:
    """The Poisson inputs for one observation, plus what the caller must know about them."""

    probabilities: Matrix
    """`(instances, len(bom) + 1)`, rows sum to 1. The last column is foreign mass."""
    target: Counts
    """The BOM counts, followed by 0 for the foreign column."""
    class_ids: tuple[int, ...]
    reachable: bool
    """Whether the instance count can produce the target. `False` means the
    photograph shows the wrong number of parts."""
    n_instances: int
    floor: float


def build(observation: BagObservation, bom: BOM, *, floor: float = DEFAULT_FLOOR) -> BagMatrix:
    """Project every instance's posterior onto the BOM classes and the foreign column.

    Raises if the BOM names a class the model does not know.
    """
    class_ids = bom.class_ids
    instances = observation.instances
    known: tuple[int, ...] = instances[0].class_ids if instances else ()
    unknown = [class_id for class_id in class_ids if class_id not in known]
    if instances and unknown:
        raise KeyError(
            f"the bill of materials names classes {unknown}, which this model does not "
            "produce; a missing part would silently pass"
        )

    matrix = np.full((len(instances), len(class_ids) + 1), floor, dtype=np.float64)
    for row, instance in enumerate(instances):
        for column, class_id in enumerate(class_ids):
            matrix[row, column] = instance.prob_of(class_id)
        matrix[row, -1] = max(0.0, 1.0 - float(matrix[row, : len(class_ids)].sum()))

    totals = matrix.sum(axis=1, keepdims=True)
    totals[totals == 0.0] = 1.0
    matrix /= totals

    target = (*(bom.quantity_of(class_id) for class_id in class_ids), 0)
    return BagMatrix(
        probabilities=matrix,
        target=target,
        class_ids=class_ids,
        reachable=len(instances) == bom.total,
        n_instances=len(instances),
        floor=floor,
    )
