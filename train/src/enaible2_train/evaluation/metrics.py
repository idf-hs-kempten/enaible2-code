"""Crop-level classification metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torchmetrics.functional.classification import (
    multiclass_accuracy,
    multiclass_f1_score,
)


@dataclass(frozen=True)
class ClassificationResult:
    """Point estimates with the support each per-class number rests on."""

    balanced_accuracy: float
    """`torchmetrics` macro recall over the declared class set.

    A class with neither a true nor a predicted sample is excluded from the average, but
    a class without true samples that still received predictions counts as 0. That
    double-penalises a wrong prediction on a set that covers only part of the classes,
    hence `balanced_accuracy_present`.
    """
    balanced_accuracy_present: float
    """Macro recall over the classes the set actually contains. Not comparable across
    sets with different class coverage."""
    macro_f1: float
    accuracy: float
    per_class_accuracy: dict[int, float]
    support: dict[int, int]
    class_ids: tuple[int, ...]

    @property
    def classes_with_support(self) -> int:
        return sum(1 for count in self.support.values() if count > 0)


def classification(
    truth: Sequence[int], predicted: Sequence[int], class_ids: Sequence[int]
) -> ClassificationResult:
    """Point estimates over an explicit class set, so macro averages do not depend on which
    classes a set happens to contain.
    """
    order = {class_id: index for index, class_id in enumerate(class_ids)}
    unknown = {value for value in (*truth, *predicted)} - set(order)
    if unknown:
        raise KeyError(f"classes {sorted(unknown)} are not in the declared class set")

    target = torch.tensor([order[value] for value in truth], dtype=torch.long)
    prediction = torch.tensor([order[value] for value in predicted], dtype=torch.long)
    count = len(class_ids)

    per_class = multiclass_accuracy(prediction, target, num_classes=count, average="none")
    support = {class_id: int((target == index).sum()) for class_id, index in order.items()}
    present = [
        float(per_class[index]) for class_id, index in order.items() if support[class_id] > 0
    ]
    return ClassificationResult(
        balanced_accuracy=float(
            multiclass_accuracy(prediction, target, num_classes=count, average="macro")
        ),
        balanced_accuracy_present=float(np.mean(present)) if present else 0.0,
        macro_f1=float(multiclass_f1_score(prediction, target, num_classes=count, average="macro")),
        accuracy=float(multiclass_accuracy(prediction, target, num_classes=count, average="micro")),
        per_class_accuracy={class_id: float(per_class[index]) for class_id, index in order.items()},
        support=support,
        class_ids=tuple(class_ids),
    )


@dataclass(frozen=True)
class Confusion:
    """The full matrix plus the confusions ranked by count."""

    matrix: npt.NDArray[np.int64]
    """`[C, C]` counts, rows are the true class, columns the predicted one."""
    class_ids: tuple[int, ...]
    pairs: tuple[tuple[int, int, int, float], ...]
    """(true, predicted, count, share of the true class), descending."""
    support: dict[int, int]

    def to_csv(self) -> str:
        header = "true\\predicted," + ",".join(str(c) for c in self.class_ids)
        rows = [header]
        for index, class_id in enumerate(self.class_ids):
            rows.append(str(class_id) + "," + ",".join(str(int(v)) for v in self.matrix[index]))
        return "\n".join(rows)


def confusion(
    truth: Sequence[int], predicted: Sequence[int], class_ids: Sequence[int]
) -> Confusion:
    """Confusion matrix over a declared class set, with the confusions ranked."""
    ids = tuple(int(c) for c in class_ids)
    index_of = {class_id: index for index, class_id in enumerate(ids)}
    matrix = np.zeros((len(ids), len(ids)), dtype=np.int64)
    for true_id, predicted_id in zip(truth, predicted, strict=True):
        if true_id in index_of and predicted_id in index_of:
            matrix[index_of[int(true_id)], index_of[int(predicted_id)]] += 1

    support = {class_id: int(matrix[index].sum()) for index, class_id in enumerate(ids)}
    pairs = []
    for row, true_id in enumerate(ids):
        total = support[true_id]
        if not total:
            continue
        for column, predicted_id in enumerate(ids):
            if row == column or not matrix[row, column]:
                continue
            count = int(matrix[row, column])
            pairs.append((true_id, predicted_id, count, count / total))
    pairs.sort(key=lambda entry: (-entry[2], -entry[3]))
    return Confusion(matrix=matrix, class_ids=ids, pairs=tuple(pairs), support=support)
