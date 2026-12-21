"""Evaluation sets of a run and their metrics, reported as `eval/<set>/<metric>`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enaible2_train.evaluation.metrics import ClassificationResult, classification

PREFIX = "eval"
PER_CLASS = "per_class"


@dataclass(frozen=True)
class EvalSet:
    """One set of labelled crops: an instance index, a split file and the images."""

    name: str
    dataset: str
    """Directory holding `instances.jsonl`, relative to `paths.datasets` or absolute."""
    split: str
    """Split file `splits/<split>.json`, relative to `paths.datasets` or absolute."""
    split_part: str = "dev"
    """One or more parts of the split, e.g. `dev` or `train,dev`."""
    images: Path | None = None
    annotations: Path | None = None
    """COCO file with the masks; only needed for crop modes that use them."""
    kind: str = "instances"
    """Only labelled crops (`instances`) are supported."""
    version: str = "v1"
    """Recorded with the set; not checked against the files."""

    def __post_init__(self) -> None:
        if not self.name or "/" in self.name:
            raise ValueError(f"eval set name {self.name!r} must be non-empty and hold no '/'")
        if self.kind != "instances":
            raise ValueError(f"eval set {self.name!r}: kind {self.kind!r} is not supported")

    def instances_path(self, root: Path) -> Path:
        return root / self.dataset / "instances.jsonl"

    def split_path(self, root: Path) -> Path:
        return root / "splits" / f"{self.split}.json"


def from_config(entries: Sequence[Mapping[str, Any]]) -> tuple[EvalSet, ...]:
    """The validated `eval_sets:` block of a composed configuration."""
    sets = []
    for entry in entries:
        fields = dict(entry)
        for key in ("images", "annotations"):
            if fields.get(key) is not None:
                fields[key] = Path(str(fields[key]))
        sets.append(EvalSet(**fields))
    names = [entry.name for entry in sets]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"two evaluation sets share the name(s) {duplicates}")
    return tuple(sets)


def prefixed(name: str, metrics: Mapping[str, float]) -> dict[str, float]:
    """`{metric: value}` to `{eval/<name>/<metric>: value}`."""
    return {f"{PREFIX}/{name}/{metric}": float(value) for metric, value in metrics.items()}


def instance_metrics(
    truth: Sequence[int], predicted: Sequence[int], class_ids: Sequence[int]
) -> dict[str, float]:
    """Crop-level metrics over the model's class set.

    `balanced_accuracy_present` averages only over classes the set contains.
    """
    result = classification(truth, predicted, class_ids)
    return {
        "accuracy": result.accuracy,
        "balanced_accuracy": result.balanced_accuracy,
        "balanced_accuracy_present": result.balanced_accuracy_present,
        "macro_f1": result.macro_f1,
        "classes_with_support": float(result.classes_with_support),
        "instances": float(len(truth)),
    }


def per_class(result: ClassificationResult) -> dict[str, float]:
    """Recall per class, for the classes the set contains."""
    return {
        f"{PER_CLASS}/{class_id}/recall": float(result.per_class_accuracy.get(class_id, 0.0))
        for class_id in result.class_ids
        if result.support.get(class_id, 0) > 0
    }
