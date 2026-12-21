"""Class report: recall per class and the most frequent confusions.

Written by `training.run` and, for any blob, by this module's command line, so the
candidate and the active model can be compared in one format. The schema is in
docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
TOP_CONFUSIONS = 25
FILE_NAME = "class_report.json"
JOB_CLASSES = "classes.json"
"""The job's class table in the job directory (`$STATION_JOB_DIR`)."""


@dataclass(frozen=True)
class SetPredictions:
    truth: tuple[int, ...]
    predicted: tuple[int, ...]
    unseen_classes: tuple[int, ...] = ()
    unseen_instances: int = 0

    def __post_init__(self) -> None:
        if len(self.truth) != len(self.predicted):
            raise ValueError(f"{len(self.truth)} labels for {len(self.predicted)} predictions")


def set_report(predictions: SetPredictions, class_ids: Sequence[int]) -> dict[str, Any]:
    """One set: recall and support per class, and the most frequent confusions."""
    from enaible2_train.evaluation.metrics import classification, confusion

    per_class: dict[str, dict[str, float | int]] = {}
    confusions: list[dict[str, float | int]] = []
    if predictions.truth:
        result = classification(predictions.truth, predictions.predicted, class_ids)
        per_class = {
            str(class_id): {
                "recall": float(result.per_class_accuracy.get(class_id, 0.0)),
                "support": int(result.support[class_id]),
            }
            for class_id in class_ids
            if result.support.get(class_id, 0) > 0
        }
        matrix = confusion(predictions.truth, predictions.predicted, class_ids)
        confusions = [
            {"true_id": true_id, "pred_id": pred_id, "count": count, "share": round(share, 6)}
            for true_id, pred_id, count, share in matrix.pairs[:TOP_CONFUSIONS]
        ]
    return {
        "instances": len(predictions.truth),
        "unseen_classes": sorted(int(c) for c in predictions.unseen_classes),
        "unseen_instances": int(predictions.unseen_instances),
        "per_class": per_class,
        "confusions": confusions,
    }


def build(
    sets: Mapping[str, SetPredictions],
    class_ids: Sequence[int],
    *,
    source: Mapping[str, Any],
    table: Any = None,
) -> dict[str, Any]:
    """The report over all sets."""
    ids = [int(c) for c in class_ids]
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source": dict(source),
        "class_ids": ids,
        "sets": {name: set_report(entry, ids) for name, entry in sets.items()},
    }
    if table is not None:
        known = {*ids, *(c for entry in sets.values() for c in entry.unseen_classes)}
        report["classes"] = {
            str(entry.class_id): {
                "part_number": entry.part_number,
                "description": entry.description,
            }
            for entry in table.classes
            if entry.class_id in known
        }
    return report


def write(path: Path, report: Mapping[str, Any]) -> Path:
    from enaible2_train.data import atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    return atomic.write_text(path, json.dumps(report, indent=2, ensure_ascii=False) + "\n")


def load_table(path: Path | None) -> Any:
    """The `ClassTable` from `classes.json`, or `None` if it is missing or broken."""
    if path is None or not path.is_file():
        return None
    from enaible2_core.bundle import ClassTable

    try:
        return ClassTable.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError as error:
        print(f"WARNING: {path} is not a class table ({error}); names are missing", flush=True)
        return None


def job_table() -> Any:
    """The class table of the station job, if this run belongs to one."""
    job = os.environ.get("STATION_JOB_DIR")
    return load_table(Path(job) / JOB_CLASSES) if job else None


@dataclass
class EvalSpec:
    """One `--eval NAME` set and the options after it."""

    name: str
    instances: Path | None = None
    images_root: Path | None = None
    split: Path | None = None
    split_part: str = "dev"
    box_source: str = "any"
    annotations: Path | None = None


def eval_rows(entry: EvalSpec) -> list[dict[str, Any]]:
    """Rows of a set, selected as in the training evaluation."""
    from enaible2_train.training.datamodule import (
        by_box_source,
        eval_parts,
        read_rows,
        read_split,
        select_parts,
    )

    if entry.instances is None or entry.images_root is None:
        raise ValueError(f"set {entry.name!r}: --instances and --images-root are required")
    rows = read_rows(entry.instances)
    if entry.split is not None:
        assignment, key = read_split(entry.split)
        rows = select_parts(rows, assignment, key, eval_parts(entry.split_part))
    rows = by_box_source(rows, entry.box_source)
    if not rows:
        raise ValueError(f"set {entry.name!r}: no row in part {entry.split_part!r}")
    return rows


def blob_predictions(
    blob_path: Path,
    entries: Sequence[EvalSpec],
    *,
    device: str,
    batch_size: int,
    workers: int,
    precision: str,
    box_transform: str,
    reference: tuple[int, int],
) -> tuple[dict[str, SetPredictions], Any, str]:
    """Predictions of the blob per set; rows of a class without a column count as unseen."""
    import numpy as np

    from enaible2_train.bag import synth_logits

    loaded = synth_logits.load_model(blob_path)
    spec, _model, digest = loaded
    columns = [int(c) for c in spec.class_ids]
    known = set(columns)
    out: dict[str, SetPredictions] = {}
    for entry in entries:
        rows = eval_rows(entry)
        unseen = [row for row in rows if int(row["class_id"]) not in known]
        rows = [row for row in rows if int(row["class_id"]) in known]
        print(
            f"{entry.name}: {len(rows)} crops, {len(unseen)} without a column in the model",
            flush=True,
        )
        truth: tuple[int, ...] = ()
        predicted: tuple[int, ...] = ()
        if rows:
            logits, truth_columns, _meta = synth_logits.compute_logits(
                blob_path,
                rows,
                images_root=entry.images_root,  # type: ignore[arg-type]
                device=device,
                batch_size=batch_size,
                workers=workers,
                precision=precision,
                box_transform=box_transform,
                reference=reference,
                annotations=entry.annotations,
                progress=True,
                loaded=loaded,
            )
            truth = tuple(columns[int(i)] for i in truth_columns)
            predicted = tuple(columns[int(i)] for i in np.asarray(logits).argmax(axis=1))
        out[entry.name] = SetPredictions(
            truth=truth,
            predicted=predicted,
            unseen_classes=tuple(sorted({int(r["class_id"]) for r in unseen})),
            unseen_instances=len(unseen),
        )
    return out, spec, digest


class _NewSet(argparse.Action):
    def __call__(self, parser: Any, namespace: Any, values: Any, option_string: Any = None) -> None:
        sets = getattr(namespace, "sets", None) or []
        sets.append(EvalSpec(name=str(values)))
        namespace.sets = sets


class _SetField(argparse.Action):
    def __call__(self, parser: Any, namespace: Any, values: Any, option_string: Any = None) -> None:
        sets = getattr(namespace, "sets", None)
        if not sets:
            parser.error(f"{option_string} comes before the first --eval")
            return
        setattr(sets[-1], self.dest, values)


def main(argv: list[str] | None = None) -> int:
    from enaible2_train.bag.synth_logits import DEFAULT_REFERENCE, PRECISIONS, _pair

    parser = argparse.ArgumentParser(
        prog="python -m enaible2_train.evaluation.class_report",
        description=__doc__.split("\n", 1)[0],
    )
    parser.add_argument("--blob", type=Path, required=True, help="core blob, e.g. classifier.pt")
    parser.add_argument("--out", type=Path, required=True, help="output, e.g. class_report.json")
    parser.add_argument("--classes", type=Path, default=None, help="classes.json (display names)")
    parser.add_argument(
        "--eval", dest="sets", action=_NewSet, metavar="NAME", help="start a new set"
    )
    parser.add_argument("--instances", type=Path, action=_SetField, help="instances.jsonl")
    parser.add_argument("--images-root", dest="images_root", type=Path, action=_SetField)
    parser.add_argument(
        "--split", type=Path, action=_SetField, help="split file; without it every row counts"
    )
    parser.add_argument(
        "--split-part", dest="split_part", action=_SetField, help="e.g. dev or train,dev"
    )
    parser.add_argument(
        "--box-source", dest="box_source", action=_SetField, help="any, truth or sam3"
    )
    parser.add_argument("--annotations", type=Path, action=_SetField, help="COCO masks")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:1 or cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument("--box-transform", choices=("identity", "dilate"), default="identity")
    parser.add_argument("--reference", type=_pair, default=DEFAULT_REFERENCE)
    args = parser.parse_args(argv)
    entries: list[EvalSpec] = list(args.sets or [])
    if not entries:
        parser.error("at least one --eval NAME is required")
    names = [entry.name for entry in entries]
    if len(set(names)) != len(names):
        parser.error(f"a set is named twice: {names}")

    try:
        sets, spec, digest = blob_predictions(
            args.blob,
            entries,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            precision=args.precision,
            box_transform=args.box_transform,
            reference=args.reference,
        )
        report = build(
            sets,
            spec.class_ids,
            source={
                "kind": "blob",
                "blob": str(args.blob),
                "state_dict_sha256": digest,
                "arch": spec.arch,
            },
            table=load_table(args.classes),
        )
        write(args.out, report)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for name, entry in report["sets"].items():
        print(
            f"{name}: {entry['instances']} crops, {len(entry['per_class'])} classes with "
            f"support, {len(entry['confusions'])} confusions",
            flush=True,
        )
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
