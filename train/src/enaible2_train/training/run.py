"""One training run, configured with Hydra.

The first entry of `eval_sets` selects the best epoch; further entries get their own
pass after training. With `runtime.resume: auto` the same call continues from
`checkpoints/last.ckpt`. The outputs are listed in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import hydra
import pytorch_lightning as pl
from enaible2_core.artifacts import state_dict_sha256
from enaible2_core.modelspec import blob
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from enaible2_train.evaluation import class_report
from enaible2_train.evaluation.metrics import classification, confusion
from enaible2_train.training import evaluate, extend, progress_log, prototypes
from enaible2_train.training.config import RunConfig, from_dict
from enaible2_train.training.datamodule import (
    InstanceDataModule,
    Source,
    assert_shared_memory,
    eval_parts,
    evaluation_rows,
    preprocessing_for,
    read_rows,
    read_split,
    select_parts,
)
from enaible2_train.training.ema import WeightEMA, swapped
from enaible2_train.training.module import InstanceClassifier

logger = logging.getLogger(__name__)

CONF = Path(__file__).resolve().parents[3] / "conf"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

RESERVED = frozenset({"paths", "runtime", "eval_sets", "evaluate_on", "hydra"})
"""Keys of the composed configuration that are not part of `RunConfig`: where the files
are and how the machine is used."""

EMA_DIR = "ema"
EMA_SUFFIX = "-ema"
SELECTION_FINAL = "final"
"""`summary.json["selection"]` when no checkpoint was loaded: the weights at the end of `fit`."""


def code_commit() -> str:
    """The code state recorded in the prototypes (`ENAIBLE_CODE_COMMIT`)."""
    import os

    return os.environ.get("ENAIBLE_CODE_COMMIT", "").strip()


def sources_from(settings: DictConfig, config: RunConfig) -> Source:
    root = Path(str(settings.paths.datasets))
    annotations = settings.paths.get("annotations")
    return Source(
        instances=root / config.data.dataset / "instances.jsonl",
        split=root / "splits" / f"{config.data.split}.json",
        images=Path(str(settings.paths.images)),
        annotations=Path(str(annotations)) if annotations else None,
        parts=frozenset({"train"}),
    )


def eval_source(entry: evaluate.EvalSet, root: Path) -> Source:
    if entry.images is None:
        raise ValueError(f"evaluation set {entry.name!r} has no images directory")
    return Source(
        instances=entry.instances_path(root),
        split=entry.split_path(root),
        images=entry.images,
        annotations=entry.annotations,
        parts=eval_parts(entry.split_part),
    )


def eval_sets_from(settings: DictConfig) -> tuple[evaluate.EvalSet, ...]:
    block = settings.get("eval_sets")
    entries = OmegaConf.to_container(block, resolve=True) if block else []
    assert isinstance(entries, list)
    sets = evaluate.from_config([dict(entry) for entry in entries])
    if not sets:
        raise ValueError("eval_sets is empty; the first set is the validation set")
    check_evaluate_on(settings, sets[0])
    return sets


def check_evaluate_on(settings: DictConfig, first: evaluate.EvalSet) -> None:
    """`evaluate_on` may restate the validation set, which must be `eval_sets[0]`."""
    block = settings.get("evaluate_on")
    if not block:
        return
    given = OmegaConf.to_container(block, resolve=True)
    assert isinstance(given, dict)
    expected = {
        "dataset": first.dataset,
        "split": first.split,
        "split_part": first.split_part,
        "images": None if first.images is None else str(first.images),
        "annotations": None if first.annotations is None else str(first.annotations),
    }
    for raw, value in given.items():
        key = str(raw)
        if key not in expected:
            raise ValueError(f"evaluate_on.{key} is not a known key")
        if value is not None and str(value) != str(expected[key]):
            raise ValueError(
                f"evaluate_on.{key}={value!r} differs from eval_sets[0] ({first.name!r}: "
                f"{expected[key]!r}); the first evaluation set is the validation set"
            )


def class_order_of(config: RunConfig) -> tuple[int, ...] | None:
    """The column order from `data.class_ids`, or `None` for sorted classes."""
    if not config.data.class_ids:
        return None
    order = tuple(int(c) for c in config.data.class_ids)
    if len(set(order)) != len(order):
        raise ValueError(f"data.class_ids names classes twice: {list(order)}")
    return order


def assert_order_matches_corpus(order: tuple[int, ...], data: InstanceDataModule) -> None:
    """Every column needs training rows; corpus classes left out are reported."""
    trained = {int(row["class_id"]) for row in data.rows_of("train")}
    unused = sorted(set(order) - trained)
    if unused:
        raise ValueError(f"data.class_ids names {unused}, but the training rows have none of them")
    dropped = sorted(data.corpus_train_classes - set(order))
    if dropped:
        logger.warning(
            "data.class_ids leaves out the corpus classes %s; they are not trained", dropped
        )


def callbacks(config: RunConfig, output: Path) -> list[pl.Callback]:
    selected: list[pl.Callback] = [
        ModelCheckpoint(
            dirpath=str(output / "checkpoints"),
            monitor="val/macro_f1",
            mode="max",
            save_top_k=1,
            filename="best",
            save_last=False,
            enable_version_counter=False,
        ),
        ModelCheckpoint(
            dirpath=str(output / "checkpoints"),
            filename="last",
            monitor=None,
            save_top_k=1,
            every_n_epochs=1,
            enable_version_counter=False,
        ),
    ]
    if config.model.ema_decay is not None:
        selected.append(WeightEMA(config.model.ema_decay))
    if config.optim.early_stopping_patience:
        selected.append(
            EarlyStopping(
                monitor="val/macro_f1", mode="max", patience=config.optim.early_stopping_patience
            )
        )
    return selected


def _load_checkpoint(path: Path) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("not a Lightning checkpoint")
    return payload


def resume_checkpoint(settings: DictConfig, output: Path) -> Path | None:
    """What `fit` continues from: `runtime.resume` = `never`, `auto` or a path.

    `auto` takes `checkpoints/last.ckpt`. Lightning does not write it atomically, so an
    unreadable one is moved aside as `last.ckpt.broken` and the run starts over.
    """
    value = str(settings.get("runtime", {}).get("resume", "never") or "never")
    if value == "never":
        return None
    explicit = value != "auto"
    path = Path(value) if explicit else output / "checkpoints" / "last.ckpt"
    if not path.is_file():
        if explicit:
            raise FileNotFoundError(f"runtime.resume={value}: no such file")
        return None
    try:
        if "epoch" not in _load_checkpoint(path):
            raise ValueError("not a Lightning checkpoint")
    except Exception as error:
        if explicit:
            raise ValueError(f"runtime.resume={value} is unreadable: {error}") from error
        broken = path.with_name(path.name + ".broken")
        path.replace(broken)
        logger.warning(
            "%s is unreadable (%s), moved to %s; starting over", path, error, broken.name
        )
        return None
    return path


def restore_selection(model: InstanceClassifier, checkpoint: Path) -> str | None:
    """Load the best epoch's weights; returns `"best"`, `"last"` or `None`.

    An unreadable `best.ckpt` falls back to `last.ckpt`. If both are unreadable they are
    moved aside and the run fails.
    """
    if not checkpoint.is_file():
        logger.warning("no %s; evaluating the last epoch instead of the best", checkpoint.name)
        return None
    selection = "best"
    try:
        state = _load_checkpoint(checkpoint)["state_dict"]
    except Exception as error:
        last = checkpoint.with_name("last.ckpt")
        try:
            state = _load_checkpoint(last)["state_dict"]
        except Exception as second:
            for path in (checkpoint, last):
                if path.is_file():
                    path.replace(path.with_name(path.name + ".broken"))
            raise RuntimeError(
                f"{checkpoint.name} is unreadable ({error}) and so is {last.name} ({second}); "
                "both were moved aside, the next run trains anew"
            ) from second
        logger.warning(
            "%s is unreadable (%s); evaluating %s (last epoch)", checkpoint.name, error, last.name
        )
        selection = "last"
    if set(model.state_dict()) != set(state):
        raise RuntimeError(f"{checkpoint} does not match this model (different architecture?)")
    model.load_state_dict(state)
    return selection


def _predictions(model: InstanceClassifier) -> tuple[list[int], list[int]]:
    return [pair[0] for pair in model.predictions], [pair[1] for pair in model.predictions]


def set_metrics(
    truth: list[int], predicted: list[int], class_ids: tuple[int, ...]
) -> dict[str, float]:
    metrics = evaluate.instance_metrics(truth, predicted, class_ids)
    metrics |= evaluate.per_class(classification(truth, predicted, list(class_ids)))
    return metrics


def extra_set_predictions(
    entry: evaluate.EvalSet,
    model: InstanceClassifier,
    data: InstanceDataModule,
    root: Path,
    device: Any,
) -> class_report.SetPredictions:
    """A further evaluation set in its own pass, with the validation preprocessing."""
    import torch

    from enaible2_train.training.datamodule import InstanceDataset, _segmentations
    from enaible2_train.training.worker_memory import ForkSafeDataLoader

    source = eval_source(entry, root)
    assignment, key = read_split(source.split)
    rows = select_parts(read_rows(source.instances), assignment, key, source.parts)
    rows = evaluation_rows(rows, data.config.data.box_source)
    if not rows:
        raise ValueError(f"evaluation set {entry.name!r} has no rows in {entry.split_part!r}")
    known = set(data.class_ids)
    unseen = [row for row in rows if int(row["class_id"]) not in known]
    rows = [row for row in rows if int(row["class_id"]) in known]
    masks = None
    if data.eval_spec.crop_mode.needs_mask:
        if source.annotations is None:
            raise ValueError(f"evaluation set {entry.name!r} needs masks (annotations)")
        masks = _segmentations(source.annotations)
    dataset = InstanceDataset(
        rows,
        images=source.images,
        spec=data.eval_spec,
        preprocessing=data.preprocessing,
        class_ids=data.class_ids,
        masks=masks,
        seed=data.config.seed,
    )
    loader = ForkSafeDataLoader(
        dataset,
        batch_size=data.config.data.batch_size,
        shuffle=False,
        num_workers=data.config.data.evaluation_workers,
        pin_memory=torch.cuda.is_available(),
    )
    kept = list(model.predictions), list(model.scores)
    try:
        model.predict_over(loader, device)
        truth, predicted = _predictions(model)
    finally:
        model.predictions[:], model.scores[:] = kept
    return class_report.SetPredictions(
        truth=tuple(truth),
        predicted=tuple(predicted),
        unseen_classes=tuple(sorted({int(row["class_id"]) for row in unseen})),
        unseen_instances=len(unseen),
    )


def evaluation_metrics(
    model: InstanceClassifier,
    data: InstanceDataModule,
    sets: tuple[evaluate.EvalSet, ...],
    root: Path,
    device: Any,
) -> tuple[dict[str, float], dict[str, class_report.SetPredictions]]:
    """Metrics and predictions of every evaluation set."""
    by_set: dict[str, class_report.SetPredictions] = {}
    reported: dict[str, float] = {}
    truth, predicted = _predictions(model)
    first = sets[0]
    by_set[first.name] = class_report.SetPredictions(
        truth=tuple(truth),
        predicted=tuple(predicted),
        unseen_classes=data.unseen_classes,
        unseen_instances=data.unseen_instances,
    )
    for entry in sets[1:]:
        marked = time.monotonic()
        by_set[entry.name] = extra_set_predictions(entry, model, data, root, device)
        reported[f"{evaluate.PREFIX}/{entry.name}/seconds"] = time.monotonic() - marked
    for name, found in by_set.items():
        metrics = set_metrics(list(found.truth), list(found.predicted), data.class_ids)
        metrics["unseen_instances"] = float(found.unseen_instances)
        reported |= evaluate.prefixed(name, metrics)
    return reported, by_set


def write_records(model: InstanceClassifier, data: InstanceDataModule, output: Path) -> None:
    """Per-crop records of the validation set: `predictions.jsonl`, `logits.npy` (float32
    `[N, K]`, before softmax) and `evaluation.json`.
    """
    import numpy as np

    if not model.predictions or len(model.scores) != len(model.predictions):
        return
    rows = data.rows_of("dev")
    joinable = len(rows) == len(model.predictions)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for index, (true_id, predicted_id) in enumerate(model.predictions):
            entry: dict[str, Any] = {"index": index, "truth": true_id, "predicted": predicted_id}
            if joinable:
                row = rows[index]
                entry |= {
                    "annotation_id": int(row["annotation_id"]),
                    "capture_id": row.get("capture_id", ""),
                    "file_name": row.get("file_name", ""),
                }
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    matrix = np.asarray(model.scores, dtype=np.float32)
    np.save(output / "logits.npy", matrix)
    truth, predicted = _predictions(model)
    result = classification(truth, predicted, list(data.class_ids))
    (output / "evaluation.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "instances": len(truth),
                "class_ids": list(data.class_ids),
                "logits_shape": list(matrix.shape),
                "logits_dtype": "float32",
                "identity_joinable": joinable,
                "metrics": {
                    "accuracy": result.accuracy,
                    "balanced_accuracy": result.balanced_accuracy,
                    "balanced_accuracy_present": result.balanced_accuracy_present,
                    "macro_f1": result.macro_f1,
                    "classes_with_support": result.classes_with_support,
                },
                "unseen_classes": list(data.unseen_classes),
                "unseen_instances": data.unseen_instances,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def write_evaluation(
    model: InstanceClassifier,
    data: InstanceDataModule,
    output: Path,
    sets: Mapping[str, class_report.SetPredictions],
) -> None:
    """Confusion matrix, a readable summary and the class report of the validation set."""
    if not model.predictions:
        return
    truth, predicted = _predictions(model)
    class_ids = list(data.class_ids)
    matrix = confusion(truth, predicted, class_ids)
    result = classification(truth, predicted, class_ids)
    (output / "confusion.csv").write_text(matrix.to_csv() + "\n")

    table = class_report.job_table()
    names = {entry.class_id: entry for entry in (table.classes if table is not None else ())}

    def describe(class_id: int) -> str:
        entry = names.get(class_id)
        text = (entry.description or entry.part_number).strip() if entry else ""
        return f"{class_id} ({text[:52]})" if text else str(class_id)

    lines = [
        "# Evaluation",
        "",
        f"- Crops: {len(truth)}",
        f"- Classes in the model: {len(class_ids)}, with support: {result.classes_with_support}",
        f"- Accuracy: {result.accuracy:.4f}",
        f"- Balanced accuracy (all classes): {result.balanced_accuracy:.4f}",
        f"- Balanced accuracy (classes with support): {result.balanced_accuracy_present:.4f}",
        f"- Macro F1: {result.macro_f1:.4f}",
    ]
    if data.unseen_classes:
        lines += [
            "",
            f"Classes in the evaluation set without a column: {list(data.unseen_classes)} "
            f"({data.unseen_instances} crops left out).",
        ]
    lines += [
        "",
        "## Most frequent confusions",
        "",
        "| true | predicted | count | share |",
        "|---|---|---:|---:|",
        *(
            f"| {describe(t)} | {describe(p)} | {count} | {share:.1%} |"
            for t, p, count, share in matrix.pairs[:25]
        ),
        "",
        "## Per class",
        "",
        "| class | support | recall |",
        "|---:|---:|---:|",
    ]
    for class_id in class_ids:
        support = result.support.get(class_id, 0)
        rate = result.per_class_accuracy.get(class_id, 0.0)
        lines.append(
            f"| {class_id} | {support} | {rate:.3f} |" if support else f"| {class_id} | 0 | - |"
        )
    (output / "evaluation.md").write_text("\n".join(lines) + "\n")

    class_report.write(
        output / class_report.FILE_NAME,
        class_report.build(
            sets, class_ids, source={"kind": "training", "run": str(output)}, table=table
        ),
    )
    write_records(model, data, output)


def write_artefact(model: InstanceClassifier, output: Path, **extra: Any) -> Path:
    """The core blob under its canonical name, with the prototypes."""
    name = blob.canonical_name(model.spec, role="classifier")
    return blob.save(output / name, model.spec, model.deployable_state_dict(), **extra)


def evaluate_and_write(
    model: InstanceClassifier,
    data: InstanceDataModule,
    sets: tuple[evaluate.EvalSet, ...],
    root: Path,
    output: Path,
    device: Any,
    fit_prototypes: Callable[[], Any],
) -> dict[str, float]:
    output.mkdir(parents=True, exist_ok=True)
    reported, by_set = evaluation_metrics(model, data, sets, root, device)
    write_evaluation(model, data, output, by_set)
    write_artefact(model, output, prototypes=fit_prototypes())
    return reported


def ema_names(reported: Mapping[str, float]) -> dict[str, float]:
    """`eval/<set>/<metric>` to `eval/<set>-ema/<metric>`."""
    prefix = f"{evaluate.PREFIX}/"
    renamed = {}
    for name, value in reported.items():
        if name.startswith(prefix):
            set_name, metric = name[len(prefix) :].split("/", 1)
            renamed[f"{prefix}{set_name}{EMA_SUFFIX}/{metric}"] = float(value)
    return renamed


def train(settings: DictConfig) -> dict[str, Any]:
    """Compose, validate, train, evaluate and write. Returns the summary."""
    started = time.monotonic()
    payload = OmegaConf.to_container(settings, resolve=True)
    assert isinstance(payload, dict)
    config = from_dict({str(key): value for key, value in payload.items() if key not in RESERVED})
    pl.seed_everything(config.seed, workers=True)

    root = Path(str(settings.paths.datasets))
    sets = eval_sets_from(settings)
    assert_shared_memory(config)

    preprocessing = preprocessing_for(config, IMAGENET_MEAN, IMAGENET_STD)
    order = class_order_of(config)
    if config.extend.anchor and order is None:
        raise ValueError("extend.anchor needs data.class_ids: the columns must be named")
    data = InstanceDataModule(
        config,
        sources_from(settings, config),
        preprocessing,
        eval_source=eval_source(sets[0], root),
        class_ids=order,
    )
    data.prepare_data()
    data.setup()
    if order is not None:
        assert_order_matches_corpus(order, data)

    spec = config.to_model_spec(preprocessing, data.class_ids)
    model = InstanceClassifier(config, spec, pretrained=not config.extend.from_blob)
    if config.extend.from_blob:
        base_classes = extend.load_anchor_weights(
            model, config.extend.from_blob, class_ids=data.class_ids
        )
        logger.info(
            "starting from %s (%d classes)", Path(config.extend.from_blob).name, base_classes
        )

    output = Path(HydraConfig.get().runtime.output_dir)
    run_callbacks = callbacks(config, output)
    trainer = pl.Trainer(
        max_epochs=config.optim.epochs,
        accelerator=str(settings.runtime.accelerator),
        devices=settings.runtime.devices,
        strategy=str(settings.runtime.strategy),
        default_root_dir=str(output),
        deterministic=True,
        precision=config.optim.precision,
        accumulate_grad_batches=config.optim.accumulate_batches,
        gradient_clip_val=config.optim.gradient_clip,
        logger=False,
        enable_progress_bar=progress_log.interactive(),
        callbacks=[*run_callbacks, *progress_log.progress_callbacks()],
    )

    setup_seconds = time.monotonic() - started
    marked = time.monotonic()
    resume_from = resume_checkpoint(settings, output)
    if resume_from is not None:
        print(f"Resuming from {resume_from}", flush=True)
    trainer.fit(model, datamodule=data, ckpt_path=str(resume_from) if resume_from else None)
    fit_seconds = time.monotonic() - marked
    marked = time.monotonic()

    device = trainer.strategy.root_device
    selection = restore_selection(model, output / "checkpoints" / "best.ckpt")
    if selection is not None:
        model.predict_over(data.val_dataloader(), device)
    model.to(device)

    def fit_prototypes() -> Any:
        return prototypes.fit_from_loaders(
            model,
            data.prototype_dataloader(),
            data.val_dataloader(),
            head_prefix=f"model.{model.head_prefix}",
            input_color=spec.preprocessing.color,
            device=device,
            class_ids=data.class_ids,
            state_dict_sha256=state_dict_sha256(model.deployable_state_dict()),
            input_mode=config.crop.crop_mode.value,
            canvas=max(config.crop.canvas),
            code_commit=code_commit() or None,
        )

    reported = evaluate_and_write(model, data, sets, root, output, device, fit_prototypes)

    ema = next((c for c in run_callbacks if isinstance(c, WeightEMA)), None)
    ema_record: dict[str, Any] | None = None
    if ema is not None:
        # The averaged weights are evaluated like the raw ones, into `<run>/ema/`; the raw
        # predictions are put back afterwards.
        kept = list(model.predictions), list(model.scores)
        try:
            with swapped(model.model, ema.averaged_state()):
                model.predict_over(data.val_dataloader(), device)
                reported |= ema_names(
                    evaluate_and_write(
                        model, data, sets, root, output / EMA_DIR, device, fit_prototypes
                    )
                )
            ema_record = {"decay": ema.decay, "updates": ema.updates, "dir": EMA_DIR}
        except Exception as problem:
            logger.warning("EMA evaluation failed: %r", problem)
            ema_record = {"decay": ema.decay, "updates": ema.updates, "error": repr(problem)}
        finally:
            model.predictions[:], model.scores[:] = kept

    epochs = model.epoch_seconds
    summary = {
        "class_ids": list(data.class_ids),
        "extend": config.extend.model_dump(mode="json"),
        "ema": ema_record,
        "selection": selection or SELECTION_FINAL,
        "timing": {
            "setup_seconds": round(setup_seconds, 2),
            "fit_seconds": round(fit_seconds, 2),
            "eval_seconds": round(time.monotonic() - marked, 2),
            "total_seconds": round(time.monotonic() - started, 2),
            "epoch_seconds": [round(v, 2) for v in epochs],
        },
        "artefact": str(output / blob.canonical_name(spec, role="classifier")),
        "metrics": {
            **{name: float(value) for name, value in trainer.callback_metrics.items()},
            **reported,
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n"
    )
    return summary


@hydra.main(version_base=None, config_path=str(CONF), config_name="config")
def main(settings: DictConfig) -> None:
    train(settings)


if __name__ == "__main__":
    main()
