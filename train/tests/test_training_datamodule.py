from __future__ import annotations

from pathlib import Path

import pytest
import torch

from enaible2_train.training.config import RunConfig
from enaible2_train.training.datamodule import (
    InstanceDataModule,
    Source,
    assert_shared_memory,
    by_box_source,
    eval_parts,
    preprocessing_for,
    subsample,
)
from tests.helpers import corpus, instance_rows

CONFIG = RunConfig.model_validate(
    {
        "data": {"box_source": "sam3", "batch_size": 4, "num_workers": 0},
        "crop": {"canvas": (32, 32), "reference": (64, 64), "scaling": "global"},
        "model": {"arch": "resnet18", "init": "scratch", "weights_tag": None},
    }
)


def module(tmp_path: Path, class_ids: tuple[int, ...] | None = None) -> InstanceDataModule:
    data = corpus(tmp_path)
    data_module = InstanceDataModule(
        CONFIG,
        Source(
            instances=data["train"] / "instances.jsonl",
            split=data["train_split"].with_suffix(".json"),
            images=data["images"],
        ),
        preprocessing_for(CONFIG, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)),
        eval_source=Source(
            instances=data["cal"] / "instances.jsonl",
            split=data["cal_split"].with_suffix(".json"),
            images=data["images"],
            parts=frozenset({"train"}),
        ),
        class_ids=class_ids,
    )
    data_module.setup()
    return data_module


def test_the_columns_follow_the_given_order(tmp_path: Path) -> None:
    data = module(tmp_path, class_ids=(2, 0, 1))
    assert data.class_ids == (2, 0, 1)
    images, labels = next(iter(data.val_dataloader()))
    assert images.shape == (4, 3, 32, 32) and images.dtype == torch.float32
    assert labels.max() < 3


def test_without_an_order_the_columns_are_the_sorted_training_classes(tmp_path: Path) -> None:
    assert module(tmp_path).class_ids == (0, 1, 2)


def test_validation_rows_of_a_class_without_a_column_are_counted(tmp_path: Path) -> None:
    data = module(tmp_path, class_ids=(0, 1))
    assert data.unseen_classes == (2,)
    assert data.unseen_instances > 0
    assert {int(row["class_id"]) for row in data.rows_of("dev")} == {0, 1}
    assert data.corpus_train_classes == {0, 1, 2}


def test_only_the_sam3_rows_are_trained_on(tmp_path: Path) -> None:
    data = module(tmp_path)
    assert {row["box_source"] for row in data.rows_of("train")} == {"sam3"}


def test_a_box_source_on_a_corpus_without_the_column_is_an_error() -> None:
    rows = [{k: v for k, v in row.items() if k != "box_source"} for row in instance_rows(2)]
    assert by_box_source(rows, "any") == rows
    with pytest.raises(ValueError, match="no row carries"):
        by_box_source(rows, "sam3")


def test_split_parts_are_checked() -> None:
    assert eval_parts("train, dev") == frozenset({"train", "dev"})
    with pytest.raises(ValueError):
        eval_parts("holdout")


def test_a_subsample_is_grouped_by_capture() -> None:
    rows = instance_rows(40)
    half = subsample(rows, 0.5, seed=1)
    kept = {row["capture_id"] for row in half}
    assert all(row in half for row in rows if row["capture_id"] in kept)
    assert abs(len(half) / len(rows) - 0.5) <= 0.03


def test_too_little_shared_memory_fails_before_training() -> None:
    config = RunConfig.model_validate({"data": {"num_workers": 16, "batch_size": 64}})
    with pytest.raises(ValueError, match="/dev/shm"):
        assert_shared_memory(config, available=1_000_000)
    assert_shared_memory(config, available=10**12)
