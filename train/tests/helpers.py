"""Tiny synthetic data and models shared by the training tests: no files from outside."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

CLASSES = (0, 1, 2)
SIZE = 96
"""Image side in pixels."""

TINY = (
    "model.arch=resnet18",
    "model.init=scratch",
    "model.weights_tag=null",
    "model.stochastic_depth_prob=null",
    "model.input_color=rgb",
    "crop.canvas=[32,32]",
    "crop.reference=[64,64]",
    "optim.precision=32-true",
    "optim.warmup_epochs=0",
    "data.batch_size=4",
    "data.num_workers=0",
    "runtime.accelerator=cpu",
)
"""Overrides that make the station recipe small enough for a CPU test."""


def instance_rows(images: int, classes: tuple[int, ...] = CLASSES) -> list[dict[str, Any]]:
    """Three parts per image, each with a truth and a SAM3 row; colour encodes the class."""
    rows: list[dict[str, Any]] = []
    for image in range(images):
        for part in range(3):
            class_id = classes[(image + part) % len(classes)]
            for source_index, source in enumerate(("truth", "sam3")):
                rows.append(
                    {
                        "annotation_id": image * 100 + part * 10 + source_index,
                        "capture_id": f"scene_{image:04d}",
                        "file_name": f"scene_{image:04d}.png",
                        "bbox": [8.0 + part * 28.0, 30.0, 20.0, 20.0],
                        "class_id": class_id,
                        "box_source": source,
                    }
                )
    return rows


def tiny_images(root: Path, rows: list[dict[str, Any]]) -> None:
    """One image per file name; each part is a square in a class-specific colour."""
    root.mkdir(parents=True, exist_ok=True)
    by_file: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_file.setdefault(str(row["file_name"]), []).append(row)
    for name, parts in by_file.items():
        pixels = np.full((SIZE, SIZE, 3), 40, np.uint8)
        for row in parts:
            x, y, w, h = (int(v) for v in row["bbox"])
            colour = (
                80 * (int(row["class_id"]) % 3) + 60,
                200,
                255 - 70 * (int(row["class_id"]) % 3),
            )
            pixels[y : y + h, x : x + w] = colour
        Image.fromarray(pixels).save(root / name)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def write_split(path: Path, rows: list[dict[str, Any]], part_of: Any) -> Path:
    """A split file assigning every capture to `part_of(index)`."""
    captures = sorted({str(row["capture_id"]) for row in rows})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "grouping_key": "capture_id",
                "split_hash": "test",
                "assignment": {c: part_of(i) for i, c in enumerate(captures)},
            }
        ),
        encoding="utf-8",
    )
    return path


def corpus(root: Path, images: int = 12, classes: tuple[int, ...] = CLASSES) -> dict[str, Path]:
    """A corpus version like the station writes it: train and cal index, splits, images."""
    train = instance_rows(images, classes)
    cal = [
        dict(row, capture_id=f"cal_{row['capture_id']}", file_name=f"cal_{row['file_name']}")
        for row in instance_rows(max(3, images // 3), classes)
    ]
    tiny_images(root / "images", train + cal)
    write_jsonl(root / "index" / "train" / "instances.jsonl", train)
    write_jsonl(root / "index" / "cal" / "instances.jsonl", cal)
    write_split(root / "splits" / "train.json", train, lambda _: "train")
    write_split(root / "splits" / "cal.json", cal, lambda _: "train")
    return {
        "root": root,
        "train": root / "index" / "train",
        "cal": root / "index" / "cal",
        "train_split": root / "splits" / "train",
        "cal_split": root / "splits" / "cal",
        "images": root / "images",
    }


def tiny_blob(path: Path, classes: tuple[int, ...] = CLASSES, seed: int = 0) -> Path:
    """A random resnet18 classifier blob over `classes` (32 px canvas, RGB)."""
    import torch
    from enaible2_core.modelspec import blob

    from enaible2_train.training.config import RunConfig
    from enaible2_train.training.datamodule import preprocessing_for
    from enaible2_train.training.registry import build

    config = RunConfig.model_validate(
        {
            "model": {"arch": "resnet18", "init": "scratch", "weights_tag": None},
            "crop": {"canvas": (32, 32), "reference": (64, 64), "scaling": "global"},
        }
    )
    spec = config.to_model_spec(
        preprocessing_for(config, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), classes
    )
    torch.manual_seed(seed)
    model = build(spec, pretrained=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    return blob.save(path, spec, {k: v.cpu() for k, v in model.state_dict().items()})
