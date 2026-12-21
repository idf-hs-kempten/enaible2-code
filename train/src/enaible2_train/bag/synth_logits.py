"""Raw logits of a classifier blob on a corpus instance table, the input of the pool fit.

Crops are cut as in training, with the crop and preprocessing taken from the blob's
`ModelSpec`. Writes `<p>-ids.npy`, `<p>-logits.npy` (float32, before softmax),
`<p>-truth.npy` (column index) and, last, `<p>-meta.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from enaible2_train.data import atomic

BOX_SOURCES = ("truth", "sam3", "all")
"""The pool fit reads only `truth` rows (`bag.synth.read_units`); `all` keeps both."""

PRECISIONS = ("fp32", "fp16", "bf16")
DEFAULT_REFERENCE = (768, 768)
"""The reference canvas of the `global-*` resolutions in `conf/resolution/`."""

META_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Output:
    """The files under one prefix."""

    prefix: Path

    @property
    def ids(self) -> Path:
        return Path(f"{self.prefix}-ids.npy")

    @property
    def logits(self) -> Path:
        return Path(f"{self.prefix}-logits.npy")

    @property
    def truth(self) -> Path:
        return Path(f"{self.prefix}-truth.npy")

    @property
    def meta(self) -> Path:
        return Path(f"{self.prefix}-meta.json")

    def complete(self) -> bool:
        """All four files present."""
        return all(p.is_file() for p in (self.ids, self.logits, self.truth, self.meta))


def read_rows(path: Path, box_source: str) -> list[dict[str, Any]]:
    """The rows of the instance table with this box source, in file order."""
    if box_source not in BOX_SOURCES:
        raise ValueError(f"unknown box source {box_source!r}, expected one of {BOX_SOURCES}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "box_source" not in row:
                raise ValueError(f"{path}:{number}: row without `box_source`")
            if box_source == "all" or row["box_source"] == box_source:
                rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no row with box_source={box_source!r}")
    ids = [str(r["annotation_id"]) for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: annotation_id is not unique")
    return rows


def columns_of(rows: Sequence[dict[str, Any]], class_ids: Sequence[int]) -> np.ndarray:
    """The column index of the true class per row; a class without a column is an error."""
    column = {int(c): i for i, c in enumerate(class_ids)}
    missing = sorted({int(r["class_id"]) for r in rows} - set(column))
    if missing:
        raise ValueError(
            f"classes {missing} are in the instance table but not in the model "
            f"({len(class_ids)} columns); the temperature would be fitted against a wrong truth"
        )
    return np.asarray([column[int(r["class_id"])] for r in rows], dtype=np.int64)


def crop_spec_for(
    spec: Any,
    *,
    box_transform: str = "identity",
    reference: tuple[int, int] = DEFAULT_REFERENCE,
) -> Any:
    """The crop this model saw in training, without the random part."""
    from enaible2_core.contracts import BoxTransform, MaskTransform

    from enaible2_train.training.datamodule import crop_spec_of, evaluation_spec

    scaling = spec.preprocessing.scaling
    if scaling not in ("pad", "fit", "global"):
        raise ValueError(f"unknown scaling {scaling!r} in the blob")
    return evaluation_spec(
        crop_spec_of(
            crop_mode=spec.input_mode,
            box_transform=BoxTransform(box_transform),
            mask_transform=MaskTransform.IDENTITY,
            canvas=tuple(spec.preprocessing.canvas),
            scaling=scaling,
            reference=reference,
        )
    )


def load_model(checkpoint: Path) -> tuple[Any, Any, str]:
    """`(spec, model, state_dict_sha256)` from a core blob, without any download."""
    import torch
    from enaible2_core.artifacts.checkpoint_hash import state_dict_sha256
    from enaible2_core.contracts.enums import HeadKind
    from enaible2_core.modelspec import blob

    from enaible2_train.training.registry import build

    # In a bundle the blob is called `classifier.pt`, outside the naming grammar; the
    # content is pinned by its hash instead.
    spec, state = blob.load(checkpoint, strict_name=False)
    if spec.head.kind is not HeadKind.SOFTMAX:
        raise ValueError(
            f"{checkpoint.name}: head {spec.head.kind.value}; the pool calibration needs "
            "softmax logits"
        )
    if spec.fusion != "none":
        raise ValueError(f"{checkpoint.name}: fusion={spec.fusion} is not supported")
    model = build(spec, pretrained=False)
    model.load_state_dict(state, strict=True)
    from enaible2_core.modelspec.color import wrap_for_color

    # The same color stage training put in front of the encoder.
    model = wrap_for_color(model, spec.preprocessing)
    model.eval()
    with torch.no_grad():
        digest = state_dict_sha256(state)
    return spec, model, digest


def _dataset_class() -> Any:
    from enaible2_train.training.datamodule import InstanceDataset

    class LastImageCached(InstanceDataset):
        """`InstanceDataset` that keeps the last decoded image (rows come sorted by image)."""

        _last: tuple[str, np.ndarray] | None = None

        def load_image(self, row: dict[str, Any]) -> np.ndarray:
            key = str(row["file_name"])
            if self._last is not None and self._last[0] == key:
                return self._last[1]
            image: np.ndarray = super().load_image(row)
            self._last = (key, image)
            return image

    return LastImageCached


def compute_logits(
    checkpoint: Path,
    rows: Sequence[dict[str, Any]],
    *,
    images_root: Path,
    device: str = "cuda",
    batch_size: int = 64,
    workers: int = 8,
    precision: str = "fp32",
    box_transform: str = "identity",
    reference: tuple[int, int] = DEFAULT_REFERENCE,
    annotations: Path | None = None,
    progress: bool = False,
    loaded: tuple[Any, Any, str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Raw logits and true columns for `rows`, in order. Pass `loaded` to reuse a model."""
    import torch

    from enaible2_train.training.worker_memory import ForkSafeDataLoader

    if precision not in PRECISIONS:
        raise ValueError(f"unknown precision {precision!r}, expected one of {PRECISIONS}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"--device {device}, but CUDA is not available (no silent CPU fallback)")

    spec, model, digest = loaded if loaded is not None else load_model(checkpoint)
    truth = columns_of(rows, spec.class_ids)
    crop = crop_spec_for(spec, box_transform=box_transform, reference=reference)

    masks = None
    if crop.crop_mode.needs_mask or crop.crop_mode.value == "obb":
        if annotations is None:
            raise ValueError(
                f"input_mode={crop.crop_mode.value} needs the masks; --annotations is missing"
            )
        from enaible2_train.training.datamodule import _segmentations

        masks = _segmentations(annotations)

    order = sorted(range(len(rows)), key=lambda i: (str(rows[i]["file_name"]), i))
    ordered = [rows[i] for i in order]
    dataset = _dataset_class()(
        ordered,
        images=images_root,
        spec=crop,
        preprocessing=spec.preprocessing,
        class_ids=spec.class_ids,
        masks=masks,
        seed=0,
        photometric=None,
    )
    loader = ForkSafeDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.startswith("cuda"),
        persistent_workers=False,
    )
    torch.backends.cudnn.benchmark = False
    model = model.to(device)
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    out = np.empty((len(rows), spec.num_classes), dtype=np.float32)
    started = time.monotonic()
    at = 0
    with torch.inference_mode():
        for batch, _labels in loader:
            batch = batch.to(device, non_blocking=True)
            if dtype is None:
                logits = model(batch)
            else:
                with torch.autocast(device_type=device.split(":")[0], dtype=dtype):
                    logits = model(batch)
            chunk = logits.float().cpu().numpy()
            out[at : at + len(chunk)] = chunk
            at += len(chunk)
            if progress and (at // batch_size) % 200 == 0:
                rate = at / max(1e-9, time.monotonic() - started)
                print(f"  {at}/{len(rows)} crops, {rate:.0f}/s", flush=True)
    if at != len(rows):
        raise RuntimeError(f"{at} logits for {len(rows)} rows")
    if not np.isfinite(out).all():
        raise ValueError("the logits contain NaN or infinity; weights or input are broken")

    logits_in_order = np.empty_like(out)
    logits_in_order[np.asarray(order)] = out
    meta = {
        "schema_version": META_SCHEMA_VERSION,
        "state_dict_sha256": digest,
        "checkpoint": str(checkpoint),
        "arch": spec.arch,
        "class_ids": list(spec.class_ids),
        "rows": len(rows),
        "precision": precision,
        "crop": {
            "crop_mode": crop.crop_mode.value,
            "box_transform": crop.box_transform.value,
            "canvas": list(crop.canvas),
            "scaling": crop.scaling,
            "reference": list(crop.reference),
        },
        "preprocessing": spec.preprocessing.model_dump(mode="json"),
        "seconds": round(time.monotonic() - started, 1),
    }
    return logits_in_order, truth, meta


def _npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def write(
    prefix: Path,
    rows: Sequence[dict[str, Any]],
    logits: np.ndarray,
    truth: np.ndarray,
    meta: dict[str, Any],
) -> Output:
    """The three arrays, then the meta file, each written atomically."""
    out = Output(prefix)
    out.meta.unlink(missing_ok=True)  # back only once everything else is written
    ids = np.asarray([str(r["annotation_id"]) for r in rows])
    atomic.write_bytes(out.ids, _npy_bytes(ids))
    atomic.write_bytes(out.logits, _npy_bytes(logits.astype(np.float32, copy=False)))
    atomic.write_bytes(out.truth, _npy_bytes(truth.astype(np.int64, copy=False)))
    atomic.write_text(out.meta, json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return out


def read(prefix: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any] | None]:
    """`(ids, logits, truth, meta)`; `meta` is `None` if no meta file was written."""
    out = Output(prefix)
    ids = np.load(out.ids, allow_pickle=False)
    logits = np.load(out.logits, allow_pickle=False)
    truth = np.load(out.truth, allow_pickle=False)
    if not (len(ids) == len(logits) == len(truth)):
        raise ValueError(f"{prefix}: {len(ids)} ids, {len(logits)} logit rows, {len(truth)} truths")
    meta = json.loads(out.meta.read_text(encoding="utf-8")) if out.meta.is_file() else None
    return ids, logits, truth, meta


def _pair(value: str) -> tuple[int, int]:
    parts = [int(v) for v in value.replace("x", ",").split(",")]
    if len(parts) == 1:
        return parts[0], parts[0]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"{value!r} is not a canvas size")
    return parts[0], parts[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--checkpoint", type=Path, required=True, help="core classifier blob")
    parser.add_argument("--instances", type=Path, required=True, help="instances.jsonl")
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--box-source", choices=BOX_SOURCES, default="truth")
    parser.add_argument("--out", type=Path, required=True, help="prefix of the output files")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:1 or cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32")
    parser.add_argument(
        "--box-transform",
        choices=("identity", "dilate"),
        default="identity",
        help="not stored in the blob; must match training",
    )
    parser.add_argument(
        "--reference", type=_pair, default=DEFAULT_REFERENCE, help="reference canvas, e.g. 768"
    )
    parser.add_argument(
        "--annotations", type=Path, default=None, help="COCO masks, only for mask-based crop modes"
    )
    args = parser.parse_args(argv)

    try:
        rows = read_rows(args.instances, args.box_source)
        print(f"{len(rows)} rows ({args.box_source}) from {args.instances}", flush=True)
        logits, truth, meta = compute_logits(
            args.checkpoint,
            rows,
            images_root=args.images_root,
            device=args.device,
            batch_size=args.batch_size,
            workers=args.workers,
            precision=args.precision,
            box_transform=args.box_transform,
            reference=args.reference,
            annotations=args.annotations,
            progress=True,
        )
        meta["instances"] = str(args.instances)
        meta["box_source"] = args.box_source
        out = write(args.out, rows, logits, truth, meta)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    accuracy = float((logits.argmax(axis=1) == truth).mean())
    print(
        f"written: {out.logits} ({len(rows)} x {logits.shape[1]}), "
        f"Top-1 {accuracy:.4f}, {meta['seconds']} s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
