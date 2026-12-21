"""Instance index to batches; crops are cut at load time with `enaible2_core.geometry`.

Rows are split by group (e.g. `capture_id`), so crops of one photograph stay on one side.
Random transforms are training-only and seeded per sample, independent of worker count.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
from enaible2_core.contracts import BoxTransform, CropMode, MaskTransform
from enaible2_core.contracts.instances import Instance, PreprocSpec
from enaible2_core.contracts.shapes import BBox, RLEMask
from enaible2_core.geometry import CropSpec, extract
from enaible2_core.geometry.spec import Scaling
from PIL import Image as PILImage
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from enaible2_train.training import oriented
from enaible2_train.training import photometric as photometry
from enaible2_train.training.config import PhotometricConfig, RunConfig
from enaible2_train.training.worker_memory import ForkSafeDataLoader, PackedMasks, PackedRows

PARTS = ("train", "dev", "test")
"""The parts of a split file. Lightning calls `dev` its validation loop."""


def eval_parts(declared: str) -> frozenset[str]:
    """The split parts an evaluation set covers, e.g. `dev` or `train,dev`."""
    parts = frozenset(name.strip() for name in declared.split(",") if name.strip())
    if not parts:
        raise ValueError("split_part is empty; expected e.g. 'dev' or 'train,dev'")
    unknown = parts - set(PARTS)
    if unknown:
        raise ValueError(f"split_part names {sorted(unknown)}; known parts are {list(PARTS)}")
    return parts


def by_box_source(rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """Rows of one annotation source (`truth`, `sam3`) or all (`any`).

    Asking for a source on a corpus without a `box_source` column is an error.
    """
    if source == "any":
        return rows
    if source not in ("truth", "sam3"):
        raise ValueError(f"unknown box_source {source!r}")
    if not any("box_source" in row for row in rows):
        raise ValueError(f"box_source={source!r} was asked for, but no row carries that column")
    return [row for row in rows if row.get("box_source") == source]


def evaluation_rows(rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    """Like `by_box_source`, but a set without the column (real captures) is taken whole."""
    if not any("box_source" in row for row in rows):
        return rows
    return by_box_source(rows, source)


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_split(path: Path) -> tuple[dict[str, str], str]:
    split = json.loads(path.read_text(encoding="utf-8"))
    return dict(split["assignment"]), str(split.get("grouping_key", "capture_id"))


def select_parts(
    rows: list[dict[str, Any]], assignment: dict[str, str], key: str, parts: frozenset[str]
) -> list[dict[str, Any]]:
    return [row for row in rows if assignment.get(str(row[key])) in parts]


def subsample(
    rows: list[dict[str, Any]], fraction: float, *, seed: int = 42
) -> list[dict[str, Any]]:
    """A smaller sample grouped by capture and stratified by class (several folds of
    `StratifiedGroupKFold`, so fractions other than 1/k work).
    """
    if fraction >= 1.0:
        return rows
    folds, take = _fold_plan(fraction)
    groups = np.array([str(row["capture_id"]) for row in rows])
    labels = np.array([int(row["class_id"]) for row in rows])

    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    chosen: list[int] = []
    for index, (_, fold) in enumerate(splitter.split(np.zeros(len(rows)), labels, groups)):
        if index >= take:
            break
        chosen.extend(int(value) for value in fold)

    achieved = len(chosen) / len(rows)
    if abs(achieved - fraction) > SUBSAMPLE_TOLERANCE:
        raise ValueError(
            f"train_fraction={fraction} gave {achieved:.3f} ({len(chosen)} of {len(rows)} "
            f"rows), more than {SUBSAMPLE_TOLERANCE:.0%} off; the grouping by capture_id "
            "does not allow this fraction"
        )
    return [rows[index] for index in sorted(chosen)]


SUBSAMPLE_TOLERANCE = 0.03


def _fold_plan(fraction: float, *, limit: int = 50) -> tuple[int, int]:
    """Number of folds and folds to take that hit `fraction` best, fewest folds first."""
    best: tuple[float, int, int] | None = None
    for folds in range(2, limit + 1):
        take = round(fraction * folds)
        if not 1 <= take < folds:
            continue
        error = abs(take / folds - fraction)
        if best is None or error < best[0] - 1e-12:
            best = (error, folds, take)
    if best is None:
        raise ValueError(f"train_fraction={fraction} cannot be expressed with up to {limit} folds")
    return best[1], best[2]


@dataclass(frozen=True)
class Source:
    instances: Path
    split: Path
    images: Path
    """The directory `file_name` is relative to."""
    annotations: Path | None = None
    """COCO file with the segmentations; required for crop modes that use masks."""
    parts: frozenset[str] = frozenset({"dev"})
    """Which parts of the split this source contributes when used for evaluation."""


def crop_spec(config: RunConfig) -> CropSpec:
    return crop_spec_of(
        crop_mode=config.crop.crop_mode,
        box_transform=config.crop.box_transform,
        mask_transform=config.crop.mask_transform,
        canvas=config.crop.canvas,
        scaling=config.crop.scaling,
        reference=config.crop.reference,
    )


def crop_spec_of(
    *,
    crop_mode: CropMode,
    box_transform: BoxTransform,
    mask_transform: MaskTransform,
    canvas: tuple[int, int],
    scaling: Scaling,
    reference: tuple[int, int],
) -> CropSpec:
    """The crop axes as a `CropSpec` with the training magnitudes; usable without a `RunConfig`."""
    return CropSpec(
        crop_mode=crop_mode,
        box_transform=box_transform,
        mask_transform=mask_transform,
        canvas=canvas,
        dilate_pixels=8.0 if box_transform is BoxTransform.DILATE else 0.0,
        jitter_pixels=8.0 if box_transform is BoxTransform.JITTER else 0.0,
        mask_radius=3,
        dropout_fraction=0.1 if mask_transform is MaskTransform.DROPOUT else 0.0,
        noise_fraction=0.1 if mask_transform is MaskTransform.NOISE else 0.0,
        scaling=scaling,
        reference=reference,
    )


def evaluation_spec(spec: CropSpec) -> CropSpec:
    """The same crop without its random part (`jitter`, mask `dropout`, `noise`)."""
    if not spec.is_stochastic:
        return spec
    changes: dict[str, Any] = {}
    if spec.box_transform is BoxTransform.JITTER:
        changes |= {"box_transform": BoxTransform.IDENTITY, "jitter_pixels": 0.0}
    if spec.mask_transform in (MaskTransform.DROPOUT, MaskTransform.NOISE):
        changes |= {
            "mask_transform": MaskTransform.IDENTITY,
            "dropout_fraction": 0.0,
            "noise_fraction": 0.0,
        }
    return replace(spec, **changes)


def mask_key(row: dict[str, Any]) -> str:
    return str(int(row["annotation_id"]))


def _segmentations(path: Path) -> dict[str, RLEMask]:
    """Annotation id to mask, read once."""
    payload = json.loads(path.read_text())
    masks: dict[str, RLEMask] = {}
    for annotation in payload["annotations"]:
        segmentation = annotation.get("segmentation")
        if not isinstance(segmentation, dict) or "counts" not in segmentation:
            continue
        counts = segmentation["counts"]
        masks[str(int(annotation["id"]))] = RLEMask(
            size=(int(segmentation["size"][0]), int(segmentation["size"][1])),
            counts=counts if isinstance(counts, str) else counts.decode("ascii"),
        )
    return masks


class InstanceDataset(Dataset[tuple[torch.Tensor, int]]):
    """One crop per annotated object, cut on demand."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        images: Path,
        spec: CropSpec,
        preprocessing: PreprocSpec,
        class_ids: Sequence[int],
        masks: dict[str, RLEMask] | None = None,
        seed: int = 0,
        photometric: PhotometricConfig | None = None,
    ) -> None:
        self.rows = PackedRows(rows)
        self.images = images
        self.spec = spec
        self.preprocessing = preprocessing
        self.masks = PackedMasks(masks or {})
        self.seed = seed
        # `None` for every evaluation loader: augmentation has no counterpart at inference.
        self.photometric = photometric
        self.class_ids = tuple(class_ids)
        self.index_of = {class_id: index for index, class_id in enumerate(self.class_ids)}

        if spec.crop_mode.needs_mask and not self.masks:
            raise ValueError(
                f"crop_mode={spec.crop_mode.value} needs masks, but no annotation file "
                "was given; the instance index carries only whether a mask exists"
            )
        self._mean = torch.tensor(preprocessing.mean).view(-1, 1, 1)
        self._std = torch.tensor(preprocessing.std).view(-1, 1, 1)

    def __len__(self) -> int:
        return len(self.rows)

    def _instance(self, row: dict[str, Any]) -> Instance:
        x, y, width, height = row["bbox"]
        box = BBox(x1=x, y1=y, x2=x + width, y2=y + height)
        mask = self.masks.get(mask_key(row))
        obb = None
        if self.spec.crop_mode is CropMode.OBB:
            # From the same mask the box belongs to, so the orientation never comes from a
            # different annotation source than the box.
            obb = (
                oriented.from_mask(mask.counts, mask.size, box) if mask else oriented.from_bbox(box)
            )
        return Instance(bbox=box, mask=mask, obb=obb, source="index")

    def label(self, row: dict[str, Any]) -> int:
        """Column index of this row's class (not its class id)."""
        class_id = int(row["class_id"])
        try:
            return self.index_of[class_id]
        except KeyError:
            raise KeyError(
                f"class {class_id} has no column; rows of untrained classes must be "
                "filtered out before loading"
            ) from None

    def load_image(self, row: dict[str, Any]) -> np.ndarray:
        """The whole image of a row as RGB (overridden by `bag.synth_logits`)."""
        return np.asarray(PILImage.open(self.images / row["file_name"]).convert("RGB"))

    def __getitem__(self, index: int | tuple[int, int]) -> tuple[torch.Tensor, int]:
        # `(epoch, index)` comes from `EpochSampler`; every other loader passes the bare
        # index, and the epoch is then 0.
        epoch, index = index if isinstance(index, tuple) else (0, index)
        row = self.rows[index]
        image = self.load_image(row)

        generator: torch.Generator | None = None
        if self.spec.is_stochastic:
            generator = torch.Generator().manual_seed(
                (self.seed * 1_000_003 + int(row["annotation_id"])) % (2**63 - 1)
            )
        tensor = extract(image, self._instance(row), self.spec, generator=generator).tensor
        if self.photometric is not None and self.photometric.preset != "none":
            # On the uint8 crop, before normalisation, so the magnitudes are in camera units.
            tensor = photometry.apply(
                tensor,
                self.photometric,
                torch.Generator().manual_seed(
                    photometry.seed_for(self.seed, int(row["annotation_id"]), epoch)
                ),
            )
        tensor = tensor.float().div_(255.0)
        # Normalised here rather than in `geometry`: the constants travel with the blob.
        tensor = (tensor - self._mean) / self._std
        return tensor, self.label(row)


class EpochSampler(Sampler[tuple[int, int]]):
    """Random order like `shuffle=True`, but every index carries its epoch.

    Persistent workers keep the dataset from the first epoch, so an epoch counter has to come
    from the sampler in the main process.
    """

    def __init__(self, dataset: Dataset[Any]) -> None:
        self.inner = RandomSampler(dataset)  # type: ignore[arg-type]
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):  # type: ignore[no-untyped-def]
        epoch = self.epoch
        for index in self.inner:
            yield (epoch, index)

    def __len__(self) -> int:
        return len(self.inner)


class InstanceDataModule(pl.LightningDataModule):
    """Training rows from one source, validation rows from the first evaluation set.

    The column order is fixed up front. Validation rows of classes without a column are left
    out and counted in `unseen_classes` / `unseen_instances`.
    """

    def __init__(
        self,
        config: RunConfig,
        source: Source,
        preprocessing: PreprocSpec,
        *,
        eval_source: Source,
        class_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.source = source
        self.eval_source = eval_source
        self.preprocessing = preprocessing
        self.spec = crop_spec(config)
        self._class_ids = tuple(class_ids) if class_ids else None
        self._rows: dict[str, list[dict[str, Any]]] = {}
        self._masks: dict[str, RLEMask] = {}
        self._eval_masks: dict[str, RLEMask] = {}
        self.corpus_train_classes: set[int] = set()
        self.unseen_classes: tuple[int, ...] = ()
        self.unseen_instances = 0

    def prepare_data(self) -> None:
        if self.spec.crop_mode.needs_mask and self.source.annotations is None:
            raise ValueError(
                f"crop_mode={self.spec.crop_mode.value} needs the annotation file; "
                "the instance index carries no masks"
            )

    def setup(self, stage: str | None = None) -> None:
        assignment, key = read_split(self.source.split)
        rows = by_box_source(read_rows(self.source.instances), self.config.data.box_source)
        unassigned = sum(1 for row in rows if str(row[key]) not in assignment)
        if unassigned:
            raise ValueError(
                f"{unassigned} rows have no assignment in {self.source.split.name}; "
                "the split is older than the index"
            )
        train = select_parts(rows, assignment, key, frozenset({"train"}))
        train = subsample(
            train, self.config.data.train_fraction, seed=self.config.data.subsample_seed
        )
        self.corpus_train_classes = {int(row["class_id"]) for row in train}
        if self._class_ids is not None:
            allowed = set(self._class_ids)
            train = [row for row in train if int(row["class_id"]) in allowed]
        self._rows["train"] = train
        if self.spec.crop_mode.needs_mask and self.source.annotations is not None:
            self._masks = _segmentations(self.source.annotations)
        self._setup_evaluation()

    def _setup_evaluation(self) -> None:
        source = self.eval_source
        assignment, key = read_split(source.split)
        rows = evaluation_rows(read_rows(source.instances), self.config.data.box_source)
        selected = select_parts(rows, assignment, key, source.parts)
        if not selected:
            raise ValueError(
                f"{source.instances} has no rows in part(s) {sorted(source.parts)} of "
                f"{source.split.name}"
            )
        known = set(self.class_ids)
        unseen = [row for row in selected if int(row["class_id"]) not in known]
        self.unseen_classes = tuple(sorted({int(row["class_id"]) for row in unseen}))
        self.unseen_instances = len(unseen)
        self._rows["dev"] = [row for row in selected if int(row["class_id"]) in known]
        if self.spec.crop_mode.needs_mask:
            if source.annotations is None:
                raise ValueError(
                    f"crop_mode={self.spec.crop_mode.value} needs the annotation file of "
                    "the evaluation set as well"
                )
            self._eval_masks = _segmentations(source.annotations)

    @property
    def class_ids(self) -> tuple[int, ...]:
        """The class ids of the output columns, in column order."""
        if self._class_ids is not None:
            return self._class_ids
        return tuple(sorted({int(row["class_id"]) for row in self._rows.get("train", [])}))

    def rows_of(self, part: str) -> list[dict[str, Any]]:
        """The rows of a part in loader order."""
        return list(self._rows.get(part, []))

    @property
    def eval_spec(self) -> CropSpec:
        return evaluation_spec(self.spec)

    def _dataset(self, part: str, *, augmented: bool) -> InstanceDataset:
        training = part == "train"
        return InstanceDataset(
            self._rows[part],
            images=self.source.images if training else self.eval_source.images,
            spec=self.spec if augmented else self.eval_spec,
            preprocessing=self.preprocessing,
            class_ids=self.class_ids,
            masks=self._masks if training else self._eval_masks,
            seed=self.config.seed,
            photometric=self.config.photometric if augmented else None,
        )

    def _loader(
        self, part: str, *, shuffle: bool, augmented: bool, workers: int
    ) -> DataLoader[tuple[torch.Tensor, int]]:
        dataset = self._dataset(part, augmented=augmented)
        sampler = None
        drop_last = shuffle
        if shuffle and dataset.photometric is not None and dataset.photometric.reseed_per_epoch:
            sampler, shuffle = EpochSampler(dataset), False
        return ForkSafeDataLoader(
            dataset,
            batch_size=self.config.data.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=workers,
            pin_memory=True,
            drop_last=drop_last,
            persistent_workers=workers > 0,
        )

    def train_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        return self._loader(
            "train", shuffle=True, augmented=True, workers=self.config.data.num_workers
        )

    def prototype_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        """Training rows without random transforms, in a fixed order, for the prototype fit."""
        return self._loader(
            "train", shuffle=False, augmented=False, workers=self.config.data.num_workers
        )

    def val_dataloader(self) -> DataLoader[tuple[torch.Tensor, int]]:
        return self._loader(
            "dev", shuffle=False, augmented=False, workers=self.config.data.evaluation_workers
        )


PREFETCH_FACTOR = 2
"""Batches each worker keeps ready (the PyTorch default); part of the shared-memory need."""


def assert_shared_memory(config: RunConfig, *, available: int | None = None) -> None:
    """Fail before training when `/dev/shm` cannot hold the batches in flight."""
    import shutil

    if config.data.num_workers <= 0:
        return
    channels = config.crop.crop_mode.channels
    per_batch = channels * max(config.crop.canvas) ** 2 * config.data.batch_size * 4
    needed = per_batch * config.data.num_workers * PREFETCH_FACTOR
    free = shutil.disk_usage("/dev/shm").total if available is None else available
    if needed <= free * 0.8:
        return
    raise ValueError(
        f"/dev/shm has {free / 1e9:.1f} GB, the workers need {needed / 1e9:.1f} GB "
        f"({config.data.num_workers} workers x {PREFETCH_FACTOR} batches x "
        f"{per_batch / 1e6:.0f} MB). Raise `shm_size` of the container or lower "
        f"`data.num_workers` to {max(1, int(free * 0.8 / (per_batch * PREFETCH_FACTOR)))}"
    )


def preprocessing_for(
    config: RunConfig, mean: Sequence[float], std: Sequence[float]
) -> PreprocSpec:
    """Normalisation sized to the crop mode (`rgbm` has a fourth channel)."""
    channels = config.crop.crop_mode.channels
    if len(mean) < channels:
        mean = (*mean, 0.5)
        std = (*std, 0.5)
    return PreprocSpec(
        mean=tuple(mean[:channels]),
        std=tuple(std[:channels]),
        canvas=config.crop.canvas,
        # Every resampling crop names its interpolation, so inference resamples the same way.
        interpolation=(
            "bilinear"
            if config.crop.crop_mode is CropMode.OBB or config.crop.scaling in ("fit", "global")
            else "nearest"
        ),
        channels=channels,
        scaling=config.crop.scaling,
        # The grayscale stage sits on the model (`enaible2_core.modelspec.color`), not here.
        color=config.model.input_color,
    )
