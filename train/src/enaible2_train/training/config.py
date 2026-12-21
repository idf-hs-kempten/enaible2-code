"""The composed Hydra configuration as one validated object.

Unknown fields are refused, so a typo in an override is an error.
"""

from __future__ import annotations

from typing import Any, Literal

from enaible2_core.contracts import BoxTransform, CropMode, HeadKind, MaskTransform
from enaible2_core.contracts.instances import PreprocSpec
from enaible2_core.modelspec import HeadSpec, ModelSpec, TrainableSpec
from enaible2_core.modelspec.spec import Init
from pydantic import BaseModel, ConfigDict, Field, model_validator

BoxSource = Literal["any", "truth", "sam3"]
"""Which annotation rows a corpus contributes.

`any` takes every row (a corpus of real captures has no `box_source` column). A
synthetic corpus carries both the generator's exact boxes (`truth`) and the boxes SAM3
found on the rendered scene (`sam3`); training on `sam3` matches what inference sees."""


class DataConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: str = "derived/station-corpus"
    """Directory holding `instances.jsonl`, relative to `paths.datasets` or absolute."""
    dataset_version: str = "v1"
    split: str = "station-corpus"
    """Split file `splits/<split>.json`, relative to `paths.datasets` or absolute."""
    class_ids: tuple[int, ...] = ()
    """The model's columns in this order. Empty: every class of the training rows, sorted."""
    batch_size: int = Field(default=32, gt=0)
    num_workers: int = Field(default=8, ge=0)
    eval_workers: int | None = Field(default=None, ge=0)
    """Workers of the evaluation loaders; `None` means `min(num_workers, 4)`. The
    validation loader is persistent and holds its workers for the whole run although it
    computes only seconds per epoch."""
    box_source: BoxSource = "any"
    train_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    """Share of the training rows to use, grouped by capture and stratified by class."""
    subsample_seed: int = 42

    @property
    def evaluation_workers(self) -> int:
        if self.eval_workers is not None:
            return self.eval_workers
        return min(self.num_workers, 4)


class CropConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    crop_mode: CropMode = CropMode.AABB
    box_transform: BoxTransform = BoxTransform.IDENTITY
    mask_transform: MaskTransform = MaskTransform.IDENTITY
    canvas: tuple[int, int] = (768, 768)
    scaling: Literal["pad", "fit", "global"] = "pad"
    """`pad` places the crop on the canvas unscaled, `fit` scales each crop to the canvas,
    `global` pads onto `reference` and then scales the whole canvas by one factor, so two
    parts keep their size ratio."""
    reference: tuple[int, int] = (768, 768)


class PhotometricConfig(BaseModel):
    """Photometric augmentation of the uint8 crop, training only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preset: str = "none"
    probability: float = Field(default=0.0, ge=0.0, le=1.0)
    brightness: float = Field(default=0.0, ge=0.0, le=1.0)
    contrast: float = Field(default=0.0, ge=0.0, le=1.0)
    saturation: float = Field(default=0.0, ge=0.0, le=1.0)
    hue: float = Field(default=0.0, ge=0.0, le=0.5)
    noise_std: float = Field(default=0.0, ge=0.0)
    """Standard deviation in uint8 units."""
    blur_sigma: tuple[float, float] = (0.0, 0.0)
    jpeg_quality: tuple[int, int] = (100, 100)
    reseed_per_epoch: bool = False
    """Draw a new perturbation every epoch. Without it a crop sees the same variant in
    every epoch, because the seed depends only on the run seed and the annotation id."""

    @model_validator(mode="after")
    def _the_name_matches_the_content(self) -> PhotometricConfig:
        magnitudes = (
            self.brightness,
            self.contrast,
            self.saturation,
            self.hue,
            self.noise_std,
            self.blur_sigma[1],
        )
        active = any(magnitudes) or self.jpeg_quality[0] < 100
        if self.preset == "none" and (active or self.probability):
            raise ValueError("preset='none' but magnitudes are set")
        if self.preset != "none" and not active:
            raise ValueError(f"preset={self.preset!r} sets no magnitude")
        if self.reseed_per_epoch and self.preset == "none":
            raise ValueError("reseed_per_epoch=true without any photometric augmentation")
        if self.blur_sigma[0] > self.blur_sigma[1]:
            raise ValueError(f"blur_sigma={self.blur_sigma} is inverted")
        if not 1 <= self.jpeg_quality[0] <= self.jpeg_quality[1] <= 100:
            raise ValueError(f"jpeg_quality={self.jpeg_quality} is not an ascending 1..100 range")
        return self


class ExtendConfig(BaseModel):
    """Continue from an existing model instead of ImageNet weights."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    from_blob: str | None = None
    """Classifier blob to start from."""
    anchor: bool = False
    """Take the head rows from `from_blob` by class id: `data.class_ids` names the
    columns, a class the blob knows keeps its trained row, a new class starts fresh, and
    a blob class the list no longer names is dropped."""

    @model_validator(mode="after")
    def _anchor_needs_a_blob(self) -> ExtendConfig:
        if self.anchor and not self.from_blob:
            raise ValueError("extend.anchor needs extend.from_blob")
        if self.from_blob and not self.anchor:
            raise ValueError("extend.from_blob is only supported with extend.anchor=true")
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Literal["torchvision"] = "torchvision"
    arch: str = "convnext_base"
    init: Init = "pretrained"
    weights_tag: str | None = "IMAGENET1K_V1"
    trainable: TrainableSpec = TrainableSpec()
    input_color: Literal["rgb", "gray"] = "rgb"
    """`gray` puts a parameter-free grayscale stage in front of the encoder; the blob
    records it in its spec."""
    stochastic_depth_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    """ConvNeXt drop-path rate; `None` keeps the torchvision default."""
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)
    """Keep an exponential moving average of the weights (`training.ema`). The averaged
    model is evaluated and written to `<run>/ema/` in addition to the raw one."""
    license: str = "BSD-3-Clause"


class OptimConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    epochs: int = Field(default=30, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    scheduler: Literal["cosine", "step", "none"] = "cosine"
    warmup_epochs: int = Field(default=0, ge=0)
    label_smoothing: float = Field(default=0.0, ge=0.0, lt=1.0)
    accumulate_batches: int = Field(default=1, gt=0)
    precision: Literal["32-true", "16-mixed", "bf16-mixed"] = "16-mixed"
    gradient_clip: float | None = Field(default=None, gt=0)
    early_stopping_patience: int | None = Field(default=None, gt=0)
    head_learning_rate: float | None = Field(default=None, gt=0)
    """Learning rate of the freshly initialised head; `None` uses `learning_rate`."""

    @model_validator(mode="after")
    def _the_warmup_fits_inside_the_run(self) -> OptimConfig:
        if self.warmup_epochs >= self.epochs:
            raise ValueError(
                f"warmup_epochs={self.warmup_epochs} leaves nothing of epochs={self.epochs}"
            )
        return self


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 0
    data: DataConfig = DataConfig()
    crop: CropConfig = CropConfig()
    photometric: PhotometricConfig = PhotometricConfig()
    model: ModelConfig = ModelConfig()
    optim: OptimConfig = OptimConfig()
    extend: ExtendConfig = ExtendConfig()

    def to_model_spec(self, preprocessing: PreprocSpec, class_ids: tuple[int, ...]) -> ModelSpec:
        """The description stored in the blob, with the columns in order."""
        return ModelSpec(
            source=self.model.source,
            arch=self.model.arch,
            init=self.model.init,
            weights_tag=self.model.weights_tag,
            input_mode=self.crop.crop_mode,
            head=HeadSpec(kind=HeadKind.SOFTMAX),
            trainable=self.model.trainable,
            stochastic_depth_prob=self.model.stochastic_depth_prob,
            num_classes=len(class_ids),
            class_ids=class_ids,
            preprocessing=preprocessing,
            license=self.model.license,
        )


def from_dict(payload: dict[str, Any]) -> RunConfig:
    return RunConfig.model_validate(payload)
