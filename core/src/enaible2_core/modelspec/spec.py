"""The model description stored in every checkpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from enaible2_core.contracts.enums import CropMode, HeadKind
from enaible2_core.contracts.instances import PreprocSpec

Source = Literal["torchvision", "timm", "huggingface", "ultralytics", "local"]
Init = Literal["scratch", "pretrained"]
Fusion = Literal["none", "early", "late"]
TrainablePolicy = Literal["all", "head_only", "last_n_blocks", "pattern", "bn_only"]


class HeadSpec(BaseModel):
    """The classification head and its objective."""

    model_config = ConfigDict(frozen=True)

    kind: HeadKind = HeadKind.SOFTMAX
    embedding_dim: int | None = None
    scale: float | None = None
    """ArcFace/CosFace `s`. Required by those heads; meaningless for softmax."""
    margin: float | None = None
    sub_centers: int | None = None

    @model_validator(mode="after")
    def _parameters_match_the_objective(self) -> HeadSpec:
        if self.kind.produces_embeddings and self.embedding_dim is None:
            raise ValueError(
                f"head={self.kind.value} produces embeddings but declares no dimension"
            )
        if self.sub_centers is not None and self.kind is not HeadKind.SUBCENTER_ARCFACE:
            raise ValueError(f"sub_centers is meaningless for head={self.kind.value}")
        if self.kind is HeadKind.SUBCENTER_ARCFACE and not self.sub_centers:
            raise ValueError("subcenter_arcface needs sub_centers")
        return self


class TrainableSpec(BaseModel):
    """Which parameters a run is allowed to update. The intent, not the result."""

    model_config = ConfigDict(frozen=True)

    policy: TrainablePolicy = "all"
    n: int | None = None
    patterns: tuple[str, ...] = ()
    layerwise_lr_decay: float | None = None

    @model_validator(mode="after")
    def _the_policy_carries_what_it_needs(self) -> TrainableSpec:
        if self.policy == "last_n_blocks" and not self.n:
            raise ValueError("policy=last_n_blocks needs n")
        if self.policy == "pattern" and not self.patterns:
            raise ValueError("policy=pattern needs at least one pattern")
        if self.n is not None and self.policy != "last_n_blocks":
            raise ValueError(f"n is meaningless for policy={self.policy}")
        if self.patterns and self.policy != "pattern":
            raise ValueError(f"patterns are meaningless for policy={self.policy}")
        if self.layerwise_lr_decay is not None and not 0.0 < self.layerwise_lr_decay <= 1.0:
            raise ValueError(f"layerwise_lr_decay {self.layerwise_lr_decay} must lie in (0, 1]")
        return self


class ModelSpec(BaseModel):
    """Everything needed to rebuild a model exactly as it was trained."""

    model_config = ConfigDict(frozen=True)

    source: Source
    arch: str
    init: Init
    weights_tag: str | None = None
    input_mode: CropMode = CropMode.AABB
    fusion: Fusion = "none"
    head: HeadSpec = HeadSpec()
    trainable: TrainableSpec = TrainableSpec()
    stochastic_depth_prob: float | None = Field(default=None, ge=0.0, le=1.0)
    """Stochastic depth rate, e.g. for ConvNeXt; `None` keeps the library default."""
    num_classes: int = Field(gt=0)
    class_ids: tuple[int, ...]
    preprocessing: PreprocSpec
    license: str

    @model_validator(mode="after")
    def _consistent(self) -> ModelSpec:
        if len(self.class_ids) != self.num_classes:
            raise ValueError(f"{len(self.class_ids)} class ids for num_classes={self.num_classes}")
        if len(set(self.class_ids)) != len(self.class_ids):
            raise ValueError("class_ids contain duplicates")
        if self.init == "scratch" and self.weights_tag is not None:
            raise ValueError("init=scratch cannot carry a weights_tag")
        if self.init == "pretrained" and not self.weights_tag:
            raise ValueError("init=pretrained needs the weights_tag it was initialised from")
        if self.preprocessing.channels != self.input_mode.channels:
            raise ValueError(
                f"input_mode={self.input_mode.value} needs {self.input_mode.channels} channels "
                f"but the preprocessing declares {self.preprocessing.channels}"
            )
        if not self.license:
            raise ValueError("license is mandatory: it says whether the model may ship")
        return self
