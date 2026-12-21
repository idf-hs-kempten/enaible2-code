"""A serialisable model description stored inside the checkpoint, so a model is rebuilt as it was trained."""

from enaible2_core.modelspec.blob import BLOB_VERSION, canonical_name, load, save, spec_of
from enaible2_core.modelspec.spec import HeadSpec, ModelSpec, TrainableSpec
from enaible2_core.modelspec.trainable import TrainableResult, resolve

__all__ = [
    "BLOB_VERSION",
    "HeadSpec",
    "ModelSpec",
    "TrainableResult",
    "TrainableSpec",
    "canonical_name",
    "load",
    "resolve",
    "save",
    "spec_of",
]
