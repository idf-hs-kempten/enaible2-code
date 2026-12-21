"""What is locked while a training job holds the GPU or the camera is simulated, and the texts for it."""

from __future__ import annotations

from enaible2_core.station.api import TRAINING_RUNNING

from ..client.api import ApiError

TEACH_LOCKED = (
    "Training in progress. Teach-in and image capture are paused. "
    "You can still view or delete images and create bags."
)
TEACH_SIMULATED = (
    "The camera is simulated. Teach-in and image capture are disabled to keep simulated images "
    "out of the training data."
)
TEACH_INTERRUPTED = (
    "Training started before this image could upload. Resume teach-in after training. "
    "Previously uploaded images are kept until you finish or cancel."
)
MODELS_LOCKED = (
    "Model changes are disabled during training. "
    "The station will try to activate the new model automatically."
)


def is_training_running(exc: BaseException) -> bool:
    """``409 training_running``: a training job holds the GPU; the request was not executed."""
    return isinstance(exc, ApiError) and exc.error_code == TRAINING_RUNNING
