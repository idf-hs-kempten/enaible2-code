"""The service's error answer, and the texts shown while training has the GPU."""

from __future__ import annotations

TRAINING_DETAIL = "Inspection not possible – training is running"
"""`detail` of `/health` and of `409 training_running` for inspections."""
CAPTURE_REFUSED = "Captures not possible – training is running"
MODEL_CHANGE_REFUSED = "Model activation not possible – training is running"
NO_MODEL_DETAIL = "no model installed yet: teach parts and train a first model, or activate a bundle"


class ApiError(Exception):
    """A non-2xx answer, carried as `ErrorOut`."""

    def __init__(self, status: int, error_code: str, detail: str, *, retryable: bool = False) -> None:
        super().__init__(detail)
        self.status = status
        self.error_code = error_code
        self.detail = detail
        self.retryable = retryable


def short_error(error: BaseException) -> str:
    text = f"{type(error).__name__}: {error}".strip().splitlines()
    return " ".join(text[:3])[:600]
