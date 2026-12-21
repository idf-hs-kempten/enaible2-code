"""Latest-frame slot between the camera thread and its readers; only the newest frame is kept."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Frame:
    """One camera image. ``rgb`` is HxWx3 uint8 and treated as immutable by everyone."""

    seq: int
    ts_mono: float
    rgb: np.ndarray


class FrameBus:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Frame | None = None

    def publish(self, frame: Frame) -> None:
        with self._cond:
            self._frame = frame
            self._cond.notify_all()

    def latest(self) -> Frame | None:
        with self._cond:
            return self._frame

    @property
    def latest_seq(self) -> int:
        with self._cond:
            return self._frame.seq if self._frame is not None else 0

    def wait_for_next(self, after_seq: int, timeout: float) -> Frame | None:
        """Block until a frame with ``seq > after_seq`` is there (or the timeout)."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._frame is not None and self._frame.seq > after_seq:
                    return self._frame
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(remaining)
