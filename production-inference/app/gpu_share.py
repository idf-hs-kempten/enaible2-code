"""The inference side of the GPU locks shared with training (`enaible2_core.station.gpu`).

Inference never waits for a lock, so it cannot deadlock with training. Without the lock
directory there is no sharing and `/health` shows a warning.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Literal

from enaible2_core.station import gpu

logger = logging.getLogger("enaible.gpu_share")

Claim = Literal["ok", "training", "held"]
"""`ok`: inference holds `inference.lock` (or there are no locks). `training`: training
holds `training.lock`. `held`: another process holds `inference.lock` while `training.lock`
is free: a second inference service on the same directory; an error, not training."""


class GpuShare:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._fd: int | None = None
        self._guard = threading.Lock()
        """Guards `_fd` only (leaf lock)."""
        self._logged: str | None = None

    @property
    def problem(self) -> str | None:
        """Why the locks cannot be used, or `None`."""
        problem = gpu.lock_dir_problem(self.directory)
        if problem != self._logged:
            self._logged = problem
            if problem:
                logger.error("%s; inference loads without coordinating with training", problem)
        return problem

    @property
    def held(self) -> bool:
        return self._fd is not None

    def training_active(self) -> bool:
        """Whether training holds `training.lock`. Never waits."""
        if self.problem is not None:
            return False
        try:
            return gpu.is_held(self.directory / gpu.TRAINING_LOCK)
        except OSError as error:
            logger.warning("cannot check training.lock: %s", error)
            return False

    def claim(self) -> Claim:
        """Take `inference.lock` without waiting.

        If training took `training.lock` in the meantime, it is now waiting for us, so the claim
        is released at once.
        """
        if self.problem is not None:
            return "ok"
        with self._guard:
            if self._fd is not None:
                return "training" if self.training_active() else "ok"
        if self.training_active():
            return "training"
        try:
            fd = gpu.try_lock(self.directory / gpu.INFERENCE_LOCK)
        except OSError as error:
            logger.error("inference.lock unusable: %s; loading without the lock", error)
            return "ok"
        if fd is None:
            return "training" if self.training_active() else "held"
        if self.training_active():
            gpu.release(fd)
            return "training"
        with self._guard:
            if self._fd is None:
                self._fd = fd
            else:  # two concurrent callers: one lock is enough
                gpu.release(fd)
        return "ok"

    def release(self) -> None:
        with self._guard:
            fd, self._fd = self._fd, None
        if fd is not None:
            gpu.release(fd)
            logger.info("inference.lock released")
