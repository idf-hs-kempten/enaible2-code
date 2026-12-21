"""Two flock locks that let inference and training share one GPU.

`training.lock` is held by a training job, `inference.lock` while the inference pipeline is
loaded. The protocol is described in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
from pathlib import Path

TRAINING_LOCK = "training.lock"
INFERENCE_LOCK = "inference.lock"


def try_lock(path: Path) -> int | None:
    """Lock exclusively without waiting; returns the descriptor or `None`.

    The descriptor is `O_CLOEXEC`; pass it to children with `Popen(pass_fds=...)`.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o660)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    return fd


def release(fd: int | None) -> None:
    """Close our own descriptor (never `LOCK_UN`, see the module docstring)."""
    if fd is not None:
        with contextlib.suppress(OSError):
            os.close(fd)


def is_held(path: Path) -> bool:
    """Whether any process, including this one, holds the lock exclusively."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def lock_dir_problem(directory: Path) -> str | None:
    """Why the locks in `directory` cannot work, or `None`."""
    if not directory.is_dir():
        return f"GPU locks missing ({directory} is not mounted); create /run/enaible2/gpu (README)"
    if not os.access(directory, os.W_OK | os.X_OK):
        return f"GPU locks: {directory} is not writable (owner must be STATION_UID, see README)"
    return None


__all__ = [
    "INFERENCE_LOCK",
    "TRAINING_LOCK",
    "is_held",
    "lock_dir_problem",
    "release",
    "try_lock",
]
