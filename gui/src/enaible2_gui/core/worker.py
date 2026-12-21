"""A serial job queue on its own thread (uploads must not block the capture)."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

_STOP = object()


class SerialWorker(threading.Thread):
    """Runs submitted callables one after another; exceptions are logged, never fatal."""

    def __init__(self, name: str = "worker") -> None:
        super().__init__(name=name, daemon=True)
        self._queue: queue.Queue[Any] = queue.Queue()
        self._pending = 0
        self._lock = threading.Condition()

    def submit(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._pending += 1
        self._queue.put(fn)

    def stop(self) -> None:
        self._queue.put(_STOP)

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until all submitted jobs ran; ``False`` on timeout."""
        with self._lock:
            return self._lock.wait_for(lambda: self._pending == 0, timeout)

    def run(self) -> None:
        while True:
            fn = self._queue.get()
            if fn is _STOP:
                break
            try:
                fn()
            except Exception:
                log.exception("Job in %s failed", self.name)
            finally:
                with self._lock:
                    self._pending -= 1
                    self._lock.notify_all()
