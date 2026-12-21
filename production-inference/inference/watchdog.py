"""Watchdog: a hung GPU call or a dead background thread ends the process.

A CUDA call that never returns cannot be cancelled from Python, so the watchdog logs the
reason to `watchdog.jsonl` and exits with code 70; Docker restarts the container. `busy()`
wraps GPU work, `beat()` is the heartbeat of a watched thread. All timing is monotonic.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import Any

logger = logging.getLogger("enaible.watchdog")

EXIT_CODE = 70
"""`EX_SOFTWARE`: the exit status of a process the watchdog ended."""


@dataclass
class _Work:
    label: str
    limit_s: float
    started: float


@dataclass
class _Watched:
    thread: threading.Thread | None
    silent_s: float
    required: Callable[[], bool]
    last: float = field(default_factory=time.monotonic)


class Watchdog:
    def __init__(
        self,
        journal: Path,
        *,
        stamp: Callable[[], dict[str, Any]],
        interval_s: float = 5.0,
        exit: Callable[[int], Any] = os._exit,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.journal = Path(journal)
        self.stamp = stamp
        self.interval_s = interval_s
        self.exit = exit
        self.clock = clock
        self.tripped: str | None = None
        self._lock = threading.Lock()
        self._work: dict[int, _Work] = {}
        self._tokens = count()
        self._watched: dict[str, _Watched] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._restarts: tuple[tuple[int, int], int] | None = None

    # -- recording ---------------------------------------------------------------

    @contextmanager
    def busy(self, label: str, limit_s: float) -> Iterator[None]:
        """Mark GPU work; it trips the watchdog if still running after `limit_s`."""
        with self._lock:
            token = next(self._tokens)
            self._work[token] = _Work(label, limit_s, self.clock())
        try:
            yield
        finally:
            with self._lock:
                self._work.pop(token, None)

    def watch(
        self,
        name: str,
        thread: threading.Thread | None,
        *,
        silent_s: float,
        required: Callable[[], bool] = lambda: True,
    ) -> None:
        with self._lock:
            self._watched[name] = _Watched(thread, silent_s, required, self.clock())

    def beat(self, name: str) -> None:
        with self._lock:
            watched = self._watched.get(name)
            if watched is not None:
                watched.last = self.clock()

    def current(self) -> tuple[str, float] | None:
        """The longest-running work as `(label, seconds)`, or `None` when idle."""
        with self._lock:
            if not self._work:
                return None
            oldest = min(self._work.values(), key=lambda w: w.started)
            return oldest.label, self.clock() - oldest.started

    # -- checking ----------------------------------------------------------------

    def check(self) -> str | None:
        """The reason the process should end, or `None`. No side effects."""
        if self.tripped:
            return self.tripped
        now = self.clock()
        with self._lock:
            work = list(self._work.values())
            watched = list(self._watched.items())
        for item in work:
            if now - item.started > item.limit_s:
                return f"{item.label} still running after {now - item.started:.0f} s (limit {item.limit_s:.0f} s)"
        for name, entry in watched:
            try:
                if not entry.required():
                    continue
            except Exception:
                logger.exception("watchdog: cannot tell whether %s is required", name)
                continue
            if entry.thread is not None and not entry.thread.is_alive():
                return f"thread {name} is dead"
            if now - entry.last > entry.silent_s:
                return f"thread {name} silent for {now - entry.last:.0f} s (limit {entry.silent_s:.0f} s)"
        return None

    def trip(self, reason: str) -> None:
        """Record the reason and end the process. Idempotent."""
        with self._lock:
            if self.tripped:
                return
            self.tripped = reason
        logger.critical("watchdog: %s; ending the process (exit %d) for a clean restart", reason, EXIT_CODE)
        try:
            record: dict[str, Any] = {"reason": reason, "exit": EXIT_CODE}
            try:
                record.update(self.stamp())
            except Exception as error:
                record["stamp_error"] = str(error)
            self.journal.parent.mkdir(parents=True, exist_ok=True)
            with self.journal.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            logger.exception("watchdog: cannot write %s", self.journal)
        for handler in logging.getLogger().handlers:
            with suppress(Exception):
                handler.flush()
        self.exit(EXIT_CODE)

    # -- the thread --------------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                reason = self.check()
                if reason and not self.tripped:
                    self.trip(reason)
            except Exception:
                logger.exception("watchdog pass failed")

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # -- reporting ---------------------------------------------------------------

    def restarts(self) -> int:
        """Number of lines in `watchdog.jsonl`."""
        try:
            info = self.journal.stat()
        except FileNotFoundError:
            return 0
        except OSError:
            return self._restarts[1] if self._restarts else 0
        key = (info.st_mtime_ns, info.st_size)
        if self._restarts is None or self._restarts[0] != key:
            try:
                with self.journal.open("rb") as handle:
                    n = sum(1 for line in handle if line.strip())
            except OSError:
                return self._restarts[1] if self._restarts else 0
            self._restarts = (key, n)
        return self._restarts[1]
