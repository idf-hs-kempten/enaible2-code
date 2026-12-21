"""Run callables on the GUI thread (`post`) and blocking work on the thread pool (`run_task`)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal, Slot

log = logging.getLogger(__name__)


class _Dispatcher(QObject):
    _call = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self._call.connect(self._run, Qt.ConnectionType.QueuedConnection)

    @Slot(object)
    def _run(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception:
            log.exception("GUI callback failed")

    def post(self, fn: Callable[[], None]) -> None:
        try:
            self._call.emit(fn)
        except RuntimeError:  # shutting down: the GUI thread's object is gone
            log.debug("post() after shutdown discarded")


_dispatcher: _Dispatcher | None = None


def init_dispatcher() -> None:
    """Create the dispatcher on the GUI thread (called once after the QApplication)."""
    global _dispatcher
    if _dispatcher is None:
        _dispatcher = _Dispatcher()


def post(fn: Callable[[], None]) -> None:
    if _dispatcher is None:
        init_dispatcher()
    assert _dispatcher is not None
    _dispatcher.post(fn)


class _Task(QRunnable):
    def __init__(
        self,
        work: Callable[[], Any],
        on_done: Callable[[Any], None] | None,
        on_error: Callable[[BaseException], None] | None,
    ) -> None:
        super().__init__()
        self._work = work
        self._on_done = on_done
        self._on_error = on_error

    def run(self) -> None:
        try:
            result = self._work()
        except BaseException as exc:  # delivered, never raised into Qt
            if self._on_error is not None:
                err, error = self._on_error, exc  # ``exc`` is unbound after the block
                post(lambda: err(error))
            else:
                log.exception("background task failed")
            return
        if self._on_done is not None:
            done = self._on_done
            post(lambda: done(result))


def run_task(
    work: Callable[[], Any],
    on_done: Callable[[Any], None] | None = None,
    on_error: Callable[[BaseException], None] | None = None,
) -> None:
    QThreadPool.globalInstance().start(_Task(work, on_done, on_error))
