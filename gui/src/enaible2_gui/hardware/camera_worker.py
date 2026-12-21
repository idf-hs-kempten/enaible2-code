"""Camera thread: owns the camera, publishes frames, reconnects on loss.

No frame for `frame_timeout_s` is a camera fault. A driver call that hangs in-process
calls `on_hang`, which switches the outputs off and exits so systemd restarts the GUI.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from collections.abc import Callable
from typing import TypeVar

from enaible2_core.station.retry import Backoff

from .camera import CameraBase, CameraError, CameraParams, IncompleteFrameError
from .frames import Frame, FrameBus

log = logging.getLogger(__name__)

CameraState = str  # "connecting" | "connected" | "reconnecting" | "stopped"
StateListener = Callable[[str, str], None]

T = TypeVar("T")

RECONNECT_BACKOFF = Backoff(initial_s=1.0, factor=2.0, max_s=15.0, jitter=0.1)
GRAB_HANG_MARGIN_S = 2.0
WATCH_INTERVAL_S = 0.25


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera: CameraBase,
        bus: FrameBus,
        params: CameraParams,
        *,
        max_grab_failures: int = 10,
        on_state: StateListener | None = None,
        backoff: Backoff = RECONNECT_BACKOFF,
        frame_timeout_s: float = 5.0,
        open_timeout_s: float = 30.0,
        on_hang: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(name="camera", daemon=True)
        self._camera = camera
        self._bus = bus
        self._params = params
        self._max_failures = max_grab_failures
        self._on_state = on_state
        self._backoff = backoff
        self._stop_event = threading.Event()
        self._reconfigure = threading.Event()
        self._lock = threading.Lock()
        self._seq = 0
        self._frame_timeout_s = frame_timeout_s
        self._open_timeout_s = open_timeout_s
        self._on_hang = on_hang
        self._emit_lock = threading.Lock()
        self._busy: tuple[str, float, float] | None = None
        """(driver call, start, limit) while the worker is inside the camera driver."""
        self.hung = False
        self.state: CameraState = "connecting"
        self.detail = ""

    @property
    def camera(self) -> CameraBase:
        return self._camera

    def set_params(self, params: CameraParams) -> None:
        with self._lock:
            if params == self._params:
                return
            self._params = params
        self._reconfigure.set()

    def stop(self) -> None:
        self._stop_event.set()

    def start(self) -> None:
        super().start()
        threading.Thread(target=self._watch, name="camera-watch", daemon=True).start()

    def _emit(self, state: CameraState, detail: str = "") -> None:
        with self._emit_lock:
            if state == self.state and detail == self.detail:
                return
            self.state, self.detail = state, detail
        if self._on_state is not None:
            try:
                self._on_state(state, detail)
            except Exception:
                log.exception("Camera state callback failed")

    def run(self) -> None:
        delays = self._backoff.delays()
        while not self._stop_event.is_set():
            with self._lock:
                params = self._params
            try:
                self._driver("open", functools.partial(self._camera.open, params), self._open_timeout_s)
                self._emit("connected", self._camera.kind)
                delays = self._backoff.delays()
                self._grab_loop(params)
            except Exception as exc:  # the worker must never die
                if self._stop_event.is_set():
                    break
                log.warning("Camera error: %s; retrying", exc)
                self._emit("reconnecting", str(exc))
                self._close()
                self._stop_event.wait(next(delays))
                continue
            # _grab_loop returned: stop requested or reconfiguration
            self._close()
        self._close()
        self._emit("stopped", "")

    def _close(self) -> None:
        self._driver("close", self._camera.close, self._open_timeout_s)

    def _driver(self, op: str, call: Callable[[], T], limit_s: float) -> T:
        """One call into the camera driver, watched by ``_watch``."""
        self._busy = (op, time.monotonic(), limit_s)
        try:
            return call()
        finally:
            self._busy = None

    def _watch(self) -> None:
        """Second thread: a driver call that does not return (``CameraWorker`` docstring)."""
        reported = False
        while not self._stop_event.wait(WATCH_INTERVAL_S):
            busy = self._busy
            if busy is None:
                reported = False
                continue
            op, started, limit_s = busy
            stuck = time.monotonic() - started
            if stuck < limit_s or reported:
                continue
            reported = True
            if self._camera.self_interrupting:
                log.error("Camera: %s stuck for %.0f s; killing the bridge", op, stuck)
                self._emit("reconnecting", f"Camera not responding ({op}, {stuck:.0f} s)")
                continue
            detail = f"Camera driver hung ({op}, {stuck:.0f} s); restarting the GUI"
            log.critical("%s", detail)
            self.hung = True
            self._emit("reconnecting", detail)
            if self._on_hang is not None:
                try:
                    self._on_hang(detail)
                except Exception:
                    log.exception("Camera hang handler failed")
            return

    def _grab_loop(self, params: CameraParams) -> None:
        fail_streak = 0
        grab_limit = max(self._frame_timeout_s, params.grab_timeout_ms / 1000 + GRAB_HANG_MARGIN_S)
        last_frame = time.monotonic()
        while not self._stop_event.is_set():
            if self._reconfigure.is_set():
                self._reconfigure.clear()
                log.info("Camera parameters changed; reconfiguring the camera")
                return
            try:
                rgb = self._driver("grab", lambda: self._camera.grab(params.grab_timeout_ms), grab_limit)
            except IncompleteFrameError:
                fail_streak += 1
            except CameraError:
                fail_streak += 1
            else:
                fail_streak = 0
                last_frame = time.monotonic()
                self._seq += 1
                self._bus.publish(Frame(seq=self._seq, ts_mono=last_frame, rgb=rgb))
                continue
            if fail_streak >= self._max_failures:
                raise CameraError(f"{fail_streak} frame errors in a row; connection lost?")
            if time.monotonic() - last_frame >= self._frame_timeout_s:
                raise CameraError(f"no frame for {self._frame_timeout_s:.0f} s")
