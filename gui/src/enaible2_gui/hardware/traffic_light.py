"""Traffic light: station state to lamp pattern, on its own thread.

Green OK, red NOK, orange for faults and waiting, all off when ready. Lamps never blink.
Faulty GPIO channels are rewritten every second until the hardware answers.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot

from .gpio import GpioBase

log = logging.getLogger(__name__)

RETRY_INTERVAL_MS = 1000


@dataclass(frozen=True)
class LampPattern:
    red: bool
    orange: bool
    green: bool


PATTERNS: dict[str, LampPattern] = {
    "off": LampPattern(False, False, False),
    "busy": LampPattern(False, True, False),
    "ok": LampPattern(False, False, True),
    "nok": LampPattern(True, False, False),
    "fault": LampPattern(False, True, False),
}

# Display state of the home screen → lamp pattern.
HOME_STATE_PATTERN: dict[str, str] = {
    "starting": "busy",
    "idle": "off",
    "blocked": "off",
    "nobag": "busy",  # orange: waiting for a bag selection, no inspection
    "remove": "busy",  # orange: remove the bag; the station arms again afterwards
    "noplate": "busy",  # orange: trigger not calibrated, nothing is detected
    "training": "busy",  # orange: training owns the GPU, no inspection
    "poweroff": "off",  # shutting down: all lamps off
    "checking": "busy",
    "ok": "ok",
    "nok": "nok",
    "fault": "fault",
}


def pattern_for_home_state(state: str) -> str:
    """Unknown states are treated as a fault, never as a verdict."""
    return HOME_STATE_PATTERN.get(state, "fault")


def lamps_at(pattern: str) -> tuple[bool, bool, bool]:
    """(red, orange, green) for a pattern."""
    p = PATTERNS.get(pattern, PATTERNS["fault"])
    return p.red, p.orange, p.green


class TrafficLight(QObject):
    """Applies a pattern to the GPIO. Call ``request(pattern)`` from any thread."""

    _requested = Signal(str)
    _test_requested = Signal()
    shutdown_blocking = Signal()
    """Emitted from another thread: ``shutdown`` runs in the light's thread, the caller waits."""
    patternChanged = Signal(str)

    def __init__(self, gpio: GpioBase) -> None:
        super().__init__()
        self._gpio = gpio
        self._pattern = "off"
        self._testing = False
        self._test_steps: list[tuple[str, int]] = []
        self._test_timer = QTimer(self)
        self._test_timer.setSingleShot(True)
        self._test_timer.timeout.connect(self._next_test_step)
        self._retry_timer = QTimer(self)
        self._retry_timer.setInterval(RETRY_INTERVAL_MS)
        self._retry_timer.timeout.connect(self._retry)
        self._requested.connect(self._apply_pattern)
        self.shutdown_blocking.connect(self.shutdown, Qt.ConnectionType.BlockingQueuedConnection)
        self._test_requested.connect(self._start_test)

    @property
    def pattern(self) -> str:
        return self._pattern

    @Slot()
    def start_retry(self) -> None:
        """In the light's own thread (``TrafficLightThread.start``)."""
        self._retry_timer.start()

    @Slot()
    def _retry(self) -> None:
        if self._gpio.has_write_fault:
            self._gpio.retry_failed()

    def request(self, pattern: str) -> None:
        self._requested.emit(pattern)

    def request_test(self) -> None:
        self._test_requested.emit()

    @Slot(str)
    def _apply_pattern(self, pattern: str) -> None:
        if pattern not in PATTERNS:
            pattern = "fault"
        changed = pattern != self._pattern
        self._pattern = pattern
        if self._testing:
            return
        self._write()
        if changed:
            self.patternChanged.emit(pattern)

    def _write(self) -> None:
        red, orange, green = lamps_at(self._pattern)
        self._gpio.set_lights(red, orange, green)

    @Slot()
    def _start_test(self) -> None:
        if self._testing:
            return
        self._testing = True
        self._test_steps = [("green", 1000), ("orange", 1000), ("red", 1000)]
        self._next_test_step()

    @Slot()
    def _next_test_step(self) -> None:
        if not self._test_steps:
            self._testing = False
            self._write()
            return
        lamp, ms = self._test_steps.pop(0)
        self._gpio.set_lights(lamp == "red", lamp == "orange", lamp == "green")
        self._test_timer.start(ms)

    @Slot()
    def shutdown(self) -> None:
        self._test_timer.stop()
        self._retry_timer.stop()
        self._gpio.set_lights(False, False, False)


class TrafficLightThread:
    """Owns the QThread the TrafficLight lives in."""

    def __init__(self, gpio: GpioBase) -> None:
        self.thread = QThread()
        self.thread.setObjectName("gpio")
        self.light = TrafficLight(gpio)
        self.light.moveToThread(self.thread)
        self._gpio = gpio

    def start(self) -> None:
        self.thread.start()
        QTimer.singleShot(0, self.light, self.light.start_retry)

    def stop(self) -> None:
        if self.thread.isRunning():
            # Timers belong to the light's thread: stop them there before it ends.
            self.light.shutdown_blocking.emit()
        self.thread.quit()
        self.thread.wait(2000)
        self._gpio.set_lights(False, False, False)
