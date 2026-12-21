"""GPIO outputs: shaker relay and the three traffic-light lamps.

BOARD pin numbering, active-low relays. `MockGpio` stands in on development machines.
"""

from __future__ import annotations

import atexit
import logging
import signal
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)

CHANNELS = ("shaker", "red", "orange", "green")
LIGHT_CHANNELS = ("red", "orange", "green")


class GpioBase(ABC):
    """Outputs with a fault state that follows the hardware.

    Listeners hear every change of `fault`, on the writing thread, outside the lock.
    """

    kind: str = "base"

    def __init__(self, channels: tuple[str, ...] = CHANNELS) -> None:
        self._lock = threading.Lock()
        self._state = dict.fromkeys(channels, False)
        self._wanted = dict(self._state)
        self._init_fault = ""
        self._write_faults: dict[str, str] = {}
        self._listeners: list[Callable[[], None]] = []

    @abstractmethod
    def _write(self, channel: str, on: bool) -> None: ...

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(self._state)

    def _fault_text(self) -> str:
        parts = [self._init_fault, *(self._write_faults[c] for c in self._state if c in self._write_faults)]
        return " · ".join(p for p in parts if p)

    @property
    def fault(self) -> str:
        """Non-empty when the outputs cannot be relied on (init or write failed)."""
        with self._lock:
            return self._fault_text()

    @fault.setter
    def fault(self, text: str) -> None:
        with self._lock:
            before = self._fault_text()
            self._init_fault = text
            changed = self._fault_text() != before
        if changed:
            self._notify()

    @property
    def has_write_fault(self) -> bool:
        with self._lock:
            return bool(self._write_faults)

    def add_listener(self, listener: Callable[[], None]) -> None:
        """``listener()`` after every change of ``fault``."""
        self._listeners.append(listener)

    def _notify(self) -> None:
        for listener in list(self._listeners):
            try:
                listener()
            except Exception:
                log.exception("GPIO state listener failed")

    def set(self, channel: str, on: bool) -> None:
        if channel not in self._state:
            raise ValueError(f"unknown GPIO channel {channel!r}")
        with self._lock:
            before = self._fault_text()
            self._wanted[channel] = on
            try:
                self._write(channel, on)
            except Exception as exc:
                if channel not in self._write_faults:  # the retry every second stays quiet
                    log.exception("GPIO write error (%s)", channel)
                self._write_faults[channel] = f"GPIO write error ({channel}): {exc}"
            else:
                self._state[channel] = on
                if self._write_faults.pop(channel, None) is not None:
                    log.warning("GPIO %s switches again; fault cleared", channel)
            changed = self._fault_text() != before
        if changed:
            self._notify()

    def retry_failed(self) -> None:
        """Write the wanted level of every channel whose last write failed again."""
        with self._lock:
            failed = {c: self._wanted[c] for c in self._write_faults}
        for channel, on in failed.items():
            self.set(channel, on)

    def set_lights(self, red: bool, orange: bool, green: bool) -> None:
        self.set("red", red)
        self.set("orange", orange)
        self.set("green", green)

    def get(self, channel: str) -> bool:
        with self._lock:
            return self._state[channel]

    def snapshot(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._state)

    def all_off(self) -> None:
        """Safe to call any number of times, from any thread, also after cleanup."""
        for channel in self.channels:
            try:
                self.set(channel, False)
            except Exception:
                log.exception("Switching off %s failed", channel)

    def cleanup(self) -> None:
        self.all_off()


class MockGpio(GpioBase):
    """No GPIO (development PC): records the outputs and reports changes."""

    kind = "mock"

    def __init__(
        self, on_change: Callable[[str, bool], None] | None = None, channels: tuple[str, ...] = CHANNELS
    ) -> None:
        super().__init__(channels)
        self._on_change = on_change
        self.history: list[tuple[str, bool]] = []
        self.failing: set[str] = set()
        """Channels whose writes fail (tests: a relay board that stops answering)."""

    def _write(self, channel: str, on: bool) -> None:
        if channel in self.failing:
            raise OSError("simulated write error")
        if self._state.get(channel) != on:
            self.history.append((channel, on))
            log.debug("MockGpio: %s %s", channel, "ON" if on else "OFF")
            if self._on_change is not None:
                self._on_change(channel, on)


class JetsonGpio(GpioBase):
    """Relays via Jetson.GPIO. Only its own channels are set up and cleaned up, since another
    process owns the shaker pin.
    """

    kind = "jetson"

    def __init__(
        self, pins: dict[str, int], active_low: bool = True, channels: tuple[str, ...] = CHANNELS
    ) -> None:
        super().__init__(channels)
        from Jetson import GPIO

        self._GPIO = GPIO
        self._pins = {c: pins[c] for c in channels}
        self._active_low = active_low
        self._cleaned_up = False
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        off = GPIO.HIGH if active_low else GPIO.LOW
        for channel in channels:
            GPIO.setup(self._pins[channel], GPIO.OUT, initial=off)

    def _write(self, channel: str, on: bool) -> None:
        if self._cleaned_up:
            return
        g = self._GPIO
        level_on, level_off = (g.LOW, g.HIGH) if self._active_low else (g.HIGH, g.LOW)
        g.output(self._pins[channel], level_on if on else level_off)

    def cleanup(self) -> None:
        if self._cleaned_up:
            return
        self.all_off()
        self._cleaned_up = True
        try:
            self._GPIO.cleanup(list(self._pins.values()))
        except Exception:
            log.exception("GPIO cleanup failed")


def gpio_pins(settings: Any) -> dict[str, int]:
    """BOARD pins of all channels from ``AppConfig.gpio``."""
    return {
        "shaker": settings.shaker_pin,
        "red": settings.red_pin,
        "orange": settings.orange_pin,
        "green": settings.green_pin,
    }


def create_gpio(settings: Any, channels: tuple[str, ...] = CHANNELS) -> GpioBase:
    """``settings`` is ``AppConfig.gpio``. Never raises: a failed init on the Jetson gives
    a ``MockGpio`` with ``fault`` set, so the GUI shows the fault instead of dying."""
    pins = gpio_pins(settings)
    kind = settings.backend
    reason = ""
    if kind == "auto":
        try:
            import Jetson.GPIO  # noqa: F401

            kind = "jetson"
        except Exception as exc:
            kind = "mock"
            import platform

            if platform.machine() == "aarch64":
                reason = f"Jetson.GPIO not available: {exc}"
                log.error("%s; shaker and traffic light will NOT switch", reason)
            else:
                log.info("No Jetson.GPIO (%s); using MockGpio", exc)
    if kind == "jetson":
        try:
            return JetsonGpio(pins, active_low=settings.active_low, channels=channels)
        except Exception as exc:
            reason = f"GPIO initialization failed: {exc}"
            log.exception("GPIO initialization failed")
    gpio = MockGpio(channels=channels)
    gpio.fault = reason
    return gpio


class Shaker:
    """The shaker relay with a watchdog that switches it off after `limit_s`, whatever the
    caller does.
    """

    def __init__(
        self,
        gpio: GpioBase,
        duration_s: float = 0.5,
        guard_s: float = 0.5,
        timer_factory: Callable[[float, Callable[[], None]], Any] | None = None,
    ) -> None:
        self._gpio = gpio
        self._duration_s = duration_s
        self._guard_s = guard_s
        self._timer_factory = timer_factory or threading.Timer
        self._lock = threading.Lock()
        self._timer: Any = None
        self.watchdog_trips = 0

    @property
    def limit_s(self) -> float:
        return self._duration_s + self._guard_s

    def set_duration(self, duration_s: float) -> None:
        self._duration_s = float(duration_s)

    @property
    def is_on(self) -> bool:
        return self._gpio.get("shaker")

    def on(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = self._timer_factory(self.limit_s, self._watchdog)
            self._timer.daemon = True
            self._gpio.set("shaker", True)
            self._timer.start()

    def off(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        self._gpio.set("shaker", False)

    def _watchdog(self) -> None:
        if self._gpio.get("shaker"):
            self.watchdog_trips += 1
            log.error("Shaker watchdog: forced off after %.2f s", self.limit_s)
        self._gpio.set("shaker", False)
        with self._lock:
            self._timer = None


_hooks_installed: list[GpioBase] = []


def install_safety_hooks(gpio: GpioBase) -> None:
    """Switch all outputs off on exit and on SIGTERM, SIGINT and SIGHUP, then chain to the
    previous handler.
    """
    if gpio in _hooks_installed:
        return
    _hooks_installed.append(gpio)
    atexit.register(gpio.cleanup)

    def _make(previous: Any) -> Callable[[int, Any], None]:
        def handler(signum: int, frame: Any) -> None:
            try:
                gpio.all_off()
            finally:
                if callable(previous):
                    previous(signum, frame)
                elif previous == signal.SIG_DFL:
                    signal.signal(signum, signal.SIG_DFL)
                    signal.raise_signal(signum)

        return handler

    signals = [signal.SIGTERM, signal.SIGINT]
    if hasattr(signal, "SIGHUP"):  # not on Windows
        signals.append(signal.SIGHUP)

    for sig in signals:
        try:
            signal.signal(sig, _make(signal.getsignal(sig)))
        except (ValueError, OSError):  # not in the main thread / unsupported
            log.debug("Cannot install signal handler %s", sig)
