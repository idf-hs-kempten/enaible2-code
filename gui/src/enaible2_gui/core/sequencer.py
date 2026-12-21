"""Capture sequencer: still 0, then per shake cycle shake with frames, settle, still.

After each still it waits up to `await_answer_s` for the answer before shaking again,
so a bag decided on a still is not shaken again. Takes an injectable clock.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .clock import Clock, RealClock

log = logging.getLogger(__name__)


class CameraFault(RuntimeError):
    """No fresh frame could be taken."""


class FrameSource(Protocol):
    def grab_fresh(self, timeout_s: float) -> np.ndarray:
        """A frame exposed after this call started. Raises ``CameraFault``."""
        ...


class ShakerLike(Protocol):
    def on(self) -> None: ...

    def off(self) -> None: ...


@dataclass(frozen=True)
class SequencePlan:
    shake_cycles: int
    images_during_shake: int
    duration_s: float
    capture_window_s: float
    settle_s: float
    max_shots: int | None = None
    """Truncate the plan (the server's ``max_shots``)."""

    @property
    def total_shots(self) -> int:
        n = 1 + self.shake_cycles * (self.images_during_shake + 1)
        return min(n, self.max_shots) if self.max_shots else n

    def kinds(self) -> list[str]:
        out = ["still"]
        for _ in range(self.shake_cycles):
            out += ["shake"] * self.images_during_shake + ["still"]
        return out[: self.total_shots]

    @classmethod
    def from_settings(
        cls, shaker: object, shake_cycles: int, images_during_shake: int, max_shots: int | None = None
    ) -> SequencePlan:
        return cls(
            shake_cycles=shake_cycles,
            images_during_shake=images_during_shake,
            duration_s=float(shaker.duration_s),  # type: ignore[attr-defined]
            capture_window_s=float(shaker.capture_window_s),  # type: ignore[attr-defined]
            settle_s=float(shaker.settle_s),  # type: ignore[attr-defined]
            max_shots=max_shots,
        )


@dataclass
class SequenceReport:
    shots: int = 0
    stopped: bool = False
    cancelled: bool = False


FrameCallback = Callable[[int, str, np.ndarray], None]
PhaseCallback = Callable[[str], None]


class CaptureSequencer:
    def __init__(
        self,
        frames: FrameSource,
        shaker: ShakerLike,
        *,
        clock: Clock | None = None,
        grab_timeout_s: float = 3.0,
    ) -> None:
        self._frames = frames
        self._shaker = shaker
        self._clock = clock or RealClock()
        self._grab_timeout = grab_timeout_s
        self._interrupt = threading.Event()
        self._gate = threading.Event()
        self._stopped = False
        self._cancelled = False

    def stop(self) -> None:
        """A decision arrived: end the sequence now (not an error)."""
        self._stopped = True
        self._interrupt.set()
        self._gate.set()

    def cancel(self) -> None:
        self._cancelled = True
        self._interrupt.set()
        self._gate.set()

    def proceed(self) -> None:
        """The last still was answered without a decision: shaking may start."""
        self._gate.set()

    @property
    def interrupted(self) -> bool:
        return self._interrupt.is_set()

    def _wait_until(self, t: float) -> bool:
        """Wait until clock time ``t``; ``True`` if interrupted."""
        remaining = t - self._clock.now()
        if remaining <= 0:
            return self._interrupt.is_set()
        return self._clock.wait(self._interrupt, remaining)

    def run(
        self,
        plan: SequencePlan,
        on_frame: FrameCallback,
        on_phase: PhaseCallback | None = None,
        *,
        await_answer_s: float | None = None,
    ) -> SequenceReport:
        report = SequenceReport()
        kinds = plan.kinds()
        phase = on_phase or (lambda _p: None)

        def take(kind: str) -> None:
            rgb = self._frames.grab_fresh(self._grab_timeout)
            index = report.shots
            report.shots += 1
            on_frame(index, kind, rgb)

        def still() -> None:
            # Cleared before the shot: only this still's answer may open the gate.
            self._gate.clear()
            phase("still")
            take("still")
            if await_answer_s is None or report.shots >= len(kinds) or self._interrupt.is_set():
                return
            phase("answer")
            if not self._clock.wait(self._gate, await_answer_s):
                log.warning(
                    "No answer for image %d after %.0f s, shaking anyway", report.shots - 1, await_answer_s
                )

        try:
            if self._interrupt.is_set():
                return report
            still()
            m = plan.images_during_shake
            for _cycle in range(plan.shake_cycles):
                if self._interrupt.is_set() or report.shots >= len(kinds):
                    break
                phase("shake")
                t0 = self._clock.now()
                self._shaker.on()
                shake_end = t0 + plan.duration_s
                events = [(shake_end, "off")]
                events += [(t0 + plan.capture_window_s * (k + 0.5) / m, "frame") for k in range(m)]
                events.sort(key=lambda e: (e[0], e[1] != "off"))
                shaker_on = True
                last_frame_t = t0
                try:
                    for t, what in events:
                        if self._wait_until(t):
                            break
                        if what == "off":
                            self._shaker.off()
                            shaker_on = False
                            shake_end = self._clock.now()
                        elif report.shots < len(kinds):
                            take("shake")
                            last_frame_t = self._clock.now()
                            if self._interrupt.is_set():
                                break
                finally:
                    if shaker_on:
                        self._shaker.off()
                        shake_end = min(shake_end, self._clock.now())
                if self._interrupt.is_set() or report.shots >= len(kinds):
                    break
                phase("settle")
                if self._wait_until(max(shake_end + plan.settle_s, last_frame_t)):
                    break
                still()
        finally:
            self._shaker.off()
            report.stopped = self._stopped
            report.cancelled = self._cancelled
        return report


class BusFrameSource:
    """``FrameSource`` over the camera's FrameBus: the next frame after the request."""

    def __init__(self, bus: object) -> None:
        self._bus = bus

    def grab_fresh(self, timeout_s: float) -> np.ndarray:
        bus = self._bus
        after = bus.latest_seq  # type: ignore[attr-defined]
        frame = bus.wait_for_next(after, timeout_s)  # type: ignore[attr-defined]
        if frame is None:
            raise CameraFault(f"No camera frame within {timeout_s:.1f} s")
        return frame.rgb
