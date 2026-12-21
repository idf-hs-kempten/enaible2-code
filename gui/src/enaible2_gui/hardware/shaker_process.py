"""Shaker relay driven by a helper process, so it switches off even if the GUI hangs.

Protocol on stdin/stdout, one line each: `on <s>` (switch off after s seconds), `off`;
answers `ok 1`, `ok 0` or `err <text>`, plus unsolicited `ready` and `trip`.
The helper switches off and exits when stdin closes, the parent changes or on a
termination signal.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import queue
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

MAX_ON_S = 10.0
"""Upper limit of an ``on`` command: duration_s <= 5 s plus shaker_guard_s <= 5 s."""
POLL_S = 0.1
READY_TIMEOUT_S = 15.0
"""Start-up including the Jetson.GPIO import."""
ANSWER_TIMEOUT_S = 2.0
RESTART_INTERVAL_S = 2.0
STOP_TIMEOUT_S = 2.0


def _output(
    backend: str, pin: int, active_low: bool, state_file: str
) -> tuple[Callable[[bool], None], Callable[[], None]]:
    """(set(on), cleanup) of the shaker output."""
    if backend == "jetson":
        from Jetson import GPIO

        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        level_on, level_off = (GPIO.LOW, GPIO.HIGH) if active_low else (GPIO.HIGH, GPIO.LOW)
        GPIO.setup(pin, GPIO.OUT, initial=level_off)

        def set_jetson(on: bool) -> None:
            GPIO.output(pin, level_on if on else level_off)

        return set_jetson, lambda: GPIO.cleanup([pin])

    def set_mock(on: bool) -> None:
        # For tests: the level as a file ("1"/"0"), nothing else.
        if state_file:
            with Path(state_file).open("w", encoding="ascii") as fh:
                fh.write("1" if on else "0")
                fh.flush()
                os.fsync(fh.fileno())

    return set_mock, lambda: None


def helper_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shaker helper of the enaible2 GUI")
    parser.add_argument("--backend", choices=("jetson", "mock"), required=True)
    parser.add_argument("--pin", type=int, default=23)
    parser.add_argument("--active-low", type=int, default=1)
    parser.add_argument("--mock-state-file", default="")
    parser.add_argument("--parent", type=int, default=0)
    parser.add_argument("--max-on-s", type=float, default=MAX_ON_S, help="only below MAX_ON_S (tests)")
    args = parser.parse_args(argv)
    max_on_s = min(args.max_on_s, MAX_ON_S)
    parent = args.parent or os.getppid()

    def say(text: str) -> None:
        with contextlib.suppress(OSError):  # GUI gone: the loop ends via EOF/parent PID
            os.write(1, (text + "\n").encode("utf-8"))

    def stop_signal(signum: int, _frame: object) -> None:
        raise SystemExit(0)

    stop_signals = [signal.SIGTERM, signal.SIGINT]
    if sys.platform != "win32":
        stop_signals.append(signal.SIGHUP)  # does not exist on Windows
    for sig in stop_signals:
        signal.signal(sig, stop_signal)

    try:
        write, cleanup = _output(args.backend, args.pin, bool(args.active_low), args.mock_state_file)
        write(False)
    except Exception as exc:
        say(f"err cannot set up the shaker output: {exc}")
        return 1

    deadline: float | None = None
    off_pending = False
    """The last switch-off failed: retry on every loop."""

    def switch_off() -> bool:
        nonlocal off_pending
        try:
            write(False)
        except Exception:
            off_pending = True
            return False
        off_pending = False
        return True

    say("ready")
    buffer = b""
    try:
        while True:
            timeout = POLL_S
            if deadline is not None:
                timeout = max(0.0, min(timeout, deadline - time.monotonic()))
            ready, _, _ = select.select([0], [], [], timeout)
            if deadline is not None and time.monotonic() >= deadline:
                deadline = None
                switch_off()
                say("trip")
            if off_pending:
                switch_off()
            if os.getppid() != parent:
                break
            if not ready:
                continue
            chunk = os.read(0, 4096)
            if not chunk:
                break  # EOF: the GUI is gone or closed the pipe
            buffer += chunk
            while b"\n" in buffer:
                raw, _, buffer = buffer.partition(b"\n")
                words = raw.decode("utf-8", "replace").split()
                if not words:
                    continue
                if words[0] == "on" and len(words) == 2:
                    try:
                        seconds = min(float(words[1]), max_on_s)
                    except ValueError:
                        say("err invalid duration")
                        continue
                    if not seconds > 0:
                        say("err invalid duration")
                        continue
                    try:
                        write(True)
                    except Exception as exc:
                        switch_off()
                        say(f"err GPIO write error (shaker): {exc}")
                        continue
                    deadline = time.monotonic() + seconds
                    say("ok 1")
                elif words[0] == "off":
                    deadline = None
                    say("ok 0" if switch_off() else "err GPIO write error (shaker): switch-off failed")
                elif words[0] == "quit":
                    break
                else:
                    say("err unknown command")
    finally:
        for _ in range(5):
            if switch_off():
                break
            time.sleep(POLL_S)
        with contextlib.suppress(Exception):
            cleanup()
    return 0


class ShakerProcess:
    """Shaker via the helper process, with the same interface as `gpio.Shaker`.

    Errors are reported as `fault`; an exited helper is restarted every RESTART_INTERVAL_S.
    """

    def __init__(
        self,
        *,
        backend: str,
        pin: int,
        active_low: bool = True,
        duration_s: float = 0.5,
        guard_s: float = 0.5,
        mock_state_file: str = "",
        python: str = sys.executable,
    ) -> None:
        self._cmd = [
            python,
            "-m",
            "enaible2_gui.hardware.shaker_process",
            "--backend",
            backend,
            "--pin",
            str(pin),
            "--active-low",
            "1" if active_low else "0",
            "--parent",
            str(os.getpid()),
        ]
        if mock_state_file:
            self._cmd += ["--mock-state-file", mock_state_file]
        self._duration_s = float(duration_s)
        self._guard_s = float(guard_s)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._answers: queue.Queue[str] = queue.Queue()
        self._on = False
        self._fault = ""
        self._listeners: list[Callable[[], None]] = []
        self._stopping = threading.Event()
        self.watchdog_trips = 0
        with self._lock:
            self._start_locked()
        self._supervisor = threading.Thread(target=self._supervise, name="shaker-supervisor", daemon=True)
        self._supervisor.start()

    @property
    def limit_s(self) -> float:
        return min(self._duration_s + self._guard_s, MAX_ON_S)

    def set_duration(self, duration_s: float) -> None:
        self._duration_s = float(duration_s)

    @property
    def is_on(self) -> bool:
        return self._on

    @property
    def fault(self) -> str:
        return self._fault

    @property
    def pid(self) -> int | None:
        proc = self._proc
        return proc.pid if proc is not None else None

    def add_listener(self, listener: Callable[[], None]) -> None:
        self._listeners.append(listener)

    def on(self) -> None:
        self._command(f"on {self.limit_s:.3f}", on=True)

    def off(self) -> None:
        self._command("off", on=False)

    def stop(self) -> None:
        """End the helper: close stdin (it switches off), then SIGTERM, SIGKILL last."""
        self._stopping.set()
        with self._lock:
            self._end_locked()
        self._on = False

    def _set_fault(self, text: str) -> None:
        if text == self._fault:
            return
        if text:
            log.error("Shaker control: %s", text)
        else:
            log.warning("Shaker control OK again")
        self._fault = text
        for listener in list(self._listeners):
            try:
                listener()
            except Exception:
                log.exception("Shaker state listener failed")

    def _start_locked(self) -> bool:
        try:
            proc = subprocess.Popen(
                self._cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
            )
        except OSError as exc:
            self._set_fault(f"Shaker control cannot start: {exc}")
            return False
        self._proc = proc
        self._answers = queue.Queue()
        answers = self._answers
        threading.Thread(target=self._read, args=(proc, answers), name="shaker-read", daemon=True).start()
        threading.Thread(target=self._pump_stderr, args=(proc,), name="shaker-log", daemon=True).start()
        try:
            first = answers.get(timeout=READY_TIMEOUT_S)
        except queue.Empty:
            first = "err no answer at start-up"
        if first != "ready":
            self._end_locked()
            self._set_fault(f"Shaker control does not start: {first.removeprefix('err ')}")
            return False
        self._set_fault("")
        return True

    def _end_locked(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()  # EOF: the helper switches off and exits
            proc.wait(timeout=STOP_TIMEOUT_S)
        except Exception:
            try:
                proc.terminate()  # SIGTERM: switches off as well
                proc.wait(timeout=STOP_TIMEOUT_S)
            except Exception:
                proc.kill()

    def _read(self, proc: subprocess.Popen[bytes], answers: queue.Queue[str]) -> None:
        assert proc.stdout is not None
        for raw in iter(proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if line == "trip":
                self._on = False
                self.watchdog_trips += 1
                log.error("Shaker watchdog: switched off by the helper after %.2f s", self.limit_s)
            elif line:
                answers.put(line)
        answers.put("err shaker control exited")
        if self._proc is proc and not self._stopping.is_set():
            self._on = False
            self._set_fault(f"Shaker control exited (code {proc.poll()})")

    @staticmethod
    def _pump_stderr(proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        for raw in iter(proc.stderr.readline, b""):
            text = raw.decode("utf-8", "replace").rstrip()
            if text:
                log.warning("Shaker helper: %s", text)

    def _command(self, text: str, *, on: bool) -> None:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                if self._stopping.is_set():
                    return
                self._end_locked()
                if not on:
                    self._on = False  # without a helper the shaker is off
                    return
                if not self._start_locked():
                    return
                proc = self._proc
            assert proc is not None and proc.stdin is not None
            while not self._answers.empty():
                self._answers.get_nowait()
            try:
                proc.stdin.write((text + "\n").encode("utf-8"))
                proc.stdin.flush()
                answer = self._answers.get(timeout=ANSWER_TIMEOUT_S)
            except (OSError, ValueError):
                answer = "err shaker control unreachable"
            except queue.Empty:
                answer = "err shaker control not responding"
            if answer.startswith("ok "):
                self._on = answer == "ok 1"
                self._set_fault("")
                return
            self._on = False
            self._set_fault(answer.removeprefix("err ").strip())
            if "not responding" in answer or "unreachable" in answer:
                self._end_locked()  # the supervisor restarts it

    def _supervise(self) -> None:
        while not self._stopping.wait(RESTART_INTERVAL_S):
            proc = self._proc
            if proc is not None and proc.poll() is None:
                continue
            with self._lock:
                if self._stopping.is_set():
                    return
                if self._proc is None or self._proc.poll() is not None:
                    self._end_locked()
                    self._start_locked()


if __name__ == "__main__":
    sys.exit(helper_main())
