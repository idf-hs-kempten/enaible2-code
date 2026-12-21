from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from enaible2_gui.hardware.shaker_process import ShakerProcess

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="The Jetson shaker helper uses POSIX signals and pipes"
)

HELPER = [sys.executable, "-m", "enaible2_gui.hardware.shaker_process", "--backend", "mock"]
SRC = str(Path(__file__).resolve().parents[1] / "src")


def wait(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def level(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def start_helper(state: Path, *extra: str) -> subprocess.Popen[bytes]:
    env = dict(os.environ, PYTHONPATH=SRC)
    proc = subprocess.Popen(
        [*HELPER, "--mock-state-file", str(state), *extra],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == b"ready"
    return proc


def send(proc: subprocess.Popen[bytes], line: str) -> str:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line.encode() + b"\n")
    proc.stdin.flush()
    return proc.stdout.readline().decode().strip()


def test_duration_is_bounded_by_the_helper_itself(tmp_path):
    state = tmp_path / "pin"
    proc = start_helper(state, "--max-on-s", "0.3")
    try:
        assert send(proc, "on 100") == "ok 1" and level(state) == "1"
        started = time.monotonic()
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == b"trip"  # nobody said "off"
        assert level(state) == "0" and time.monotonic() - started < 2.0
        assert send(proc, "on -1").startswith("err") and level(state) == "0"
    finally:
        proc.kill()
        proc.wait()


def test_closing_the_channel_switches_off_at_once(tmp_path):
    state = tmp_path / "pin"
    proc = start_helper(state)
    assert send(proc, "on 9") == "ok 1" and level(state) == "1"
    assert proc.stdin is not None
    proc.stdin.close()
    assert proc.wait(timeout=2) == 0
    assert level(state) == "0"


def test_parent_death_switches_off_at_once(tmp_path):
    state = tmp_path / "pin"
    parent_code = (
        "import os, subprocess, sys, time\n"
        f"p = subprocess.Popen({[*HELPER, '--mock-state-file', str(state)]!r}, stdin=subprocess.PIPE, stdout=subprocess.PIPE)\n"
        "assert p.stdout.readline().strip() == b'ready'\n"
        "p.stdin.write(b'on 9\\n'); p.stdin.flush()\n"
        "assert p.stdout.readline().strip() == b'ok 1'\n"
        "print(p.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code], stdout=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=SRC)
    )
    assert parent.stdout is not None
    helper_pid = int(parent.stdout.readline())
    assert level(state) == "1"
    parent.send_signal(signal.SIGKILL)
    parent.wait()
    assert wait(lambda: level(state) == "0", 2.0)

    def gone() -> bool:
        try:
            os.kill(helper_pid, 0)
        except ProcessLookupError:
            return True
        return False

    assert wait(gone, 3.0)


def test_shaker_process_switches_and_reports_a_dead_helper(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", SRC)
    monkeypatch.setattr("enaible2_gui.hardware.shaker_process.RESTART_INTERVAL_S", 0.1)
    state = tmp_path / "pin"
    shaker = ShakerProcess(backend="mock", pin=23, duration_s=0.1, guard_s=0.1, mock_state_file=str(state))
    faults = []
    shaker.add_listener(lambda: faults.append(shaker.fault))
    try:
        assert shaker.fault == "" and shaker.limit_s == 0.2
        shaker.on()
        assert shaker.is_on and level(state) == "1"
        shaker.off()
        assert not shaker.is_on and level(state) == "0"
        shaker.on()  # forgotten off(): the helper switches off after limit_s
        assert wait(lambda: shaker.watchdog_trips == 1 and not shaker.is_on, 2.0)
        assert level(state) == "0"
        pid = shaker.pid
        assert pid is not None
        os.kill(pid, signal.SIGTERM)  # helper dies: a fault, then a new helper
        assert wait(lambda: "exited" in "".join(faults), 3.0)
        assert wait(lambda: shaker.fault == "" and shaker.pid not in (None, pid), 5.0)
        shaker.on()
        assert shaker.is_on
    finally:
        shaker.stop()
    assert level(state) == "0"
