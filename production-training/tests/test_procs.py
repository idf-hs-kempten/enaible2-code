"""Process groups: cancel reaches the children, timeouts apply, failures are explained."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

from training import procs
from training.commands import Command

SPAWNER = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
print("CHILDPID", child.pid, flush=True)
time.sleep(120)
"""


def _child_pid(log: Path) -> int:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        for line in log.read_text().splitlines() if log.exists() else []:
            if line.startswith("CHILDPID "):
                return int(line.split()[1])
        time.sleep(0.05)
    raise AssertionError("child process never started")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie counts as dead
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


def test_cancel_kills_the_whole_group(tmp_path: Path) -> None:
    log = tmp_path / "stage.log"
    cancel = threading.Event()
    result: list[procs.Outcome] = []
    command = Command((sys.executable, "-c", SPAWNER), tmp_path)
    thread = threading.Thread(
        target=lambda: result.append(
            procs.run(command, log, env=dict(os.environ), timeout_s=300, cancel=cancel, grace_s=2)
        )
    )
    thread.start()
    child = _child_pid(log)
    cancel.set()
    thread.join(timeout=20)
    assert result and result[0].cancelled and not result[0].ok
    deadline = time.monotonic() + 5
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _alive(child), "the child is still alive"
    assert "cancelled" in log.read_text()


def test_timeout_is_enforced(tmp_path: Path) -> None:
    log = tmp_path / "t.log"
    outcome = procs.run(
        Command((sys.executable, "-c", "import time; time.sleep(60)"), tmp_path),
        log,
        env=dict(os.environ),
        timeout_s=0.5,
        cancel=threading.Event(),
        grace_s=1,
    )
    assert outcome.timed_out and outcome.seconds < 10
    assert "timeout" in procs.explain("train", outcome, log)


def test_exit_codes_are_explained_with_the_log_tail(tmp_path: Path) -> None:
    log = tmp_path / "e.log"
    script = "print('torch.OutOfMemoryError: CUDA out of memory'); raise SystemExit(1)"
    outcome = procs.run(
        Command((sys.executable, "-c", script), tmp_path),
        log,
        env=dict(os.environ),
        timeout_s=30,
        cancel=threading.Event(),
    )
    assert outcome.returncode == 1
    text = procs.explain("train", outcome, log)
    assert "exit 1" in text and "GPU memory" in text and "CUDA out of memory" in text
    assert "OOM killer" in procs.explain("train", procs.Outcome(-9, 1.0), log)


def test_a_failed_pool_fit_names_the_cause_from_its_report(tmp_path: Path) -> None:
    log = tmp_path / "p.log"
    log.write_text("evidence: 54000 cases\n")
    report = tmp_path / "pool_fit_report.json"
    report.write_text(
        json.dumps({"status": "fit-failed", "error": "accept_target 0.00025 is unreachable on 54000 cases"})
    )
    text = procs.explain("pool_fit", procs.Outcome(2, 1.0), log, report=report)
    assert text.startswith("Pool fit failed (exit 2): the thresholds could not be fitted (fit-failed)")
    assert "unreachable" in text and "warn-only" not in text
    report.write_text(json.dumps({"status": "error", "error": "ValueError: 3 logit columns"}))
    assert "error in the fit: ValueError" in procs.explain(
        "pool_fit", procs.Outcome(1, 1.0), log, report=report
    )
    report.unlink()
    assert "Stage pool_fit: exit 2" in procs.explain("pool_fit", procs.Outcome(2, 1.0), log, report=report)


def test_a_silent_process_is_stopped_as_stalled(tmp_path: Path) -> None:
    log = tmp_path / "s.log"
    beats: list[float] = []
    outcome = procs.run(
        Command((sys.executable, "-c", "print('go', flush=True); import time; time.sleep(60)"), tmp_path),
        log,
        env=dict(os.environ),
        timeout_s=300,
        cancel=threading.Event(),
        grace_s=1,
        stall_s=1.0,
        beat=lambda: beats.append(time.monotonic()),
    )
    assert outcome.stalled and not outcome.ok and outcome.seconds < 20
    assert beats, "the wait loop beats"
    text = procs.explain("train", outcome, log)
    assert text.startswith(procs.STALLED) and "go" in text
    assert "no progress" in log.read_text()


def test_a_process_that_keeps_logging_is_not_stalled(tmp_path: Path) -> None:
    script = "import time\nfor i in range(12):\n    print(i, flush=True); time.sleep(0.25)"
    outcome = procs.run(
        Command((sys.executable, "-c", script), tmp_path),
        tmp_path / "ok.log",
        env=dict(os.environ),
        timeout_s=60,
        cancel=threading.Event(),
        stall_s=1.5,
    )
    assert outcome.ok and not outcome.stalled


def test_a_quiet_log_with_new_files_in_the_work_dir_is_not_stalled(tmp_path: Path) -> None:
    work = tmp_path / "04-train"
    work.mkdir()
    script = (
        "import time, pathlib\n"
        f"d = pathlib.Path({str(work)!r})\n"
        "for i in range(10):\n"
        "    (d / 'last.ckpt').write_text(str(i)); time.sleep(0.4)"
    )
    outcome = procs.run(
        Command((sys.executable, "-c", script), tmp_path),
        tmp_path / "quiet.log",
        env=dict(os.environ),
        timeout_s=60,
        cancel=threading.Event(),
        grace_s=1,
        stall_s=1.5,
        progress_paths=lambda: [work],
        scan_every_s=0.3,
    )
    assert outcome.ok and not outcome.stalled


def test_a_stall_names_the_age_of_log_and_newest_file(tmp_path: Path) -> None:
    work = tmp_path / "04-train"
    (work / "checkpoints").mkdir(parents=True)
    (work / "checkpoints" / "last.ckpt").write_text("old")
    outcome = procs.run(
        Command((sys.executable, "-c", "print('go', flush=True); import time; time.sleep(60)"), tmp_path),
        tmp_path / "s.log",
        env=dict(os.environ),
        timeout_s=300,
        cancel=threading.Event(),
        grace_s=1,
        stall_s=1.0,
        progress_paths=lambda: [work],
        scan_every_s=0.2,
    )
    assert outcome.stalled and outcome.stall_info is not None
    assert "log last changed" in outcome.stall_info and "last.ckpt" in outcome.stall_info
    text = procs.explain("train", outcome, tmp_path / "s.log")
    assert outcome.stall_info in text.splitlines()[0]


def test_a_stall_blames_no_cause_from_its_own_sigterm(tmp_path: Path) -> None:
    log = tmp_path / "t.log"
    log.write_text(
        "RuntimeError: DataLoader worker (pid 1) is killed by signal: Terminated.\nCUDA out of memory\n"
    )
    text = procs.explain(
        "train", procs.Outcome(1, 3600.0, stalled=True, stall_info="log last changed 60 min ago"), log
    )
    assert "GPU memory" not in text.splitlines()[0]


def test_newest_file_does_not_follow_symlinks(tmp_path: Path) -> None:
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "x").write_text("x")
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "root").symlink_to(tmp_path / "big")
    assert procs.newest_file([stage]) is None
    (stage / "a").write_text("a")
    found = procs.newest_file([stage])
    assert found is not None and found[1].endswith("/stage/a")


def test_the_watch_stops_the_group_with_its_reason(tmp_path: Path) -> None:
    calls: list[int] = []

    def watch() -> str | None:
        calls.append(1)
        return "disk full" if len(calls) >= 2 else None

    outcome = procs.run(
        Command((sys.executable, "-c", "import time; time.sleep(60)"), tmp_path),
        tmp_path / "w.log",
        env=dict(os.environ),
        timeout_s=300,
        cancel=threading.Event(),
        grace_s=1,
        watch=watch,
        watch_every_s=0.2,
    )
    assert outcome.stopped == "disk full" and not outcome.ok and outcome.seconds < 20
    assert "disk full" in procs.explain("sam3", outcome, tmp_path / "w.log")
