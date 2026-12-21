"""Run stage processes in their own process group, with log, timeout, stall detection and cancel."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from training.commands import Command


@dataclass(frozen=True)
class Outcome:
    returncode: int | None
    seconds: float
    timed_out: bool = False
    cancelled: bool = False
    stalled: bool = False
    stopped: str | None = None  # reason returned by watch(), e.g. disk full
    stall_info: str | None = None

    @property
    def ok(self) -> bool:
        return (
            self.returncode == 0
            and not self.timed_out
            and not self.cancelled
            and not self.stalled
            and self.stopped is None
        )


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_group(pgid: int, *, grace_s: float = 20.0, leader: subprocess.Popen[bytes] | None = None) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if leader is not None and leader.poll() is None:
            time.sleep(0.1)
            continue
        if not group_alive(pgid):
            break
        time.sleep(0.1)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    if leader is not None:
        with contextlib.suppress(subprocess.TimeoutExpired):
            leader.wait(timeout=10)


def run(
    command: Command,
    log_file: Path,
    *,
    env: dict[str, str],
    timeout_s: float,
    cancel: threading.Event,
    grace_s: float = 20.0,
    on_start: Callable[[int], None] | None = None,
    poll_s: float = 0.25,
    stall_s: float | None = None,
    watch: Callable[[], str | None] | None = None,
    watch_every_s: float = 60.0,
    beat: Callable[[], None] | None = None,
    pass_fds: tuple[int, ...] = (),
    progress_paths: Callable[[], Iterable[Path]] | None = None,
    scan_every_s: float = 60.0,
) -> Outcome:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with log_file.open("ab") as log:
        header = (
            f"\n===== {datetime.now().isoformat(timespec='seconds')} {command.label or ''}\n"
            f"$ (cd {command.cwd} && {command})\n"
        )
        log.write(header.encode())
        log.flush()
        process = subprocess.Popen(
            list(command.argv),
            cwd=str(command.cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=pass_fds,
        )
        pgid = process.pid
        if on_start is not None:
            on_start(pgid)
        timed_out = cancelled = stalled = False
        stopped: str | None = None
        stall_info: str | None = None
        # Progress counts from the start of this run, not from an older log.
        progress_at = time.monotonic()
        last_mtime = _mtime(log_file)
        log_at = progress_at
        watched_at = time.monotonic()
        scanned_at = time.monotonic()
        last_file = newest_file(progress_paths()) if progress_paths is not None else None
        file_at = progress_at
        while True:
            if beat is not None:
                beat()
            try:
                process.wait(timeout=poll_s)
                break
            except subprocess.TimeoutExpired:
                pass
            moment = time.monotonic()
            mtime = _mtime(log_file)
            if mtime != last_mtime:
                last_mtime, progress_at, log_at = mtime, moment, moment
            if progress_paths is not None and moment - scanned_at >= scan_every_s:
                scanned_at = moment
                found = newest_file(progress_paths())
                if found is not None and found != last_file:
                    last_file, progress_at, file_at = found, moment, moment
            if cancel.is_set():
                cancelled = True
            elif moment - started > timeout_s:
                timed_out = True
            elif stall_s is not None and moment - progress_at > stall_s:
                stalled = True
                stall_info = f"log last changed {(moment - log_at) / 60:.0f} min ago" + (
                    f", newest file {last_file[1]} {(moment - file_at) / 60:.0f} min ago"
                    if last_file is not None
                    else ", no file in the work directory"
                    if progress_paths is not None
                    else ""
                )
            elif watch is not None and moment - watched_at >= watch_every_s:
                watched_at = moment
                stopped = watch()
            if cancelled or timed_out or stalled or stopped:
                kill_group(pgid, grace_s=grace_s, leader=process)
                break
        # Also after a regular exit, so no children of the group are left behind.
        if group_alive(pgid):
            kill_group(pgid, grace_s=min(grace_s, 5.0))
        seconds = time.monotonic() - started
        tail = f"===== end: exit {process.returncode} after {seconds:.1f} s"
        if timed_out:
            tail += f" (timeout of {timeout_s:.0f} s exceeded)"
        if cancelled:
            tail += " (cancelled)"
        if stalled:
            tail += f" (no progress for {stall_s:.0f} s)"
        if stopped:
            tail += f" ({stopped})"
        log.write((tail + "\n").encode())
    return Outcome(
        process.returncode,
        seconds,
        timed_out=timed_out,
        cancelled=cancelled,
        stalled=stalled,
        stopped=stopped,
        stall_info=stall_info,
    )


def newest_file(paths: Iterable[Path], *, limit: int = 200_000) -> tuple[float, str] | None:
    """(mtime, path) of the newest file under `paths`, scanning at most `limit` entries."""
    best: tuple[float, str] | None = None
    seen = 0
    stack = [Path(p) for p in paths]
    while stack and seen < limit:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            seen += 1
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    mtime = entry.stat(follow_symlinks=False).st_mtime
                    if best is None or mtime > best[0]:
                        best = (mtime, entry.path)
            except OSError:
                continue
    return best


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def tail_lines(path: Path, lines: int = 20, *, max_bytes: int = 256 * 1024) -> list[str]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            data = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return data.splitlines()[-lines:]


def pool_fit_cause(report: Path | None) -> str | None:
    """The failure cause from pool_fit_report.json, which the pool fit writes even on failure."""
    if report is None:
        return None
    try:
        payload = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    status, error = payload.get("status"), payload.get("error")
    detail = f": {str(error).strip()[:300]}" if error else ""
    if status == "fit-failed":
        return f"the thresholds could not be fitted (fit-failed){detail}"
    if status == "error":
        return f"error in the fit{detail}"
    return None


STALLED = "Stage made no progress"

KNOWN_CAUSES: tuple[tuple[str, str], ...] = (
    ("CUDA out of memory", "not enough GPU memory (CUDA out of memory)"),
    ("OutOfMemoryError", "not enough GPU memory"),
    ("No space left on device", "disk full"),
    ("unable to allocate shared memory", "/dev/shm too small (raise shm_size in the compose file)"),
    ("Expected a torch.device with a specified index", "CUDA device passed without an index"),
    ("No module named", "module missing in the image"),
)


def explain(
    stage: str, outcome: Outcome, log_file: Path, *, label: str = "", report: Path | None = None
) -> str:
    """One sentence for the GUI, followed by the last log lines."""
    where = f"{stage}{f' ({label})' if label else ''}"
    lines = tail_lines(log_file, 15)
    text = "\n".join(lines)
    if outcome.stalled:
        head = f"{STALLED}: {where}; the log stood still and the process group was ended"
    elif outcome.stopped:
        head = f"Stage {where}: {outcome.stopped}"
    elif outcome.timed_out:
        head = f"Stage {where}: timeout exceeded"
    elif outcome.returncode is not None and outcome.returncode < 0:
        number = -outcome.returncode
        name = signal.Signals(number).name if number in signal.Signals._value2member_map_ else number
        head = f"Stage {where}: killed by signal {name}"
        if number == signal.SIGKILL:
            head += " (often the OOM killer, container memory)"
    elif stage == "pool_fit" and (cause := pool_fit_cause(report)):
        head = f"Pool fit failed (exit {outcome.returncode}): {cause}"
    else:
        head = f"Stage {where}: exit {outcome.returncode}"
    if outcome.stalled and outcome.stall_info:
        head += f" ({outcome.stall_info})"
    # After a stall the log ends with the effects of our own SIGTERM, so it names no cause.
    for needle, cause in () if outcome.stalled else KNOWN_CAUSES:
        if needle in text:
            head += f": {cause}"
            break
    return head + ("\n--- last log lines ---\n" + text if text else "")
