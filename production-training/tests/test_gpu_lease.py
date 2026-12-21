"""The GPU belongs to the job: `training.lock`, then `inference.lock`."""

from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import wait_stage, wait_status
from test_runner import request

from enaible2_core.station import gpu as gpu_locks
from training import procs
from training.commands import Command
from training.runner import GPU_WAIT_DETAIL, Runner
from training.settings import Settings
from training.store import JobStore


@pytest.fixture
def locks(tmp_path: Path) -> Path:
    directory = tmp_path / "gpu"
    directory.mkdir()
    return directory


def _runner(settings: Settings) -> tuple[Runner, JobStore]:
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    runner.start()
    return runner, store


def _held(locks: Path) -> tuple[bool, bool]:
    return (
        gpu_locks.is_held(locks / gpu_locks.TRAINING_LOCK),
        gpu_locks.is_held(locks / gpu_locks.INFERENCE_LOCK),
    )


def _wait(condition: object, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():  # type: ignore[operator]
            return
        time.sleep(0.02)
    raise AssertionError("condition never met")


def _open_fds(pid: int) -> set[str]:
    found = set()
    for link in Path(f"/proc/{pid}/fd").iterdir():
        try:
            found.add(str(link.readlink()))
        except OSError:
            continue
    return found


def test_a_job_holds_both_locks_from_start_to_end(settings: Settings, locks: Path) -> None:
    runner, store = _runner(replace(settings, gpu_lock_dir=locks))
    try:
        assert _held(locks) == (False, False)
        state, _ = runner.create(request())
        assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
        _wait(lambda: _held(locks) == (False, False))
    finally:
        runner.stop()
        store.close()


def test_every_stage_process_inherits_the_locks(settings: Settings, locks: Path) -> None:
    slow = replace(settings, gpu_lock_dir=locks, fake_stage_seconds=60.0)
    runner, store = _runner(slow)
    try:
        state, _ = runner.create(request())
        wait_stage(runner, state.job_id, "sprites")
        _wait(lambda: bool(store.orphans()))
        pgid = store.orphans()[0][1]
        held = _open_fds(pgid)
        assert str(locks / gpu_locks.TRAINING_LOCK) in held
        assert str(locks / gpu_locks.INFERENCE_LOCK) in held
        for fd in runner._lease.fds:  # as the kernel does when the service dies
            os.close(fd)
        runner._lease.training = runner._lease.inference = None
        assert _held(locks) == (True, True), "the stage alone keeps holding the locks"
        runner.cancel(state.job_id)
        assert wait_status(runner, state.job_id, {"cancelled"}, timeout=15) == "cancelled"
        _wait(lambda: _held(locks) == (False, False))
    finally:
        runner.stop()
        store.close()


def test_the_job_waits_for_the_inference_and_shows_it(settings: Settings, locks: Path) -> None:
    inference = gpu_locks.try_lock(locks / gpu_locks.INFERENCE_LOCK)
    assert inference is not None
    runner, store = _runner(replace(settings, gpu_lock_dir=locks))
    try:
        state, _ = runner.create(request())
        _wait(lambda: (store.get(state.job_id) or state).detail == GPU_WAIT_DETAIL)
        waiting = runner.get(state.job_id)
        assert waiting is not None and waiting.status == "running"
        assert waiting.stages[0].detail == GPU_WAIT_DETAIL
        assert waiting.stages[0].status == "pending", "no stage started yet"
        assert gpu_locks.is_held(locks / gpu_locks.TRAINING_LOCK), "training.lock first, then waiting"
        assert runner.live_problem() is None, "the heartbeat continues while waiting"
        gpu_locks.release(inference)  # inference has unloaded
        assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
        final = store.get(state.job_id)
        assert final is not None and all(s.detail != GPU_WAIT_DETAIL for s in final.stages)
    finally:
        runner.stop()
        store.close()


def test_a_job_fails_clearly_when_the_inference_never_lets_go(settings: Settings, locks: Path) -> None:
    inference = gpu_locks.try_lock(locks / gpu_locks.INFERENCE_LOCK)
    runner, store = _runner(replace(settings, gpu_lock_dir=locks, gpu_lock_wait_s=0.5))
    try:
        state, _ = runner.create(request())
        assert wait_status(runner, state.job_id, {"failed"}) == "failed"
        final = store.get(state.job_id)
        assert final is not None and final.error is not None
        assert "did not release the GPU" in final.error
        _wait(lambda: not gpu_locks.is_held(locks / gpu_locks.TRAINING_LOCK))
    finally:
        gpu_locks.release(inference)
        runner.stop()
        store.close()


def test_cancel_while_waiting_for_the_gpu(settings: Settings, locks: Path) -> None:
    inference = gpu_locks.try_lock(locks / gpu_locks.INFERENCE_LOCK)
    runner, store = _runner(replace(settings, gpu_lock_dir=locks))
    try:
        state, _ = runner.create(request())
        _wait(lambda: (store.get(state.job_id) or state).detail == GPU_WAIT_DETAIL)
        assert runner.cancel(state.job_id).status in {"running", "cancelled"}
        assert wait_status(runner, state.job_id, {"cancelled"}, timeout=10) == "cancelled"
        _wait(lambda: not gpu_locks.is_held(locks / gpu_locks.TRAINING_LOCK))
        assert gpu_locks.is_held(locks / gpu_locks.INFERENCE_LOCK), "the inference lock stays with inference"
    finally:
        gpu_locks.release(inference)
        runner.stop()
        store.close()


def test_a_real_job_without_the_lock_dir_fails_and_a_fake_one_runs(
    settings: Settings, tmp_path: Path
) -> None:
    missing = tmp_path / "no-gpu-locks"
    runner, store = _runner(replace(settings, gpu_lock_dir=missing))
    try:
        state, _ = runner.create(request())
        assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    finally:
        runner.stop()
        store.close()
    real = replace(settings, gpu_lock_dir=missing, fake_stages=False, work_dir=tmp_path / "work2")
    runner, store = _runner(real)
    try:
        state, _ = runner.create(request("job-00000002"))
        assert wait_status(runner, state.job_id, {"failed"}) == "failed"
        final = store.get(state.job_id)
        assert final is not None and "GPU locks missing" in (final.error or "")
    finally:
        runner.stop()
        store.close()


def test_procs_pass_the_lock_descriptors(tmp_path: Path, locks: Path) -> None:
    fd = gpu_locks.try_lock(locks / gpu_locks.TRAINING_LOCK)
    assert fd is not None
    try:
        check = Command(
            argv=(sys.executable, "-c", f"import os; os.fstat({fd})"),
            cwd=tmp_path,
            label="fd",
        )
        outcome = procs.run(
            check,
            tmp_path / "a.log",
            env=dict(os.environ),
            timeout_s=30,
            cancel=threading.Event(),
            pass_fds=(fd,),
        )
        assert outcome.ok
        without = procs.run(
            check, tmp_path / "b.log", env=dict(os.environ), timeout_s=30, cancel=threading.Event()
        )
        assert not without.ok, "without pass_fds the child inherits nothing"
    finally:
        gpu_locks.release(fd)
