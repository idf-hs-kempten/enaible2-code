"""Self-healing: a stalled stage with one automatic resume, the disk guard, /health/live."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from conftest import NEW_CLASS, wait_stage, wait_status
from fastapi.testclient import TestClient

from enaible2_core.bundle import ClassEntry
from enaible2_core.station.api import JobCreate
from training import cleanup, procs
from training.models import JobStateOut
from training.runner import LIVE_S, Runner
from training.settings import Settings
from training.store import JobStore

MakeRunner = Callable[[Settings], Runner]


def request(job_id: str = "job-00000001") -> JobCreate:
    return JobCreate(job_id=job_id, new_classes=[ClassEntry(class_id=NEW_CLASS, part_number="100-001")])


@pytest.fixture
def make_runner(settings: Settings) -> Iterator[MakeRunner]:
    made: list[tuple[Runner, JobStore]] = []

    def make(changed: Settings) -> Runner:
        store = JobStore(changed.db_path)
        instance = Runner(changed, store)
        instance.start()
        made.append((instance, store))
        return instance

    yield make
    for instance, store in made:
        instance.stop()
        store.close()


# ------------------------------------------------------------------------ stall


def stalling(settings: Settings) -> Settings:
    limits = {stage: 0.0 for stage in settings.stall_s}
    return replace(settings, fake_stage_seconds=60.0, stall_s=limits | {"sprites": 1.0})


def test_a_stalled_stage_is_resumed_once_then_fails(settings: Settings, make_runner: MakeRunner) -> None:
    runner = make_runner(stalling(settings))
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"failed", "succeeded"}, timeout=90) == "failed"
    final = runner.get(state.job_id)
    assert final is not None and final.error is not None
    assert final.error.startswith(procs.STALLED) and "sprites" in final.error
    assert runner.store.stall_resumes(state.job_id) == 1, "exactly one automatic resume"
    assert {s.name: s.status for s in final.stages}["sprites"] == "failed"
    log = runner.log_text(state.job_id, None)
    assert log.count("no progress for") == 2, "two runs of the stage, both silent"


def test_a_restart_does_not_reset_the_stall_budget(settings: Settings, make_runner: MakeRunner) -> None:
    changed = stalling(settings)
    store = JobStore(changed.db_path)
    first = Runner(changed, store)
    first.start()
    state, _ = first.create(request())
    deadline = time.monotonic() + 60
    while store.stall_resumes(state.job_id) < 1 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert store.stall_resumes(state.job_id) == 1
    first.stop()
    store.close()

    second = make_runner(changed)
    recovered = second.get(state.job_id)
    assert recovered is not None and recovered.status == "interrupted"
    second.resume(state.job_id)
    assert wait_status(second, state.job_id, {"failed", "succeeded"}, timeout=90) == "failed"
    assert second.store.stall_resumes(state.job_id) == 1
    final = second.get(state.job_id)
    assert final is not None and final.error and final.error.startswith(procs.STALLED)


# ---------------------------------------------------------------------- disk guard


def old_job(runner: Runner, job_id: str, status: str) -> Path:
    runner.store.create(
        JobCreate(job_id=job_id, new_classes=[ClassEntry(class_id=NEW_CLASS)]),
        JobStateOut(job_id=job_id, status=status, created_at="2025-03-01T10:00:00+00:00"),  # type: ignore[arg-type]
    )
    big = runner.settings.jobs_dir / job_id / "06-train" / "run" / "last.ckpt"
    big.parent.mkdir(parents=True)
    big.write_bytes(b"x" * 1000)
    return big


def test_the_disk_guard_strips_finished_jobs_but_keeps_an_interrupted_one(
    settings: Settings, make_runner: MakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = replace(settings, stage_min_free_disk_gb=10.0)
    store = JobStore(changed.db_path)
    helper = Runner(changed, store)
    done = old_job(helper, "job-done0001", "succeeded")
    paused = old_job(helper, "job-paus0001", "interrupted")
    store.close()

    def free(path: Path) -> float:
        return 50.0 if (changed.jobs_dir / "job-done0001" / cleanup.STRIPPED_MARKER).exists() else 5.0

    monkeypatch.setattr(cleanup, "free_gb", free)
    runner = make_runner(changed)
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"failed", "succeeded", "interrupted"}) == "succeeded"
    assert not done.exists(), "the finished job was stripped"
    assert paused.exists(), "an interrupted job keeps its intermediate data"


def test_a_full_disk_interrupts_the_job_and_it_resumes(
    settings: Settings, make_runner: MakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    changed = replace(settings, stage_min_free_disk_gb=10.0, disk_check_s=0.2, fake_stage_seconds=3.0)
    space = {"free": 50.0}
    monkeypatch.setattr(cleanup, "free_gb", lambda path: space["free"])
    runner = make_runner(changed)
    state, _ = runner.create(request())
    wait_stage(runner, state.job_id, "sprites")
    space["free"] = 2.0
    assert wait_status(runner, state.job_id, {"interrupted", "failed", "succeeded"}) == "interrupted"
    stopped = runner.get(state.job_id)
    assert stopped is not None and stopped.detail and "disk full" in stopped.detail
    assert stopped.error is None and runner.store.active() is None
    assert {s.name: s.status for s in stopped.stages}["sprites"] == "pending"

    space["free"] = 50.0
    fast = replace(changed, fake_stage_seconds=0.02)
    runner.settings = fast
    runner.resume(state.job_id)
    assert wait_status(runner, state.job_id, {"failed", "succeeded"}) == "succeeded"


def test_a_full_disk_before_a_stage_interrupts_instead_of_failing(
    settings: Settings, make_runner: MakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cleanup, "free_gb", lambda path: 1.0)
    runner = make_runner(replace(settings, stage_min_free_disk_gb=10.0))
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"interrupted", "failed", "succeeded"}) == "interrupted"
    stopped = runner.get(state.job_id)
    assert stopped is not None and stopped.detail and "resumable" in stopped.detail


# ------------------------------------------------------------------------ /health/live


@pytest.fixture
def client(station: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for key, value in {
        "PTRAIN_STATION_ROOT": str(station),
        "PTRAIN_FAKE_STAGES": "1",
        "PTRAIN_FAKE_STAGE_SECONDS": "0.02",
        "PTRAIN_MIN_FREE_GB": "0",
        "PTRAIN_STAGE_MIN_FREE_GB": "0",
        "PTRAIN_SAM3_SHARDS": "2",
    }.items():
        monkeypatch.setenv(key, value)
    from app.server import app

    with TestClient(app) as test_client:
        yield test_client


def test_live_is_503_when_the_runner_is_dead_or_silent(client: TestClient) -> None:
    from app.server import state

    live = client.get("/health/live")
    assert live.status_code == 200 and live.json()["ok"] is True

    runner = state.runner
    assert runner is not None
    runner._beat_at = time.monotonic() - LIVE_S - 5  # the thread hangs without dying
    silent = client.get("/health/live")
    if silent.status_code == 200:  # the loop beat in between: once more
        runner._beat_at = time.monotonic() - LIVE_S - 5
        silent = client.get("/health/live")
    assert silent.status_code == 503 and "heartbeat" in silent.json()["detail"]

    runner.stop()
    dead = client.get("/health/live")
    assert dead.status_code == 503 and "runner thread" in dead.json()["detail"]
    assert client.get("/health").status_code == 200, "/health always answers 200 for the GUI"


def test_a_silent_runner_ends_the_process_after_two_checks(
    make_runner: MakeRunner, settings: Settings
) -> None:
    runner = make_runner(settings)
    exits: list[int] = []
    runner.start_liveness_watch(interval_s=0.05, exit=exits.append)
    time.sleep(0.3)
    assert exits == [], "a beating runner is left alone"
    runner.beat = lambda: None  # type: ignore[method-assign]  # the loop hangs
    runner._beat_at = time.monotonic() - LIVE_S - 5
    deadline = time.monotonic() + 5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.02)
    assert exits == [70]


def test_a_stopped_runner_is_not_a_reason_to_exit(make_runner: MakeRunner, settings: Settings) -> None:
    runner = make_runner(settings)
    exits: list[int] = []
    runner.start_liveness_watch(interval_s=0.05, exit=exits.append)
    runner.stop()
    time.sleep(0.3)
    assert exits == []
