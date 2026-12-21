"""SQLite: idempotent creation, at most one active job, stage durations."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from enaible2_core.bundle import ClassEntry
from enaible2_core.station.api import JobCreate
from training.models import JobStateOut
from training.store import BusyError, JobStore


def _job(job_id: str, status: str = "queued") -> tuple[JobCreate, JobStateOut]:
    request = JobCreate(job_id=job_id, new_classes=[ClassEntry(class_id=78)])
    return request, JobStateOut(job_id=job_id, status=status, created_at="2025-03-28T10:00:00+00:00")  # type: ignore[arg-type]


def test_create_is_idempotent(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "db.sqlite3")
    _state, created = store.create(*_job("job-aaaaaaaa"))
    again, created_again = store.create(*_job("job-aaaaaaaa"))
    assert created and not created_again and again.job_id == "job-aaaaaaaa"


def test_two_concurrent_starts_cannot_both_win(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite3"
    JobStore(path).close()
    wins: list[str] = []
    busy: list[str] = []
    barrier = threading.Barrier(8)

    def start(i: int) -> None:
        store = JobStore(path)  # one connection per thread, like two processes
        barrier.wait()
        try:
            store.create(*_job(f"job-{i:08d}"))
            wins.append(str(i))
        except BusyError:
            busy.append(str(i))
        finally:
            store.close()

    threads = [threading.Thread(target=start, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(wins) == 1 and len(busy) == 7


def test_the_database_refuses_a_second_active_job(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "db.sqlite3")
    first_request, first = _job("job-aaaaaaaa", status="failed")
    request, other = _job("job-bbbbbbbb", status="failed")
    store.create(first_request, first)
    store.create(request, other)
    first.status = "running"
    store.save(first)
    other.status = "queued"
    with pytest.raises(BusyError):
        store.save(other)


def test_durations_newest_first_without_the_asking_job(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "db.sqlite3")
    assert store.durations("corpus.sam3_scene") == []
    for seconds in (100.0, 300.0, 200.0):
        store.record_duration("j", "corpus.sam3_scene", seconds, 100.0)
    store.record_duration("k", "corpus.sam3_scene", 1000.0, 100.0)
    assert store.durations("corpus.sam3_scene", last=2) == [(1000.0, 100.0), (200.0, 100.0)]
    assert store.durations("corpus.sam3_scene", exclude_job="k") == [
        (200.0, 100.0),
        (300.0, 100.0),
        (100.0, 100.0),
    ]
    assert store.durations("corpus.sam3_scene", exclude_job="j") == [(1000.0, 100.0)]


V0_ROWS = [
    # job_id, created_at; not in insertion order because the clock jumped back
    ("job-bbbbbbbb", "2025-03-28T12:00:00+00:00"),
    ("job-aaaaaaaa", "2025-03-28T10:00:00+00:00"),
    ("job-cccccccc", "2025-03-28T10:00:00+00:00"),
]


def test_a_version_0_database_gets_seq_backfilled_by_created_at(tmp_path: Path) -> None:
    import sqlite3

    from training.store import SCHEMA, SCHEMA_VERSION

    path = tmp_path / "old.sqlite3"
    db = sqlite3.connect(str(path))
    db.executescript(SCHEMA)
    for job_id, created in V0_ROWS:
        request, state = _job(job_id, status="succeeded")
        state.created_at = created
        db.execute(
            "INSERT INTO jobs (job_id, status, active, created_at, updated_at, request, state)"
            " VALUES (?, ?, NULL, ?, ?, ?, ?)",
            (job_id, "succeeded", created, created, request.model_dump_json(), state.model_dump_json()),
        )
    db.commit()
    db.close()

    store = JobStore(path)
    assert store.schema_version == SCHEMA_VERSION
    # created_at, then rowid: a (10:00, rowid 2), c (10:00, rowid 3), b (12:00)
    assert [s.job_id for s in store.recent()] == ["job-bbbbbbbb", "job-cccccccc", "job-aaaaaaaa"]
    assert {s.job_id: s.seq for s in store.recent()} == {
        "job-aaaaaaaa": 1,
        "job-cccccccc": 2,
        "job-bbbbbbbb": 3,
    }
    store.close()
    again = JobStore(path)  # a second open migrates nothing again
    assert {s.job_id: s.seq for s in again.recent()} == {
        "job-aaaaaaaa": 1,
        "job-cccccccc": 2,
        "job-bbbbbbbb": 3,
    }


def test_order_follows_the_counter_when_the_clock_runs_backwards(tmp_path: Path) -> None:
    from enaible2_core.station.clock import Stamp

    store = JobStore(tmp_path / "db.sqlite3")
    for i, created in enumerate(("2025-03-28T12:00:00+00:00", "2026-01-01T00:00:00+00:00")):
        request, state = _job(f"job-{i:08d}", status="failed")
        state.created_at = created  # after the first job the clock is months behind
        created_state, _ = store.create(
            request, state, stamp=Stamp(boot_seq=3, mono_s=10.0 + i, wall=created)
        )
        assert created_state.seq == i + 1
    assert [s.job_id for s in store.recent()] == ["job-00000001", "job-00000000"]
    assert store.ids_by_age() == ["job-00000001", "job-00000000"]
    assert store.get("job-00000000").seq == 1  # type: ignore[union-attr]
    assert [job for job, _status in store.statuses()] == ["job-00000000", "job-00000001"]


def test_the_stall_counter_survives_a_reopen(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite3"
    store = JobStore(path)
    store.create(*_job("job-aaaaaaaa", status="failed"))
    assert store.stall_resumes("job-aaaaaaaa") == 0
    assert store.count_stall_resume("job-aaaaaaaa") == 1
    store.close()
    assert JobStore(path).stall_resumes("job-aaaaaaaa") == 1


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    import sqlite3

    path = tmp_path / "db.sqlite3"
    JobStore(path).close()
    db = sqlite3.connect(str(path))
    db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(RuntimeError, match="newer"):
        JobStore(path)


def test_a_manual_resume_refills_the_stall_budget(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    store.create(*_job("job-aaaaaaaa", status="failed"))
    store.count_stall_resume("job-aaaaaaaa")
    store.reset_stall_resumes("job-aaaaaaaa")
    assert store.stall_resumes("job-aaaaaaaa") == 0


def test_a_transition_only_happens_from_the_allowed_status(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.create(*_job("job-0000000a"))

    def cancel(state: JobStateOut) -> None:
        state.status = "cancelled"

    def start(state: JobStateOut) -> None:
        state.status = "running"

    assert store.transition("job-0000000a", {"queued", "running"}, cancel) is not None
    assert store.transition("job-0000000a", {"queued"}, start) is None
    after = store.get("job-0000000a")
    assert after is not None and after.status == "cancelled" and store.active() is None
    assert store.transition("job-missing0", {"queued"}, start) is None


def test_all_process_groups_of_a_job_are_orphans_after_a_crash(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    store.create(*_job("job-0000000p"))
    store.set_pgids("job-0000000p", [301, 302, 303])
    assert sorted(store.orphans()) == [("job-0000000p", 301), ("job-0000000p", 302), ("job-0000000p", 303)]
    store.set_pgid("job-0000000p", 400)
    assert store.orphans() == [("job-0000000p", 400)]
    store.set_pgid("job-0000000p", None)
    assert store.orphans() == []
