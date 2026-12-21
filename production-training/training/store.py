"""Job state in SQLite (WAL, synchronous=FULL).

A partial unique index allows at most one active job, and jobs are ordered by a sequence
counter rather than the wall clock. Schema upgrades run step by step from PRAGMA
user_version (MIGRATIONS).
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from enaible2_core.station.api import JobCreate
from enaible2_core.station.clock import Stamp
from training.models import JobStateOut

ACTIVE_STATUSES = frozenset({"queued", "running"})

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id     TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    active     INTEGER CHECK (active IS NULL OR active = 1),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    request    TEXT NOT NULL,
    state      TEXT NOT NULL,
    pgid       INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_job ON jobs(active) WHERE active IS NOT NULL;
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at);
CREATE TABLE IF NOT EXISTS stage_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL,
    stage       TEXT NOT NULL,
    seconds     REAL NOT NULL,
    units       REAL NOT NULL,
    finished_at TEXT NOT NULL
);
"""  # schema version 0


def _migrate_1(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value INTEGER NOT NULL)")
    columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
    for name, kind in (
        ("seq", "INTEGER"),
        ("boot_seq", "INTEGER"),
        ("mono_s", "REAL"),
        ("stall_resumes", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if name not in columns:
            db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
    rows = db.execute("SELECT rowid FROM jobs ORDER BY created_at, rowid").fetchall()
    for seq, (rowid,) in enumerate(rows, start=1):
        db.execute("UPDATE jobs SET seq = ? WHERE rowid = ?", (seq, rowid))
    db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('next_seq', ?)", (len(rows) + 1,))
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS jobs_seq ON jobs(seq)")


def _migrate_2(db: sqlite3.Connection) -> None:
    db.execute(
        "CREATE TABLE IF NOT EXISTS process_groups ("
        " job_id TEXT NOT NULL, pgid INTEGER NOT NULL, PRIMARY KEY (job_id, pgid))"
    )


# MIGRATIONS[i] lifts the schema from version i to i + 1.
MIGRATIONS: tuple[Callable[[sqlite3.Connection], None], ...] = (_migrate_1, _migrate_2)

SCHEMA_VERSION = len(MIGRATIONS)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class BusyError(RuntimeError):
    def __init__(self, other: str) -> None:
        super().__init__(f"job {other} is already running")
        self.other = other


class JobStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), timeout=30.0, isolation_level=None, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            version = int(self._db.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path}: schema {version} is newer than this service ({SCHEMA_VERSION})"
                )
            for target in range(version, SCHEMA_VERSION):
                with self._tx() as db:
                    MIGRATIONS[target](db)
                    db.execute(f"PRAGMA user_version = {target + 1}")

    @property
    def schema_version(self) -> int:
        with self._lock:
            return int(self._db.execute("PRAGMA user_version").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")

    # -- jobs -------------------------------------------------------------------------

    def create(
        self, request: JobCreate, state: JobStateOut, *, stamp: Stamp | None = None
    ) -> tuple[JobStateOut, bool]:
        """Create the job, or return the existing one with the same id.

        Raises BusyError if another job is active.
        """
        with self._tx() as db:
            row = db.execute("SELECT state, seq FROM jobs WHERE job_id = ?", (request.job_id,)).fetchone()
            if row is not None:
                return _state(row[0], row[1]), False
            other = db.execute("SELECT job_id FROM jobs WHERE active = 1").fetchone()
            if other is not None:
                raise BusyError(other[0])
            seq = int(db.execute("SELECT value FROM meta WHERE key = 'next_seq'").fetchone()[0])
            db.execute("UPDATE meta SET value = ? WHERE key = 'next_seq'", (seq + 1,))
            state = state.model_copy(update={"seq": seq})
            try:
                db.execute(
                    "INSERT INTO jobs (job_id, status, active, created_at, updated_at, request, state,"
                    " seq, boot_seq, mono_s) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        state.job_id,
                        state.status,
                        1 if state.status in ACTIVE_STATUSES else None,
                        state.created_at,
                        now(),
                        request.model_dump_json(),
                        state.model_dump_json(),
                        seq,
                        stamp.boot_seq if stamp else None,
                        stamp.mono_s if stamp else None,
                    ),
                )
            except sqlite3.IntegrityError as error:  # pragma: no cover - caught by the SELECT
                raise BusyError("?") from error
        return state, True

    def save(self, state: JobStateOut) -> None:
        """Write the state; becoming active fails while another job is active."""
        with self._tx() as db:
            _write(db, state)

    def transition(
        self, job_id: str, allowed: Iterable[str], change: Callable[[JobStateOut], None]
    ) -> JobStateOut | None:
        """Apply `change` in one transaction if the status is in `allowed`, else return None."""
        with self._tx() as db:
            row = db.execute("SELECT state, seq, status FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None or row[2] not in set(allowed):
                return None
            state = _state(row[0], row[1])
            change(state)
            _write(db, state)
        return state

    def get(self, job_id: str) -> JobStateOut | None:
        with self._lock:
            row = self._db.execute("SELECT state, seq FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _state(row[0], row[1]) if row else None

    def request(self, job_id: str) -> JobCreate | None:
        with self._lock:
            row = self._db.execute("SELECT request FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return JobCreate.model_validate_json(row[0]) if row else None

    def active(self) -> JobStateOut | None:
        with self._lock:
            row = self._db.execute("SELECT state, seq FROM jobs WHERE active = 1").fetchone()
        return _state(row[0], row[1]) if row else None

    def recent(self, limit: int = 20) -> list[JobStateOut]:
        with self._lock:
            rows = self._db.execute(
                "SELECT state, seq FROM jobs ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_state(row[0], row[1]) for row in rows]

    def ids_by_age(self) -> list[str]:
        """All job ids, newest first."""
        with self._lock:
            rows = self._db.execute("SELECT job_id FROM jobs ORDER BY seq DESC").fetchall()
        return [row[0] for row in rows]

    def statuses(self) -> list[tuple[str, str]]:
        """(job_id, status) of all jobs, oldest first."""
        with self._lock:
            rows = self._db.execute("SELECT job_id, status FROM jobs ORDER BY seq").fetchall()
        return [(row[0], row[1]) for row in rows]

    def stall_resumes(self, job_id: str) -> int:
        with self._lock:
            row = self._db.execute("SELECT stall_resumes FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return int(row[0]) if row else 0

    def count_stall_resume(self, job_id: str) -> int:
        with self._tx() as db:
            db.execute("UPDATE jobs SET stall_resumes = stall_resumes + 1 WHERE job_id = ?", (job_id,))
            row = db.execute("SELECT stall_resumes FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return int(row[0]) if row else 0

    def reset_stall_resumes(self, job_id: str) -> None:
        with self._tx() as db:
            db.execute("UPDATE jobs SET stall_resumes = 0 WHERE job_id = ?", (job_id,))

    def set_pgid(self, job_id: str, pgid: int | None) -> None:
        self.set_pgids(job_id, [] if pgid is None else [pgid])

    def set_pgids(self, job_id: str, pgids: Iterable[int]) -> None:
        groups = sorted(set(pgids))
        with self._tx() as db:
            db.execute("UPDATE jobs SET pgid = ? WHERE job_id = ?", (groups[0] if groups else None, job_id))
            db.execute("DELETE FROM process_groups WHERE job_id = ?", (job_id,))
            db.executemany(
                "INSERT INTO process_groups (job_id, pgid) VALUES (?, ?)", [(job_id, g) for g in groups]
            )

    def orphans(self) -> list[tuple[str, int]]:
        """Registered (job_id, pgid) pairs; after a crash these are orphans."""
        with self._lock:
            rows = self._db.execute(
                "SELECT job_id, pgid FROM jobs WHERE pgid IS NOT NULL"
                " UNION SELECT job_id, pgid FROM process_groups"
            ).fetchall()
        return [(row[0], int(row[1])) for row in rows]

    # -- stage durations ------------------------------------------------------------

    def record_duration(self, job_id: str, stage: str, seconds: float, units: float) -> None:
        with self._tx() as db:
            db.execute(
                "INSERT INTO stage_runs (job_id, stage, seconds, units, finished_at) VALUES (?, ?, ?, ?, ?)",
                (job_id, stage, seconds, max(units, 1.0), now()),
            )

    def durations(
        self, key: str, *, last: int = 5, exclude_job: str | None = None
    ) -> list[tuple[float, float]]:
        """(seconds, units) of the latest measurements under `key`, newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT seconds, units FROM stage_runs WHERE stage = ? AND job_id IS NOT ?"
                " ORDER BY id DESC LIMIT ?",
                (key, exclude_job, last),
            ).fetchall()
        return [(float(seconds), float(units)) for seconds, units in rows]


def _write(db: sqlite3.Connection, state: JobStateOut) -> None:
    try:
        db.execute(
            "UPDATE jobs SET status = ?, active = ?, updated_at = ?, state = ? WHERE job_id = ?",
            (
                state.status,
                1 if state.status in ACTIVE_STATUSES else None,
                now(),
                state.model_dump_json(),
                state.job_id,
            ),
        )
    except sqlite3.IntegrityError as error:
        other = db.execute(
            "SELECT job_id FROM jobs WHERE active = 1 AND job_id != ?", (state.job_id,)
        ).fetchone()
        raise BusyError(other[0] if other else "?") from error


def _state(text: str, seq: int | None) -> JobStateOut:
    state = JobStateOut.model_validate_json(text)
    if seq is not None and state.seq != seq:
        state.seq = int(seq)
    return state
