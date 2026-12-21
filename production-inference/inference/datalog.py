"""The data log: every inspection and shot in SQLite, shot images as JPEGs under a quota.

    <log_dir>/inspections.db                           SQLite, WAL, incremental auto-vacuum
    <log_dir>/images/<block>/<seq>_<bag>_<id>_<k>.jpg  shot images

Ordering, image policy, disk guard and recovery are described in docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import logging
import os
import random
import re
import shutil
import sqlite3
import threading
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

from enaible2_core.bundle.io import atomic_write_bytes, fsync_dir
from enaible2_core.station import disk
from enaible2_core.station.config import LogSettings
from inference.clock import StationClock
from inference.session import InspectionSession, ShotRecord, now_iso, stable_int

logger = logging.getLogger(__name__)

IMAGE_BLOCK = 1000
"""Inspections (by `seq`) per image folder."""
IMAGE_BLOCK_NAME = re.compile(r"^\d{7,}-\d{7,}$")
IMAGE_NAME = re.compile(r"^(\d{7,})_([A-Za-z0-9-]+)_([A-Za-z0-9-]+)_(\d+)\.jpg$")
"""`<seq>_<bag>_<id>_<k>.jpg` (`_write_images`); `_name_part` leaves no `_`."""

EXPORT_PAGE_INSPECTIONS = 1000
EXPORT_PAGE_SHOTS = 200
"""Rows per export read page. A shot carries its evidence as JSON; 200 of them are a few MB."""
VACUUM_STEP_PAGES = 4096
"""Pages per `incremental_vacuum` step (16 MB at 4 KiB). `_lock` is released between steps
so a running inspection can log its shot."""
JOURNAL_SIZE_LIMIT = 64 * 1024 * 1024
"""Size SQLite truncates the WAL to after a full checkpoint."""


def _name_part(text: str) -> str:
    """Reduce `text` to letters, digits and `-`."""
    return re.sub(r"[^A-Za-z0-9-]+", "-", text).strip("-")[:64] or "x"


SCHEMA_VERSION = 2
PRUNE_BLOCK = 1000
SEQ_GAP = 1_000_000
"""Counter jump after a recovery, so numbers of the lost period are never reused."""
CORRUPT_CODES = frozenset({11, 26})
"""`SQLITE_CORRUPT`, `SQLITE_NOTADB` (primary codes)."""
CORRUPT_PREFIX = "inspections.db.corrupt-"
BACKUP_NUMBERED = re.compile(r"^(\d{6})_")
BACKUP_FAILED = "FAILED.txt"
"""Marker of a failed backup; such a backup is never restored."""
BACKUP_DATED = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VACUUM_MAX_BYTES = 2_000_000_000
"""The one-time `VACUUM` of schema 2 runs only below this (seconds, not minutes)."""

_MIGRATIONS: dict[int, list[str]] = {
    1: [
        """CREATE TABLE IF NOT EXISTS inspections (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            finished_at TEXT,
            bag_id TEXT NOT NULL,
            bom TEXT NOT NULL,
            bundle_id TEXT NOT NULL,
            state_dict_sha256 TEXT,
            config_hash TEXT,
            policy_source TEXT,
            accept_at REAL,
            final_at REAL,
            w_out REAL,
            temperature REAL,
            max_shots INTEGER,
            early_accept_only_on_stills INTEGER,
            decision TEXT NOT NULL DEFAULT 'need_more',
            reason TEXT,
            shots_used INTEGER NOT NULL DEFAULT 0,
            confidence REAL,
            error TEXT,
            unknown_classes TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS shots (
            inspection_id TEXT NOT NULL REFERENCES inspections(id),
            shot_index INTEGER NOT NULL,
            kind TEXT NOT NULL,
            created_at TEXT NOT NULL,
            confidence REAL,
            count_ok INTEGER NOT NULL,
            n_detections INTEGER NOT NULL,
            failed INTEGER NOT NULL,
            evidence TEXT NOT NULL,
            c_hat TEXT,
            detections TEXT NOT NULL,
            timings TEXT,
            decision TEXT,
            reason TEXT,
            image_path TEXT,
            image_bytes INTEGER,
            PRIMARY KEY (inspection_id, shot_index)
        )""",
        "CREATE INDEX IF NOT EXISTS inspections_created ON inspections(created_at)",
        "CREATE INDEX IF NOT EXISTS inspections_decision ON inspections(decision)",
        "CREATE INDEX IF NOT EXISTS shots_image ON shots(image_path) WHERE image_path IS NOT NULL",
    ],
    # Order by counters instead of the wall clock. Existing rows are numbered in the order
    # they were logged as far as it is known: by `created_at`, ties by `rowid`.
    2: [
        *(
            f"ALTER TABLE {table} ADD COLUMN {column}"
            for table in ("inspections", "shots")
            for column in ("seq INTEGER", "boot_seq INTEGER", "mono_s REAL")
        ),
        *(
            f"""UPDATE {table} SET seq = o.n FROM (
                SELECT rowid AS r, ROW_NUMBER() OVER (ORDER BY created_at, rowid) AS n FROM {table}
            ) AS o WHERE {table}.rowid = o.r"""
            for table in ("inspections", "shots")
        ),
        "INSERT OR REPLACE INTO meta(key, value) "
        "SELECT 'inspections_seq', COALESCE(MAX(seq), 0) FROM inspections",
        "INSERT OR REPLACE INTO meta(key, value) SELECT 'shots_seq', COALESCE(MAX(seq), 0) FROM shots",
        "CREATE UNIQUE INDEX IF NOT EXISTS inspections_seq ON inspections(seq)",
        "CREATE INDEX IF NOT EXISTS shots_seq ON shots(seq)",
    ],
}

INSPECTION_COLUMNS = (
    "id",
    "created_at",
    "finished_at",
    "bag_id",
    "bom",
    "bundle_id",
    "state_dict_sha256",
    "config_hash",
    "policy_source",
    "accept_at",
    "final_at",
    "w_out",
    "temperature",
    "max_shots",
    "early_accept_only_on_stills",
    "decision",
    "reason",
    "shots_used",
    "confidence",
    "error",
    "unknown_classes",
    "seq",
    "boot_seq",
    "mono_s",
)


def free_gb(path: Path) -> float | None:
    """Free space in GB, or `None` when it cannot be measured."""
    try:
        return disk.free_gb(path)
    except OSError:
        return None


class DataLogNotReady(RuntimeError):
    """Raised until `startup()` has finished."""


def _is_corrupt(error: BaseException) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    if isinstance(code, int):
        return (code & 0xFF) in CORRUPT_CODES
    text = str(error).lower()
    return "malformed" in text or "not a database" in text


class DataLog:
    def __init__(
        self,
        log_dir: Path,
        clock: StationClock | None = None,
        *,
        backup_dir: Path | None = None,
        defer: bool = False,
    ) -> None:
        """With `defer=True` the caller runs `startup()` itself."""
        self.dir = Path(log_dir)
        self.images_dir = self.dir / "images"
        self.db_path = self.dir / "inspections.db"
        self.backup_dir = None if backup_dir is None else Path(backup_dir)
        self.clock = clock or StationClock(self.dir.parent / "boot.json")
        self._lock = threading.RLock()
        self.last_error: str | None = None
        self.pruned_inspections = 0
        """Inspections deleted for space since this process started."""
        self.warnings: list[str] = []
        """Notes for the operator (corrupt files moved aside)."""
        self.started = threading.Event()
        """Set once `startup` is done; from then on inspections may write."""
        self._opened = False
        """`startup` has opened the file (or tried to); from then on `_db` uses it."""
        self.interrupted_at_start = 0
        self._conn: sqlite3.Connection | None = None
        if not defer:
            self.startup()

    # -- start ---------------------------------------------------------------------

    def startup(self) -> None:
        """Check and open the file, close open inspections as interrupted, clean up leftovers.

        Never raises; errors end up in `last_error`.
        """
        try:
            try:
                with self._lock:
                    self._startup()
            except Exception as error:
                self._fail("cannot open the data log", error)
            finally:
                self._opened = True
            self.interrupted_at_start = self.mark_interrupted()
            try:
                self.discard_orphan_images()
            except Exception as error:  # cleanup must never prevent the start
                logger.exception("data log: cleaning up leftovers failed: %s", error)
            try:
                self.warnings = self._recovery_notes()
            except OSError as error:
                logger.warning("data log: cannot read recovery notes: %s", error)
        finally:
            self._opened = True
            self.started.set()

    def _startup(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._adopt_orphan_sidecars()
        reason = self._check(self.db_path) if self.db_path.exists() else None
        if reason is not None:
            self._recover(reason)
        try:
            self._open()
        except sqlite3.DatabaseError as error:
            if not _is_corrupt(error):
                raise
            self._close_quietly()
            self._recover(f"while opening: {error}")
            self._open()

    def _close_quietly(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(sqlite3.Error):
                self._conn.close()
            self._conn = None

    @staticmethod
    def _check(path: Path) -> str | None:
        """`None` if `PRAGMA quick_check` is ok, else the reason. Other errors (permissions, I/O) raise."""
        started = time.monotonic()
        conn = sqlite3.connect(str(path), timeout=10.0, isolation_level=None)
        try:
            rows = conn.execute("PRAGMA quick_check").fetchall()
        except sqlite3.DatabaseError as error:
            if _is_corrupt(error):
                return str(error)
            raise
        finally:
            conn.close()
        logger.info("data log: quick_check of %s in %.1f s", path.name, time.monotonic() - started)
        if [tuple(r) for r in rows] == [("ok",)]:
            return None
        return "; ".join(str(r[0]) for r in rows[:3])

    def _aside_numbers(self) -> list[int]:
        found: set[int] = set()
        for path in self.dir.glob(CORRUPT_PREFIX + "*"):
            match = re.match(re.escape(CORRUPT_PREFIX) + r"(\d+)", path.name)
            if match:
                found.add(int(match.group(1)))
        return sorted(found)

    def _adopt_orphan_sidecars(self) -> None:
        """Move `-wal`/`-shm` files without a main file into the latest aside set.

        A foreign WAL must never be applied to a new database file.
        """
        if self.db_path.exists():
            return
        sidecars = [self.db_path.with_name(self.db_path.name + x) for x in ("-wal", "-shm")]
        sidecars = [p for p in sidecars if p.exists()]
        if not sidecars:
            return
        numbers = self._aside_numbers()
        number = numbers[-1] if numbers else 1
        base = self.dir / f"{CORRUPT_PREFIX}{number}"
        if any(base.with_name(base.name + p.name[len(self.db_path.name) :]).exists() for p in sidecars):
            number += 1
            base = self.dir / f"{CORRUPT_PREFIX}{number}"
        for path in sidecars:
            path.rename(base.with_name(base.name + path.name[len(self.db_path.name) :]))
        fsync_dir(self.dir)
        logger.warning(
            "data log: %s without the database moved to %s*", [p.name for p in sidecars], base.name
        )

    def _recover(self, reason: str) -> None:
        numbers = self._aside_numbers()
        base = self.dir / f"{CORRUPT_PREFIX}{(numbers[-1] + 1) if numbers else 1}"
        logger.error("data log: %s is corrupt (%s); moving it to %s", self.db_path.name, reason, base.name)
        if self.db_path.exists():
            self.db_path.rename(base)
        for suffix in ("-wal", "-shm"):
            sidecar = self.db_path.with_name(self.db_path.name + suffix)
            if sidecar.exists():
                sidecar.rename(base.with_name(base.name + suffix))
        fsync_dir(self.dir)
        restored = self._restore_backup()
        self._bump_counters(restored=restored is not None)
        stamp = self.clock.stamp()
        note = {
            "reason": reason[:500],
            "moved_to": base.name,
            "restored_from": restored,
            "boot_seq": stamp.boot_seq,
            "mono_s": stamp.mono_s,
            "wall": stamp.wall,
        }
        atomic_write_bytes(
            base.with_name(base.name + ".json"),
            (json.dumps(note, ensure_ascii=False, indent=2) + "\n").encode(),
        )
        if restored:
            logger.error("data log: restored from backup %s", restored)
        else:
            logger.error("data log: no usable backup in %s; starting a new, empty log", self.backup_dir)

    def _backups(self) -> list[Path]:
        """Database backups, newest first. Backups marked as failed are skipped."""
        if self.backup_dir is None or not self.backup_dir.is_dir():
            return []
        numbered: list[tuple[int, Path]] = []
        dated: list[Path] = []
        for entry in self.backup_dir.iterdir():
            if not entry.is_dir() or (entry / BACKUP_FAILED).exists():
                continue
            match = BACKUP_NUMBERED.match(entry.name)
            if match:
                numbered.append((int(match.group(1)), entry))
            elif BACKUP_DATED.match(entry.name):
                dated.append(entry)
        order = [d for _n, d in sorted(numbered, reverse=True)] + sorted(dated, reverse=True)
        return [d / self.db_path.name for d in order if (d / self.db_path.name).is_file()]

    def _restore_backup(self) -> str | None:
        """Copy the newest backup that passes the check into place.

        The copy is checked, not the original: backups may be read-only, and a WAL database cannot
        be opened without write access next to it.
        """
        tmp = self.dir / ".inspections.db.restore.tmp"
        for candidate in self._backups():
            try:
                with contextlib.suppress(FileNotFoundError):
                    tmp.unlink()
                shutil.copyfile(candidate, tmp)
                with tmp.open("rb+") as handle:
                    os.fsync(handle.fileno())
                problem = self._check(tmp)
            except (OSError, sqlite3.Error) as error:
                problem = f"{type(error).__name__}: {error}"
            if problem is None:
                tmp.replace(self.db_path)
                fsync_dir(self.dir)
                return candidate.parent.name
            logger.error("data log: backup %s unusable (%s); trying an older one", candidate, problem)
        for leftover in (tmp, tmp.with_name(tmp.name + "-wal"), tmp.with_name(tmp.name + "-shm")):
            with contextlib.suppress(FileNotFoundError):
                leftover.unlink()  # our own temp copy, no data
        return None

    def _max_image_seq(self) -> int:
        highest = 0
        if self.images_dir.is_dir():
            for _directory, _dirs, files in os.walk(self.images_dir):
                for name in files:
                    head = name.split("_", 1)[0]
                    if head.isdigit():
                        highest = max(highest, int(head))
        return highest

    def _bump_counters(self, *, restored: bool) -> None:
        """After a recovery, move the counters beyond everything known.

        Inspections open at backup time are closed as `fault`/`restored`: their real outcome and
        images belong to the file that was moved aside.
        """
        floor = self._max_image_seq()
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            if restored:
                with contextlib.suppress(sqlite3.OperationalError):  # backup without the table
                    conn.execute(
                        "UPDATE inspections SET decision='fault', reason='restored', "
                        "error=COALESCE(error, 'open at backup time; outcome is in the database moved aside'), "
                        "finished_at=? WHERE decision='need_more'",
                        (now_iso(),),
                    )
            conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            for key in ("inspections_seq", "shots_seq"):
                row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
                current = int(row[0]) if row else 0
                start = max(current, floor if key == "inspections_seq" else 0) + SEQ_GAP
                conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)", (key, str(start)))
            conn.execute("COMMIT")
        finally:
            conn.close()

    def _recovery_notes(self) -> list[str]:
        notes: list[str] = []
        for number in self._aside_numbers():
            path = self.dir / f"{CORRUPT_PREFIX}{number}.json"
            if not path.is_file():
                continue
            try:
                note = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                note = {}
            restored = note.get("restored_from")
            what = (
                f"backup {restored} restored, later inspections are missing from the log"
                if restored
                else "no backup found, started a new empty log"
            )
            notes.append(
                f"data log database was corrupt and was moved to {note.get('moved_to', path.stem)}; "
                f"{what} (to acknowledge, remove {path.name})"
            )
        return notes

    # -- infrastructure ----------------------------------------------------------

    def _open(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        # Only takes effect on a new, empty file; an older one is converted below by VACUUM.
        conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute(f"PRAGMA journal_size_limit={JOURNAL_SIZE_LIMIT}")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        current = int(row["value"]) if row else 0
        if current > SCHEMA_VERSION:
            raise RuntimeError(f"data log schema {current} is newer than this code ({SCHEMA_VERSION})")
        for version in range(current + 1, SCHEMA_VERSION + 1):
            conn.execute("BEGIN")
            try:
                for statement in _MIGRATIONS[version]:
                    conn.execute(statement)
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (str(version),),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        self._ensure_auto_vacuum(conn)
        self._conn = conn

    def _ensure_auto_vacuum(self, conn: sqlite3.Connection) -> None:
        """Switch an old file to incremental auto-vacuum if it is small enough.

        The switch needs a full `VACUUM`, which blocks the start; on failure the next start retries.
        """
        if int(conn.execute("PRAGMA auto_vacuum").fetchone()[0]) == 2:
            return
        size = self.db_bytes()
        free = free_gb(self.dir)
        if size > VACUUM_MAX_BYTES or (free is not None and free * 1e9 < 3 * size):
            logger.warning(
                "data log: %.2f GB without auto-vacuum, not converted at start (too large or too "
                "little free space); pruned pages are reused but the file does not shrink",
                size / 1e9,
            )
            return
        try:
            started = time.monotonic()
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
            conn.execute("VACUUM")
            logger.info("data log converted to incremental auto-vacuum in %.1f s", time.monotonic() - started)
        except sqlite3.Error as error:
            logger.warning(
                "data log: VACUUM for auto-vacuum failed (%s); trying again on the next start", error
            )

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """One write transaction; the caller holds `self._lock`."""
        conn = self._db()
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _next_seq(conn: sqlite3.Connection, table: str) -> int:
        row = conn.execute(
            "INSERT INTO meta(key, value) VALUES(?, '1') "
            "ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1 RETURNING value",
            (f"{table}_seq",),
        ).fetchone()
        return int(row[0])

    def _ok(self) -> None:
        if self.last_error is not None:
            logger.info("data log writes again (was: %s)", self.last_error)
            self.last_error = None

    def _fail(self, what: str, error: BaseException) -> None:
        self.last_error = f"{what}: {type(error).__name__}: {error}"
        logger.error("data log: %s", self.last_error, exc_info=error)

    def _db(self) -> sqlite3.Connection:
        if not self._opened:
            raise DataLogNotReady("data log is being checked at start")
        if self._conn is None:
            self._open()
        assert self._conn is not None
        return self._conn

    @contextmanager
    def _reader(self) -> Iterator[sqlite3.Connection]:
        """A separate read connection, used without `_lock`.

        Not `mode=ro`: a read-only connection cannot open a WAL database without `-shm`.
        """
        if not self._opened:
            raise DataLogNotReady("data log is being checked at start")
        if not self.db_path.exists():
            raise FileNotFoundError(f"data log {self.db_path} does not exist")
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0, isolation_level=None)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute("PRAGMA query_only=ON")
            yield conn
        finally:
            conn.close()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @property
    def healthy(self) -> bool:
        return self.last_error is None

    # -- writing -----------------------------------------------------------------

    def mark_interrupted(self) -> int:
        """Close inspections left open by a process that died, as faults."""
        try:
            with self._lock:
                cursor = self._db().execute(
                    "UPDATE inspections SET decision='fault', reason='interrupted', "
                    "error=COALESCE(error, 'service restarted during the inspection'), finished_at=? "
                    "WHERE decision='need_more'",
                    (now_iso(),),
                )
                return int(cursor.rowcount)
        except Exception as error:
            self._fail("cannot close interrupted inspections", error)
            return 0

    def discard_orphan_images(self) -> int:
        """Remove temp files and images that no row refers to.

        `finish` writes images before the row, so a crash in between leaves unreferenced files.
        An image is only deleted if its name parses, its inspection exists, matches and is
        finished, and it was not restored from a backup. Runs before new inspections can start.
        """
        from inference.leftovers import remove_temp_files

        if not self.images_dir.is_dir():
            return 0
        remove_temp_files(self.images_dir, depth=2)
        with self._reader() as conn:
            referenced = {
                str(r[0]) for r in conn.execute("SELECT image_path FROM shots WHERE image_path IS NOT NULL")
            }
            removed = 0
            for block in sorted(self.images_dir.iterdir()):
                if not block.is_dir() or not IMAGE_BLOCK_NAME.match(block.name):
                    continue
                for path in sorted(block.iterdir()):
                    match = IMAGE_NAME.match(path.name)
                    if not match or str(path.relative_to(self.dir)) in referenced:
                        continue
                    row = conn.execute(
                        "SELECT id, decision, reason FROM inspections WHERE seq=?", (int(match.group(1)),)
                    ).fetchone()
                    if (
                        row is None
                        or _name_part(str(row["id"])) != match.group(3)
                        or row["decision"] == "need_more"
                        or row["reason"] == "restored"
                    ):
                        continue
                    try:
                        path.unlink()
                        removed += 1
                    except OSError as error:
                        logger.warning("data log: cannot remove orphan image %s: %s", path, error)
        if removed:
            logger.warning(
                "data log: removed %d orphan images (written, but their row was never updated)", removed
            )
        return removed

    def start(self, session: InspectionSession) -> str:
        """Open the row: `new`, `restarted` (replaces an interrupted attempt) or `closed` (already decided)."""
        snap = session.snapshot
        stamp = self.clock.stamp()
        try:
            with self._lock, self._tx() as conn:
                row = conn.execute(
                    "SELECT decision, reason FROM inspections WHERE id=?", (session.inspection_id,)
                ).fetchone()
                outcome = "new"
                if row is not None:
                    if row["decision"] in ("accept", "reject", "aborted") or (
                        row["decision"] == "fault" and row["reason"] != "interrupted"
                    ):
                        return "closed"
                    conn.execute("DELETE FROM shots WHERE inspection_id=?", (session.inspection_id,))
                    conn.execute("DELETE FROM inspections WHERE id=?", (session.inspection_id,))
                    outcome = "restarted"
                conn.execute(
                    "INSERT INTO inspections (id, created_at, bag_id, bom, bundle_id, "
                    "state_dict_sha256, config_hash, policy_source, accept_at, final_at, w_out, "
                    "temperature, max_shots, early_accept_only_on_stills, decision, unknown_classes, "
                    "seq, boot_seq, mono_s) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        session.inspection_id,
                        session.created_at,
                        session.request.bag_id,
                        json.dumps([line.model_dump() for line in session.request.bom]),
                        snap.bundle_id,
                        snap.state_dict_sha256,
                        snap.config_hash,
                        snap.policy_source,
                        snap.policy.accept_at,
                        snap.policy.final_at,
                        snap.policy.w_out,
                        snap.policy.temperature,
                        session.max_shots,
                        1,  # the stills rule is always on; column kept for older readers
                        "need_more",
                        json.dumps(session.unknown_classes),
                        self._next_seq(conn, "inspections"),
                        stamp.boot_seq,
                        stamp.mono_s,
                    ),
                )
            self._ok()
            return outcome
        except Exception as error:
            self._fail("cannot log inspection start", error)
            return "new"

    def shot(self, record: ShotRecord) -> None:
        stamp = self.clock.stamp()
        try:
            with self._lock, self._tx() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO shots (inspection_id, shot_index, kind, created_at, "
                    "confidence, count_ok, n_detections, failed, evidence, c_hat, detections, "
                    "timings, decision, reason, seq, boot_seq, mono_s) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        record.inspection_id,
                        record.shot_index,
                        record.kind,
                        record.created_at,
                        record.confidence,
                        int(record.count_ok),
                        record.n_detections,
                        int(record.failed),
                        json.dumps(record.evidence, separators=(",", ":")),
                        json.dumps(record.c_hat),
                        json.dumps(record.detections, separators=(",", ":")),
                        json.dumps(record.timings),
                        record.decision,
                        record.reason,
                        self._next_seq(conn, "shots"),
                        stamp.boot_seq,
                        stamp.mono_s,
                    ),
                )
                conn.execute(
                    "UPDATE inspections SET shots_used=?, confidence=? WHERE id=?",
                    (record.shot_index + 1, record.confidence, record.inspection_id),
                )
            self._ok()
        except Exception as error:
            self._fail("cannot log shot", error)

    def note_error(self, inspection_id: str, message: str) -> None:
        try:
            with self._lock:
                self._db().execute(
                    "UPDATE inspections SET error=? WHERE id=?", (message[:2000], inspection_id)
                )
        except Exception as error:
            self._fail("cannot log inspection error", error)

    def finish(self, session: InspectionSession, settings: LogSettings) -> bool:
        """Close the inspection and apply the image policy. Returns whether images were kept."""
        state = session.final_state or "fault"
        decision = session.decision
        stored = False
        try:
            keep = self.keep_images(session, settings)
            paths: dict[int, tuple[str, int]] = {}
            if keep:
                paths = self._write_images(session)
                stored = bool(paths)
            with self._lock, self._tx() as conn:
                conn.execute(
                    "UPDATE inspections SET finished_at=?, decision=?, reason=?, shots_used=?, "
                    "confidence=COALESCE(?, confidence) WHERE id=?",
                    (
                        now_iso(),
                        state,
                        session.final_reason,
                        decision.shots_used if decision is not None else len(session.results),
                        decision.confidence if decision is not None else None,
                        session.inspection_id,
                    ),
                )
                for index, (path, size) in paths.items():
                    conn.execute(
                        "UPDATE shots SET image_path=?, image_bytes=? WHERE inspection_id=? AND shot_index=?",
                        (path, size, session.inspection_id, index),
                    )
            if not keep or len(paths) == len(session.images):
                self._ok()
        except Exception as error:
            self._fail("cannot log inspection end", error)
        finally:
            session.images.clear()
        return stored

    def keep_images(self, session: InspectionSession, settings: LogSettings) -> bool:
        if not session.images:
            return False
        if session.final_state == "accept":
            # Deterministic per inspection: a repeat of the same decision keeps the same answer.
            draw = random.Random(stable_int(session.inspection_id)).random()
            if draw >= settings.ok_image_sample_rate:
                return False
        free = free_gb(self.dir)
        if free is not None and free < settings.min_free_gb:
            logger.warning(
                "only %.1f GB free (< min_free_gb %.1f): images of %s are not written",
                free,
                settings.min_free_gb,
                session.inspection_id,
            )
            return False
        return True

    def _write_images(self, session: InspectionSession) -> dict[int, tuple[str, int]]:
        with self._lock:
            row = (
                self._db()
                .execute("SELECT seq FROM inspections WHERE id=?", (session.inspection_id,))
                .fetchone()
            )
        if row is None or row["seq"] is None:
            # Without its row nothing would ever find or delete these files.
            self._fail(f"cannot write images of {session.inspection_id}", LookupError("no inspection row"))
            return {}
        seq = int(row["seq"])
        low = seq // IMAGE_BLOCK * IMAGE_BLOCK
        folder = self.images_dir / f"{low:07d}-{low + IMAGE_BLOCK - 1:07d}"
        stem = f"{seq:07d}_{_name_part(session.request.bag_id)}_{_name_part(session.inspection_id)}"
        out: dict[int, tuple[str, int]] = {}
        for index, data in sorted(session.images.items()):
            path = folder / f"{stem}_{index}.jpg"
            try:
                atomic_write_bytes(path, data)
            except OSError as error:
                self._fail(f"cannot write {path.name}", error)
                continue
            out[index] = (str(path.relative_to(self.dir)), len(data))
        return out

    # -- the disk guard ----------------------------------------------------------

    def images_bytes(self) -> int:
        # Scans the whole `shots` table (seconds on a large log): not under `_lock`.
        with self._reader() as conn:
            row = conn.execute("SELECT COALESCE(SUM(image_bytes), 0) AS n FROM shots").fetchone()
            return int(row["n"])

    def db_bytes(self) -> int:
        """Size of the database file and its WAL."""
        total = 0
        for suffix in ("", "-wal"):
            try:
                total += self.db_path.with_name(self.db_path.name + suffix).stat().st_size
            except OSError:
                continue
        return total

    def maintain(self, settings: LogSettings, beat: Callable[[], None] = lambda: None) -> None:
        """One pass of the disk guard; `beat` is called between blocks."""
        self.enforce_quota(settings, beat)
        self.prune(settings, beat)

    def enforce_quota(self, settings: LogSettings, beat: Callable[[], None] = lambda: None) -> int:
        """Delete images beyond the quota or while free space is low, accepted inspections first."""
        try:
            limit = int(settings.quota_gb * 1e9)
            total = self.images_bytes()
            free = free_gb(self.dir)
            short = free is not None and free < settings.min_free_gb
            if total <= limit and not short:
                return 0
            removed = freed = 0
            with self._reader() as conn:
                rows = conn.execute(
                    "SELECT s.inspection_id, s.shot_index, s.image_path, s.image_bytes FROM shots s "
                    "JOIN inspections i ON i.id = s.inspection_id WHERE s.image_path IS NOT NULL "
                    "ORDER BY CASE WHEN i.decision='accept' THEN 0 ELSE 1 END, i.seq, s.shot_index"
                ).fetchall()
            done: list[tuple[str, int]] = []

            def commit() -> None:
                # File first, row after (a row without a file is harmless); one transaction
                # per block: one fsync per block instead of per image.
                if done:
                    with self._lock, self._tx() as tx:
                        tx.executemany(
                            "UPDATE shots SET image_path=NULL, image_bytes=NULL "
                            "WHERE inspection_id=? AND shot_index=?",
                            done,
                        )
                    done.clear()

            for row in rows:
                # Free space is estimated from what was deleted; measured again by `prune`.
                if total <= limit and (not short or (free or 0.0) + freed / 1e9 >= settings.target_gb):
                    break
                path = self.dir / str(row["image_path"])
                try:
                    size = path.stat().st_size if path.exists() else 0
                    path.unlink(missing_ok=True)
                except OSError as error:
                    self._fail(f"cannot delete {path}", error)
                    continue
                done.append((str(row["inspection_id"]), int(row["shot_index"])))
                total -= int(row["image_bytes"] or 0)
                freed += size
                removed += 1
                if removed % 500 == 0:
                    commit()
                    beat()
            commit()
            if removed:
                logger.info(
                    "disk guard: deleted %d images (%.2f GB), %.2f GB of images remain%s",
                    removed,
                    freed / 1e9,
                    total / 1e9,
                    "" if free is None else f", about {free + freed / 1e9:.1f} GB free",
                )
            return removed
        except Exception as error:
            self._fail("quota janitor failed", error)
            return 0

    def prune(self, settings: LogSettings, beat: Callable[[], None] = lambda: None) -> int:
        """Delete the oldest finished inspections while the database is too large or the disk too full.

        Accepted ones go first, the newest `keep_inspections` are kept. Returns the number deleted.
        """
        pruned = 0
        try:
            while True:
                free = free_gb(self.dir)
                over = self.db_bytes() > settings.db_quota_gb * 1e9
                short = free is not None and free < (settings.target_gb if pruned else settings.min_free_gb)
                if not over and not short:
                    break
                ids = self._prune_candidates(settings.keep_inspections)
                if not ids:
                    if short:
                        logger.warning(
                            "disk guard: %.1f GB free but nothing left to delete (newest %d inspections kept)",
                            free,
                            settings.keep_inspections,
                        )
                    break
                self._delete_inspections(ids)
                pruned += len(ids)
                self.pruned_inspections += len(ids)
                # Hand the freed pages back now: the next round measures file and disk again.
                self._vacuum(beat)
                beat()
            if pruned:
                logger.warning(
                    "disk guard: deleted the %d oldest inspections; database now %.2f GB",
                    pruned,
                    self.db_bytes() / 1e9,
                )
        except Exception as error:
            self._fail("pruning the data log failed", error)
        return pruned

    def _vacuum(self, beat: Callable[[], None]) -> None:
        """Return free pages to the filesystem in small steps.

        An unbounded `incremental_vacuum` can move gigabytes under `_lock`, so the lock is released
        between steps and the WAL is checkpointed on a separate connection.
        """
        checkpoint = sqlite3.connect(str(self.db_path), timeout=2.0, isolation_level=None)
        try:
            while True:
                with self._lock:
                    conn = self._db()
                    if int(conn.execute("PRAGMA freelist_count").fetchone()[0]) == 0:
                        break
                    conn.execute(f"PRAGMA incremental_vacuum({VACUUM_STEP_PAGES})").fetchall()
                checkpoint.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
                beat()
            checkpoint.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        finally:
            checkpoint.close()

    def _prune_candidates(self, keep: int) -> list[str]:
        with self._lock:
            conn = self._db()
            row = conn.execute(
                "SELECT seq FROM inspections ORDER BY seq DESC LIMIT 1 OFFSET ?", (max(0, keep - 1),)
            ).fetchone()
            if keep > 0 and row is None:
                return []
            below = int(row["seq"]) if keep > 0 else None
            query = "SELECT id FROM inspections WHERE decision != 'need_more'"
            params: list[Any] = []
            if below is not None:
                query += " AND seq < ?"
                params.append(below)
            query += " ORDER BY CASE WHEN decision='accept' THEN 0 ELSE 1 END, seq LIMIT ?"
            params.append(PRUNE_BLOCK)
            return [str(r["id"]) for r in conn.execute(query, params)]

    def _delete_inspections(self, ids: list[str]) -> None:
        marks = ",".join("?" * len(ids))
        with self._lock:
            images = [
                str(r["image_path"])
                for r in self._db().execute(
                    f"SELECT image_path FROM shots WHERE inspection_id IN ({marks}) AND image_path IS NOT NULL",
                    ids,
                )
            ]
        # Files first: a row without its file is harmless, a file without a row is lost space.
        for rel in images:
            try:
                (self.dir / rel).unlink(missing_ok=True)
            except OSError as error:
                self._fail(f"cannot delete {rel}", error)
        with self._lock, self._tx() as conn:
            conn.execute(f"DELETE FROM shots WHERE inspection_id IN ({marks})", ids)
            conn.execute(f"DELETE FROM inspections WHERE id IN ({marks})", ids)

    # -- reading -----------------------------------------------------------------

    def list_rows(
        self, *, limit: int = 50, offset: int = 0, decision: str | None = None
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM inspections"
        params: list[Any] = []
        if decision:
            query += " WHERE decision=?"
            params.append(decision)
        query += " ORDER BY seq DESC LIMIT ? OFFSET ?"
        params += [int(limit), int(offset)]
        with self._reader() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def detail(self, inspection_id: str) -> dict[str, Any] | None:
        with self._reader() as conn:
            # One read transaction: header and shots from the same snapshot.
            conn.execute("BEGIN")
            try:
                row = conn.execute("SELECT * FROM inspections WHERE id=?", (inspection_id,)).fetchone()
                if row is None:
                    return None
                shots = conn.execute(
                    "SELECT * FROM shots WHERE inspection_id=? ORDER BY shot_index", (inspection_id,)
                ).fetchall()
            finally:
                conn.execute("COMMIT")
        out = _decode_inspection(dict(row))
        out["shots"] = [_decode_shot(dict(s)) for s in shots]
        return out

    def export_zip(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
        since_seq: int | None = None,
        images: bool = True,
    ) -> Iterator[bytes]:
        """Stream a zip with export_info.json, inspections.csv, shots.jsonl and optionally the images.

        The initial query runs here so an unreadable log fails before the response starts.
        """
        export = _Export(self, since=since, until=until, since_seq=since_seq)
        try:
            info = export.info({"since": since, "until": until, "since_seq": since_seq, "images": images})
        except BaseException:
            export.close()
            raise
        return self._stream_zip(export, info, images)

    def _stream_zip(self, export: _Export, info: dict[str, Any], images: bool) -> Iterator[bytes]:
        sink = _Sink()
        try:
            with zipfile.ZipFile(
                sink, mode="w", compression=zipfile.ZIP_DEFLATED, allowZip64=True
            ) as archive:
                archive.writestr("export_info.json", json.dumps(info, indent=2) + "\n")
                with archive.open("inspections.csv", mode="w", force_zip64=True) as raw:
                    text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                    writer = csv.DictWriter(text, fieldnames=list(INSPECTION_COLUMNS), extrasaction="ignore")
                    writer.writeheader()
                    for page in export.inspection_pages():
                        writer.writerows(page)
                        text.flush()
                        if sink.size() > 1 << 20:
                            yield sink.take()
                    text.flush()
                    text.detach()
                yield sink.take()
                with archive.open("shots.jsonl", mode="w", force_zip64=True) as handle:
                    for page in export.shot_pages():
                        for shot in page:
                            handle.write((json.dumps(_decode_shot(shot), ensure_ascii=False) + "\n").encode())
                        if sink.size() > 1 << 20:
                            yield sink.take()
                yield sink.take()
                if images:
                    for paths in export.image_pages():
                        for rel in paths:
                            path = self.dir / rel
                            if not path.is_file():
                                continue
                            try:
                                archive.write(path, arcname=rel, compress_type=zipfile.ZIP_STORED)
                            except OSError as error:
                                # Deleted by the disk guard meanwhile: missing from the export.
                                logger.warning("export: %s skipped (%s)", rel, error)
                                continue
                            yield sink.take()
            yield sink.take()
        finally:
            export.close()


class _Export:
    """One export: its own read connection, the filters, and the highest `seq` of the initial query.

    Each page is a separate short read transaction, so WAL checkpoints never wait for an export.
    """

    def __init__(self, log: DataLog, *, since: str | None, until: str | None, since_seq: int | None) -> None:
        clauses = ["i.seq IS NOT NULL"]
        params: list[Any] = []
        if since_seq is not None:
            clauses.append("i.seq > ?")
            params.append(int(since_seq))
        if since:
            clauses.append("i.created_at >= ?")
            params.append(since)
        if until:
            clauses.append("i.created_at < ?")
            params.append(until)
        self.where = " AND ".join(clauses)
        self.params = params
        self.since_seq = since_seq
        self.log = log
        self._context: AbstractContextManager[sqlite3.Connection] | None = log._reader()
        self.conn = self._context.__enter__()
        self.upper = 0
        self.summary: dict[str, Any] = {}
        try:
            self._summarise()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        context, self._context = self._context, None
        if context is not None:
            context.__exit__(None, None, None)

    def _summarise(self) -> None:
        conn = self.conn
        conn.execute("BEGIN")
        try:
            row = conn.execute(
                f"SELECT COUNT(*) AS n, MIN(i.seq) AS first, MAX(i.seq) AS last, "
                f"MIN(CASE WHEN i.finished_at IS NULL THEN i.seq END) AS first_open "
                f"FROM inspections i WHERE {self.where}",
                self.params,
            ).fetchone()
            self.upper = int(row["last"]) if row["last"] is not None else 0
            shots = conn.execute(
                f"SELECT COUNT(*) AS n FROM inspections i JOIN shots s ON s.inspection_id = i.id "
                f"WHERE {self.where} AND i.seq <= ?",
                [*self.params, self.upper],
            ).fetchone()
            meta = conn.execute("SELECT value FROM meta WHERE key='inspections_seq'").fetchone()
        finally:
            conn.execute("COMMIT")
        self.summary = {
            "inspections": int(row["n"]),
            "seq_first": row["first"],
            "seq_last": row["last"],
            "first_open": row["first_open"],
            "shots": int(shots["n"]),
            "log_seq_last": int(meta["value"]) if meta else 0,
        }

    def info(self, filters: dict[str, Any]) -> dict[str, Any]:
        """The `export_info.json` content: the workstation clocks at export time and the counts."""
        summary = self.summary
        # The `since_seq` for the next "since the last export": just before the first
        # inspection still open now, so it is exported again once it has its verdict.
        resume: int | None
        if summary["first_open"] is not None:
            resume = int(summary["first_open"]) - 1
        elif summary["seq_last"] is not None:
            resume = int(summary["seq_last"])
        else:
            resume = filters.get("since_seq")
        stamp = self.log.clock.stamp()
        return {
            "service": "inference",
            "schema_version": SCHEMA_VERSION,
            "workstation_wall": stamp.wall,
            "boot_seq": stamp.boot_seq,
            "mono_s": stamp.mono_s,
            "seq_first": summary["seq_first"],
            "seq_last": summary["seq_last"],
            "log_seq_last": summary["log_seq_last"],
            "resume_seq": resume,
            "inspections": summary["inspections"],
            "shots": summary["shots"],
            "filters": filters,
        }

    def inspection_pages(self) -> Iterator[list[dict[str, Any]]]:
        last = -1
        while True:
            rows = self.conn.execute(
                f"SELECT i.* FROM inspections i WHERE {self.where} AND i.seq > ? AND i.seq <= ? "
                f"ORDER BY i.seq LIMIT ?",
                [*self.params, last, self.upper, EXPORT_PAGE_INSPECTIONS],
            ).fetchall()
            if not rows:
                return
            last = int(rows[-1]["seq"])
            yield [dict(r) for r in rows]

    def _shot_rows(self, columns: str, extra: str, size: int) -> Iterator[list[sqlite3.Row]]:
        """Shots ordered by (inspection `seq`, `shot_index`), one page after the last pair."""
        seq, index = -1, -1
        while True:
            rows = self.conn.execute(
                f"SELECT {columns}, i.seq AS export_inspection_seq_ FROM inspections i "
                f"JOIN shots s ON s.inspection_id = i.id "
                f"WHERE {self.where}{extra} AND i.seq <= ? AND i.seq >= ? "
                f"AND (i.seq > ? OR s.shot_index > ?) "
                f"ORDER BY i.seq, s.shot_index LIMIT ?",
                [*self.params, self.upper, seq, seq, index, size],
            ).fetchall()
            if not rows:
                return
            seq, index = int(rows[-1]["export_inspection_seq_"]), int(rows[-1]["shot_index"])
            yield rows

    def shot_pages(self) -> Iterator[list[dict[str, Any]]]:
        for rows in self._shot_rows("s.*", "", EXPORT_PAGE_SHOTS):
            page = []
            for row in rows:
                shot = dict(row)
                del shot["export_inspection_seq_"]
                page.append(shot)
            yield page

    def image_pages(self) -> Iterator[list[str]]:
        for rows in self._shot_rows(
            "s.shot_index, s.image_path", " AND s.image_path IS NOT NULL", EXPORT_PAGE_INSPECTIONS
        ):
            yield [str(r["image_path"]) for r in rows]


class _Sink(io.RawIOBase):
    """A write-only, non-seekable stream that hands out what was written so far."""

    def __init__(self) -> None:
        self._parts: list[bytes] = []
        self._size = 0
        self._position = 0

    def writable(self) -> bool:
        return True

    def write(self, data: Any) -> int:
        chunk = bytes(data)
        self._parts.append(chunk)
        self._size += len(chunk)
        self._position += len(chunk)
        return len(chunk)

    def tell(self) -> int:
        return self._position

    def size(self) -> int:
        return self._size

    def take(self) -> bytes:
        out = b"".join(self._parts)
        self._parts = []
        self._size = 0
        return out

    def flush(self) -> None:
        return None


def _decode_inspection(row: dict[str, Any]) -> dict[str, Any]:
    for key in ("bom", "unknown_classes"):
        if isinstance(row.get(key), str):
            row[key] = json.loads(row[key])
    row["early_accept_only_on_stills"] = bool(row.get("early_accept_only_on_stills"))
    return row


def _decode_shot(row: dict[str, Any]) -> dict[str, Any]:
    for key in ("evidence", "c_hat", "detections", "timings"):
        if isinstance(row.get(key), str):
            row[key] = json.loads(row[key])
    for key in ("count_ok", "failed"):
        row[key] = bool(row.get(key))
    return row


def summary_of(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "inspection_id": row["id"],
        "created_at": row["created_at"],
        "seq": row.get("seq"),
        "boot_seq": row.get("boot_seq"),
        "bag_id": row["bag_id"],
        "bundle_id": row["bundle_id"],
        "decision": row["decision"],
        "reason": row.get("reason"),
        "shots_used": int(row.get("shots_used") or 0),
        "confidence": row.get("confidence"),
    }
