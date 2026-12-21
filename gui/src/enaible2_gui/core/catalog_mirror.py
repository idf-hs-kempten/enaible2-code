"""Copy of the catalog on the workstation: upload after changes, restore after corruption."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..backend.models import Bag, Part
from ..backend.services.sqlite_repository import (
    RESTORE_HOLD,
    RESTORE_PENDING,
    SqliteRepository,
    catalog_fingerprint,
    catalog_notice_text,
)
from ..client.api import ApiError, StationClient, TransportError, describe_error
from .cache import atomic_write_text

log = logging.getLogger(__name__)

STATE_FILE = "catalog_mirror.json"
TEMP_PREFIXES = (".catalog-mirror-", ".catalog-restore-")
"""Temp files in the state directory; ``CatalogMirror.start`` removes leftovers (power loss)."""

RETRY_S = 30.0
RETRY_MAX_S = 600.0
RESTORE_RETRY_S = 10.0
RESTORE_RETRY_MAX_S = 120.0
"""The workstation often boots after the Jetson: poll more often than for uploads."""
SHA_RETRIES = 3
"""How often a copy with a wrong checksum is fetched again before it counts as unusable."""

REQUIRED_TABLES = ("parts", "bags", "metadata")


class MirrorInvalid(ValueError):
    """The workstation's copy is not a usable ``catalog.db``."""


@dataclass(frozen=True)
class MirrorStatus:
    """For the overview. ``state``: ``idle`` (nothing uploaded yet), ``ok``, ``failed``,
    ``held`` (paused, ``detail`` says why) or ``restoring``."""

    state: str
    server_seq: int | None = None
    client_seq: int = 0
    detail: str = ""
    failures: int = 0

    def overview(self) -> dict[str, Any]:
        """The "Catalog backup" row of the overview (one short line): never a fault, at most a
        warning. Details go to the log."""
        if self.state == "ok":
            return {"ok": True, "warn": False, "detail": f"version {self.server_seq} on the workstation"}
        if self.state == "failed":
            last = f" · last version {self.server_seq}" if self.server_seq is not None else ", retrying"
            return {"ok": False, "warn": True, "detail": f"failed ({self.detail}){last}"}
        if self.state == "held":
            return {"ok": False, "warn": True, "detail": f"paused: {self.detail}"}
        if self.state == "restoring":
            text = "will be restored once the workstation answers"
            return {"ok": False, "warn": True, "detail": text + (f" ({self.detail})" if self.detail else "")}
        return {"ok": False, "warn": True, "detail": "none yet, backing up"}


@dataclass
class PreparedRestore:
    """A verified, prepared copy in the state directory, ready to replace the catalog."""

    path: Path
    seq: int
    baseline: str
    notice: str
    previous_notice: str = ""


@dataclass
class _Persisted:
    client_seq: int = 0
    server_seq: int | None = None
    sha256: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _temp_path(directory: Path, prefix: str) -> Path:
    return directory / f"{prefix}{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"


def _remove_db_files(path: Path) -> None:
    for side in ("", "-journal", "-wal", "-shm"):
        with contextlib.suppress(FileNotFoundError):
            Path(f"{path}{side}").unlink()


def remove_leftovers(directory: Path) -> int:
    """Remove leftover temp files of this module (power loss, crash)."""
    removed = 0
    with contextlib.suppress(OSError):
        for entry in directory.iterdir():
            if entry.name.startswith(TEMP_PREFIXES):
                with contextlib.suppress(OSError):
                    entry.unlink()
                    removed += 1
    return removed


def _ro_uri(path: Path) -> str:
    return path.resolve().as_uri() + "?mode=ro"


def snapshot_bytes(db_path: Path, temp_dir: Path) -> bytes:
    """A consistent copy of the database as bytes, made with SQLite's backup API.

    No connection to the database is open when this returns.
    """
    tmp = _temp_path(temp_dir, TEMP_PREFIXES[0])
    try:
        src = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=10)
        try:
            dst = sqlite3.connect(str(tmp))
            try:
                src.backup(dst)
            finally:
                dst.close()
        finally:
            src.close()
        return tmp.read_bytes()
    finally:
        _remove_db_files(tmp)


def _read_meta(db_path: Path) -> dict[str, str]:
    conn = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=10)
    try:
        rows = conn.execute("SELECT key, value FROM metadata WHERE substr(key, 1, 7) = 'mirror_'").fetchall()
        notice = conn.execute("SELECT value FROM metadata WHERE key = 'catalog_notice'").fetchone()
    finally:
        conn.close()
    meta = {str(k): str(v) for k, v in rows}
    meta["catalog_notice"] = str(notice[0]) if notice else ""
    return meta


def _fingerprint(db_path: Path) -> str:
    conn = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=10)
    try:
        return catalog_fingerprint(conn)
    finally:
        conn.close()


def _write_meta(db_path: Path, values: dict[str, str | None]) -> None:
    """Set keys (``None``: delete) in one commit."""
    conn = sqlite3.connect(str(db_path), timeout=10)
    try:
        with conn:
            for key, value in values.items():
                if value is None:
                    conn.execute("DELETE FROM metadata WHERE key = ?", (key,))
                else:
                    conn.execute(
                        "INSERT INTO metadata (key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (key, value),
                    )
    finally:
        conn.close()


END_RESTORE: dict[str, str | None] = {"mirror_restore": None, "mirror_baseline": None, "mirror_aside": None}


def check_catalog_file(path: Path) -> None:
    """Raise ``MirrorInvalid`` unless ``path`` is a usable ``catalog.db``: ``quick_check``,
    the GUI's tables, and every row readable as ``Part``/``Bag``."""
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=rw", uri=True, timeout=10)
    except sqlite3.Error as exc:
        raise MirrorInvalid(f"not an SQLite file: {exc}") from exc
    try:
        try:
            check = "; ".join(str(r[0]) for r in conn.execute("PRAGMA quick_check").fetchall())
            tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        except sqlite3.Error as exc:
            raise MirrorInvalid(f"not an SQLite file: {exc}") from exc
        if check != "ok":
            raise MirrorInvalid(f"quick_check: {check[:200]}")
        missing = [t for t in REQUIRED_TABLES if t not in tables]
        if missing:
            raise MirrorInvalid("missing tables: " + ", ".join(missing))
        columns = {str(r[1]) for r in conn.execute("PRAGMA table_info(parts)")}
        if "class_number" not in columns:
            raise MirrorInvalid("outdated parts schema")
        try:
            for (data,) in conn.execute("SELECT data FROM parts"):
                Part(**json.loads(data))
            for (data,) in conn.execute("SELECT data FROM bags"):
                Bag(**json.loads(data))
        except Exception as exc:
            raise MirrorInvalid(f"unreadable row: {type(exc).__name__}") from exc
    finally:
        conn.close()


def prepare_restore_file(path: Path, *, min_class_number: int, notice: str) -> None:
    """Prepare the verified copy: clear the upload journal and mirror keys, set the notice,
    keep the class counter, then ``fsync``."""
    conn = sqlite3.connect(str(path), timeout=10)
    try:
        conn.execute("PRAGMA journal_mode = DELETE")
        with conn:
            with contextlib.suppress(sqlite3.OperationalError):  # no table: nothing to clear
                conn.execute("DELETE FROM capture_uploads")
            conn.execute("DELETE FROM metadata WHERE substr(key, 1, 7) = 'mirror_'")
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES ('catalog_notice', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (notice,),
            )
            row = conn.execute("SELECT value FROM metadata WHERE key = 'next_class_number'").fetchone()
            current = int(row[0]) if row else 0
            conn.execute(
                "INSERT INTO metadata (key, value) VALUES ('next_class_number', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(max(current, min_class_number)),),
            )
    finally:
        conn.close()
    with path.open("r+b") as fh:
        os.fsync(fh.fileno())


def _is_no_mirror(exc: BaseException) -> bool:
    """404: no copy (``no_mirror``) or a workstation without this endpoint."""
    return isinstance(exc, ApiError) and exc.status == 404


class CatalogMirror:
    """Upload and restore on a dedicated thread.

    `step` runs one due step and returns the delay until the next; tests call it directly.
    `on_restore` must call `apply_restore` on the GUI thread.
    """

    def __init__(
        self,
        db_path: Path,
        client: StationClient,
        state_dir: Path,
        *,
        debounce_s: float = 30.0,
        interval_s: float = 6 * 3600.0,
        clock: Callable[[], float] = time.monotonic,
        on_status: Callable[[MirrorStatus], None] | None = None,
        on_notice: Callable[[str, str], None] | None = None,
        on_restore: Callable[[PreparedRestore], None] | None = None,
    ) -> None:
        self._db = Path(db_path)
        self._client = client
        self._dir = Path(state_dir)
        self._state_path = self._dir / STATE_FILE
        self._debounce = debounce_s
        self._interval = interval_s
        self._clock = clock
        self._on_status = on_status
        self._on_notice = on_notice
        self._on_restore = on_restore
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._persisted, self._known = self._load()
        now = clock()
        self._due: float | None = now  # once after start
        self._next_periodic = now + interval_s
        self._failures = 0
        self._restore_failures = 0
        self._sha_failures = 0
        self._restore_inflight = False
        self._dirty = False
        self._first_check_done = self._persisted.server_seq is not None
        self._status = MirrorStatus(
            "ok" if self._persisted.server_seq is not None else "idle",
            self._persisted.server_seq,
            self._persisted.client_seq,
        )

    def _load(self) -> tuple[_Persisted, bool]:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not an object")
            seq = data.get("server_seq")
            return (
                _Persisted(
                    client_seq=int(data.get("client_seq", 0)),
                    server_seq=int(seq) if seq is not None else None,
                    sha256=str(data.get("sha256", "")),
                ),
                True,
            )
        except FileNotFoundError:
            return _Persisted(), False
        except (OSError, ValueError, TypeError) as exc:
            log.warning("%s unreadable (%s): counter restarts", self._state_path, exc)
            return _Persisted(), False

    def _save(self) -> None:
        p = self._persisted
        try:
            atomic_write_text(
                self._state_path,
                json.dumps({"client_seq": p.client_seq, "server_seq": p.server_seq, "sha256": p.sha256})
                + "\n",
            )
        except OSError as exc:
            log.warning("Could not save catalog backup state: %s", exc)

    @property
    def status(self) -> MirrorStatus:
        with self._lock:
            return self._status

    @property
    def client_seq(self) -> int:
        with self._lock:
            return self._persisted.client_seq

    def _set_status(self, state: str, detail: str = "") -> None:
        with self._lock:
            status = MirrorStatus(
                state, self._persisted.server_seq, self._persisted.client_seq, detail, self._failures
            )
            changed = status != self._status
            self._status = status
        if changed and self._on_status is not None:
            try:
                self._on_status(status)
            except Exception:
                log.exception("Could not report catalog backup status")

    def _notice(self, old: str, new: str) -> None:
        if self._on_notice is not None and old != new:
            try:
                self._on_notice(old, new)
            except Exception:
                log.exception("Could not report catalog notice")

    def notify_changed(self) -> None:
        """The catalog changed (any thread, usually the GUI thread): bump the counter and
        upload after the debounce pause. No file access here; the worker thread saves the counter."""
        with self._lock:
            self._persisted.client_seq += 1
            due = self._clock() + self._debounce
            if self._failures and self._due is not None:
                due = max(due, self._due)  # not faster than the pause after a failure
            self._due = due
            self._dirty = True
        self._wake.set()

    def start(self) -> None:
        removed = remove_leftovers(self._dir)
        if removed:
            log.info("Removed %d leftover catalog backup temp file(s)", removed)
        self._thread = threading.Thread(target=self._run, name="catalog-mirror", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
        with self._lock:
            dirty, self._dirty = self._dirty, False
        if dirty:
            self._save()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                wait = self.step()
            except Exception:
                log.exception("Catalog backup: unexpected error")
                wait = RETRY_S
            self._wake.wait(max(0.05, min(wait, 60.0)))
            self._wake.clear()

    def step(self) -> float:
        """Run one due step; returns seconds until the next one."""
        now = self._clock()
        with self._lock:
            dirty, self._dirty = self._dirty, False
            inflight = self._restore_inflight
        if dirty:
            self._save()
        if inflight:
            return 1.0
        meta = _read_meta(self._db)
        mode = meta.get("mirror_restore")
        if mode is not None:
            if _fingerprint(self._db) != meta.get("mirror_baseline"):
                self._caretaker_changed(meta)
            elif mode == RESTORE_PENDING:
                return self._restore_step(now, meta)
            else:
                self._set_status("held", mode.removeprefix(RESTORE_HOLD))
                return 60.0
        with self._lock:
            if now >= self._next_periodic and (self._due is None or self._due > now):
                self._due = now
            due = self._due
        if due is None or now < due:
            return (due if due is not None else self._next_periodic) - now
        self._upload(now)
        with self._lock:
            nxt = min(self._due if self._due is not None else self._next_periodic, self._next_periodic)
        return max(0.0, nxt - self._clock())

    def _caretaker_changed(self, meta: dict[str, str]) -> None:
        """Changed since the rebuild or pause: the current catalog wins and is backed up."""
        values = dict(END_RESTORE)
        new_notice = meta["catalog_notice"]
        if meta.get("mirror_restore") == RESTORE_PENDING:
            new_notice = catalog_notice_text("changed", meta.get("mirror_aside", "?"))
            values["catalog_notice"] = new_notice
            log.warning("Catalog changed since rebuild: workstation backup will not be restored")
        else:
            log.info("Catalog changed: catalog backup resumed")
        _write_meta(self._db, values)
        with self._lock:
            self._due = self._clock()
            self._first_check_done = True  # the check against the workstation is done
        self._notice(meta["catalog_notice"], new_notice)

    def _upload(self, now: float) -> None:
        with self._lock:
            self._due = None
            client_seq = self._persisted.client_seq
        try:
            data = snapshot_bytes(self._db, self._dir)
            if not self._first_check_done and self._foreign_mirror(data):
                return
            out = self._client.put_catalog_mirror(data, client_seq)
        except Exception as exc:
            self._failed(now, exc)
            return
        with self._lock:
            self._failures = 0
            self._persisted.server_seq = out.seq
            self._persisted.sha256 = out.sha256
            self._next_periodic = now + self._interval
            self._first_check_done = True
        self._save()
        log.info(
            "Catalog backup: version %d on the workstation (client_seq %d%s)",
            out.seq,
            client_seq,
            ", unchanged" if out.unchanged else "",
        )
        self._set_status("ok")

    def _failed(self, now: float, exc: BaseException) -> None:
        with self._lock:
            self._failures += 1
            pause = min(RETRY_MAX_S, RETRY_S * 2 ** (self._failures - 1))
            self._due = max(now + pause, self._due or 0.0)
            failures = self._failures
        detail = describe_error(exc)
        log.warning(
            "Catalog backup failed (attempt %d, next try in %.0f s): %s",
            failures,
            pause,
            detail,
        )
        self._set_status("failed", short_error(exc))

    def _foreign_mirror(self, data: bytes) -> bool:
        """First check: ``True`` (and paused) if the workstation holds a backup of a different
        catalog. Errors other than 404 propagate to the caller (retry)."""
        try:
            remote, seq, sha = self._client.get_catalog_mirror()
        except ApiError as exc:
            if _is_no_mirror(exc):
                self._first_check_done = True
                return False
            raise
        tmp_remote = _temp_path(self._dir, TEMP_PREFIXES[0])
        tmp_local = _temp_path(self._dir, TEMP_PREFIXES[0])
        try:
            tmp_remote.write_bytes(remote)
            tmp_local.write_bytes(data)
            try:
                if sha and hashlib.sha256(remote).hexdigest() != sha:
                    raise MirrorInvalid("checksum mismatch")
                check_catalog_file(tmp_remote)
                same = _fingerprint(tmp_remote) == _fingerprint(tmp_local)
            except (MirrorInvalid, sqlite3.Error) as exc:
                log.warning("Workstation catalog backup (version %d) unusable: %s", seq, exc)
                same = False
            baseline = _fingerprint(tmp_local)
        finally:
            _remove_db_files(tmp_remote)
            _remove_db_files(tmp_local)
        self._first_check_done = True
        if same:
            return False
        reason = f"workstation holds a different catalog (version {seq})"
        log.warning(
            "Catalog backup paused: %s; backing up resumes after the next local change "
            "(see docs/DEPLOYMENT.md, catalog backup)",
            reason,
        )
        _write_meta(self._db, {"mirror_restore": RESTORE_HOLD + reason, "mirror_baseline": baseline})
        self._set_status("held", reason)
        return True

    def _restore_step(self, now: float, meta: dict[str, str]) -> float:
        with self._lock:
            due = self._due
        if due is not None and now < due:
            return due - now
        aside = meta.get("mirror_aside", "?")
        self._set_status("restoring", "")
        try:
            data, seq, sha = self._client.get_catalog_mirror()
        except Exception as exc:
            if _is_no_mirror(exc):
                self._end_restore(meta, catalog_notice_text("no_mirror", aside))
                log.warning("No catalog backup on the workstation: keeping the rebuilt catalog")
                return 0.0
            return self._restore_retry(now, short_error(exc))
        if sha and hashlib.sha256(data).hexdigest() != sha:
            self._sha_failures += 1
            if self._sha_failures < SHA_RETRIES:
                return self._restore_retry(now, "checksum mismatch")
            return self._restore_invalid(meta, seq, "checksum mismatch")
        tmp = _temp_path(self._dir, TEMP_PREFIXES[1])
        handed_over = False
        try:
            tmp.write_bytes(data)
            check_catalog_file(tmp)
            counter = _read_counter(self._db)
            notice = catalog_notice_text("restored", aside, seq=seq)
            prepare_restore_file(tmp, min_class_number=counter, notice=notice)
            check_catalog_file(tmp)
            baseline = meta.get("mirror_baseline", "")
            if _fingerprint(self._db) != baseline:
                return 0.0  # just changed: the next step handles it
            prepared = PreparedRestore(tmp, seq, baseline, notice, meta["catalog_notice"])
            if self._on_restore is None:
                return 60.0
            with self._lock:
                self._restore_inflight = True
            handed_over = True
            log.info("Catalog backup version %d verified, restoring", seq)
            self._on_restore(prepared)
            return 1.0
        except MirrorInvalid as exc:
            return self._restore_invalid(meta, seq, str(exc))
        except (OSError, sqlite3.Error) as exc:
            return self._restore_retry(now, f"{type(exc).__name__}: {exc}"[:200])
        finally:
            if not handed_over:
                _remove_db_files(tmp)

    def _restore_retry(self, now: float, detail: str) -> float:
        with self._lock:
            self._restore_failures += 1
            pause = min(RESTORE_RETRY_MAX_S, RESTORE_RETRY_S * 2 ** (self._restore_failures - 1))
            self._due = now + pause
        log.info("Catalog backup not restored yet (%s), retrying in %.0f s", detail, pause)
        self._set_status("restoring", detail)
        return pause

    def _restore_invalid(self, meta: dict[str, str], seq: int, detail: str) -> float:
        """The newest copy is unusable: do not restore, and do not upload the rebuilt catalog
        either (older copies must stay) until the operator changes something."""
        log.error("Workstation catalog backup (version %d) unusable: %s", seq, detail)
        notice = catalog_notice_text("invalid", meta.get("mirror_aside", "?"), seq=seq, detail=detail)
        reason = f"backup version {seq} unusable ({detail})"
        _write_meta(
            self._db,
            {"mirror_restore": RESTORE_HOLD + reason, "mirror_aside": None, "catalog_notice": notice},
        )
        self._notice(meta["catalog_notice"], notice)
        self._set_status("held", reason)
        return 0.0

    def _end_restore(self, meta: dict[str, str], notice: str) -> None:
        _write_meta(self._db, {**END_RESTORE, "catalog_notice": notice})
        with self._lock:
            self._due = self._clock()
            self._first_check_done = True  # the check against the workstation is done
        self._notice(meta["catalog_notice"], notice)

    def apply_restore(self, repository: SqliteRepository, prepared: PreparedRestore) -> bool:
        """GUI thread: put the prepared copy in place if nothing changed since the rebuild.
        ``True``: replaced (the caller reloads the catalog)."""
        replaced = False
        try:
            replaced = repository.replace_database(prepared.path, prepared.baseline)
        except Exception:
            log.exception("Could not apply catalog backup; retrying")
            with self._lock:
                self._restore_failures += 1
                self._due = self._clock() + RESTORE_RETRY_S
        finally:
            _remove_db_files(prepared.path)
            with self._lock:
                self._restore_inflight = False
        if replaced:
            log.warning("Catalog restored from workstation backup (version %d)", prepared.seq)
            with self._lock:
                self._due = self._clock() + self._debounce
                self._first_check_done = True  # the check against the workstation is done
            self._notice(prepared.previous_notice, prepared.notice)
            self._set_status("ok" if self._persisted.server_seq is not None else "idle")
        self._wake.set()
        return replaced


def _read_counter(db_path: Path) -> int:
    conn = sqlite3.connect(_ro_uri(db_path), uri=True, timeout=10)
    try:
        row = conn.execute("SELECT value FROM metadata WHERE key = 'next_class_number'").fetchone()
    finally:
        conn.close()
    return int(row[0]) if row else 0


def short_error(exc: BaseException) -> str:
    """Short form for the overview."""
    if isinstance(exc, ApiError):
        return f"{exc.status} {exc.error_code}"
    if isinstance(exc, MirrorInvalid):
        return str(exc)
    if isinstance(exc, (OSError, sqlite3.Error)):
        return f"{type(exc).__name__}: {exc}"[:120]
    return "no connection" if isinstance(exc, TransportError) else type(exc).__name__


__all__ = [
    "CatalogMirror",
    "MirrorInvalid",
    "MirrorStatus",
    "PreparedRestore",
    "check_catalog_file",
    "remove_leftovers",
    "snapshot_bytes",
]
