"""Journal of provisional teach-in uploads, so their deletion is retried after a restart.

An upload is journalled before its PUT and released only by an atomic catalog save.
Cleanup addresses single capture ids, never whole classes.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from ..client.api import ClientClosedError, StationClient, StationError, TransportError

log = logging.getLogger(__name__)

PREVIEW_DELETE_ATTEMPTS = 20
PREVIEW_DELETE_PAUSE_S = 0.05
"""Windows refuses to delete a file while it is open, e.g. while the UI still decodes the
preview. Such locks last milliseconds: retry here (about 1 s) before the next sweep."""


class CaptureCleanup:
    def __init__(
        self,
        database: Path,
        client: StationClient,
        preview_dir: Path,
        on_deleted: Callable[[str], None],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._database = database
        self._client = client
        self._endpoint = client.base_url
        self._preview_dir = preview_dir
        self._on_deleted = on_deleted
        self._lock = threading.RLock()
        self._inflight: set[str] = set()
        self._wake = threading.Event()
        self._deadline: float | None = None
        self._clock = clock
        self._started = clock()
        self._uncertain_since: dict[str, float] = {}
        """Begin of the upload window in this process; missing: process start."""
        # The previous process can no longer save these provisional images.
        with self._connect() as db:
            db.execute("UPDATE capture_uploads SET cleanup = 1 WHERE endpoint = ?", (self._endpoint,))
            waiting = db.execute(
                "SELECT COUNT(*) FROM capture_uploads WHERE endpoint = ? AND uncertain_s > 0",
                (self._endpoint,),
            ).fetchone()[0]
        if waiting:
            log.info("%d capture(s) without confirmed response: upload window restarts now", waiting)
        self._thread = threading.Thread(target=self._run, name="capture-cleanup", daemon=True)
        self._thread.start()
        self._wake.set()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(str(self._database), timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, capture_id: str, session: str, upload_timeout_s: float) -> None:
        with self._lock, self._connect() as db:
            db.execute(
                "INSERT INTO capture_uploads (capture_id, endpoint, session, uncertain_s) VALUES (?, ?, ?, ?)",
                (capture_id, self._endpoint, session, 2 * upload_timeout_s + 60),
            )
            self._uncertain_since[capture_id] = self._clock()
            self._inflight.add(capture_id)

    def acknowledged(self, capture_id: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE capture_uploads SET uncertain_s = 0 WHERE capture_id = ?", (capture_id,))
        with self._lock:
            self._uncertain_since.pop(capture_id, None)

    def upload_finished(self, capture_id: str) -> None:
        with self._lock:
            self._inflight.discard(capture_id)
        self._wake.set()

    def wake(self) -> None:
        """Start a sweep now, after ``abandon`` or ``queue`` with ``wake=False``."""
        self._wake.set()

    def abandon(self, session: str, *, wake: bool = True) -> None:
        with self._lock, self._connect() as db:
            db.execute("UPDATE capture_uploads SET cleanup = 1 WHERE session = ?", (session,))
        if wake:
            self._wake.set()

    def queue(self, capture_ids: Iterable[str], *, wake: bool = True) -> None:
        with self._lock, self._connect() as db:
            for capture_id in capture_ids:
                db.execute(
                    "INSERT OR IGNORE INTO capture_uploads (capture_id, endpoint, session, cleanup) "
                    "VALUES (?, ?, '', 1)",
                    (capture_id, self._endpoint),
                )
                db.execute(
                    "UPDATE capture_uploads SET cleanup = 1 WHERE capture_id = ? AND endpoint = ?",
                    (capture_id, self._endpoint),
                )
        if wake:
            self._wake.set()

    def stop(self, timeout: float = 3.0) -> None:
        """Give cleanup a bounded grace period; unresolved IDs remain durable."""
        if self._deadline is None:
            self._deadline = self._clock() + timeout
        self._wake.set()
        self._thread.join(timeout)

    def _sweep(self) -> None:
        with self._connect() as db:
            ids = db.execute(
                "SELECT capture_id, uncertain_s, attempts FROM capture_uploads WHERE endpoint = ? AND cleanup = 1",
                (self._endpoint,),
            ).fetchall()
        for capture_id, uncertain_s, attempts in ids:
            if self._deadline is not None and self._clock() >= self._deadline:
                return
            with self._lock:
                if capture_id in self._inflight:
                    continue  # DELETE must follow the final PUT, including its retries.
                since = self._uncertain_since.get(capture_id, self._started)
            with self._connect() as db:
                db.execute(
                    "UPDATE capture_uploads SET attempts = attempts + 1 WHERE capture_id = ? AND endpoint = ?",
                    (capture_id, self._endpoint),
                )
            try:
                self._client.delete_capture(capture_id, read_timeout_s=2.0)
            except StationError as exc:
                log.warning(
                    "Capture %s: deletion pending (attempt %d), will retry: %s",
                    capture_id,
                    attempts + 1,
                    exc,
                )
                if isinstance(exc, (TransportError, ClientClosedError)):
                    return  # Connection-wide failure: retry the batch on the next sweep.
                continue  # A refusal for one image must not hold up unrelated deletions.
            # A crashed/timed-out PUT may still be processed remotely. An early 404 is
            # not proof it will stay absent: keep deleting throughout the upload window.
            if uncertain_s > 0 and self._clock() - since < uncertain_s:
                continue
            try:
                self._delete_preview(capture_id)
            except OSError:
                log.warning("Preview %s not deleted", capture_id, exc_info=True)
                continue
            with self._connect() as db:
                db.execute(
                    "DELETE FROM capture_uploads WHERE capture_id = ? AND endpoint = ? AND cleanup = 1",
                    (capture_id, self._endpoint),
                )
            with self._lock:
                self._uncertain_since.pop(capture_id, None)
            self._on_deleted(capture_id)

    def _delete_preview(self, capture_id: str) -> None:
        path = self._preview_dir / f"{capture_id}.jpg"
        if path.name != f"{capture_id}.jpg":
            return
        for attempt in range(1, PREVIEW_DELETE_ATTEMPTS + 1):
            try:
                path.unlink(missing_ok=True)
                return
            except PermissionError:
                stopping = self._deadline is not None and self._clock() >= self._deadline
                if stopping or attempt == PREVIEW_DELETE_ATTEMPTS:
                    raise
            time.sleep(PREVIEW_DELETE_PAUSE_S)

    def _run(self) -> None:
        while True:
            self._wake.wait(5.0)
            self._wake.clear()
            try:
                self._sweep()
            except Exception:
                log.exception("Capture cleanup failed; deletion list is kept")
            if self._deadline is not None:
                return
