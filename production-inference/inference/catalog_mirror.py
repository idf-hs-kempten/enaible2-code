"""Copies of the GUI catalog, kept on the workstation so the host backup includes them.

    <directory>/<NNNNNN>.db     the received bytes
    <directory>/<NNNNNN>.json   sidecar, written last

A copy counts only if its sidecar exists and size and sha256 match. An upload identical to
the newest copy stores nothing. Numbers are taken with `os.link`, which fails on an existing
name, so concurrent uploads need no lock.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

from enaible2_core.bundle.io import atomic_write_text, fsync_dir
from enaible2_core.station.api import CATALOG_MIRROR_KEEP, CATALOG_MIRROR_MAX_BYTES, CatalogMirrorOut
from inference.clock import StationClock
from inference.session import now_iso

logger = logging.getLogger(__name__)

NAME = re.compile(r"^(\d{6,})\.db$")


class InvalidCatalog(ValueError):
    """The bytes are not a usable SQLite database."""


@dataclass(frozen=True)
class MirrorCopy:
    path: Path
    meta: CatalogMirrorOut


class CatalogMirror:
    def __init__(
        self,
        directory: Path,
        clock: StationClock,
        *,
        keep: int = CATALOG_MIRROR_KEEP,
        max_bytes: int = CATALOG_MIRROR_MAX_BYTES,
    ) -> None:
        self.dir = Path(directory)
        self.clock = clock
        self.keep = max(1, keep)
        self.max_bytes = max_bytes

    # ------------------------------------------------------------------ read

    def _numbers(self) -> list[int]:
        if not self.dir.is_dir():
            return []
        found = []
        for entry in self.dir.iterdir():
            match = NAME.match(entry.name)
            if match:
                found.append(int(match.group(1)))
        return sorted(found)

    def _path(self, seq: int, suffix: str) -> Path:
        return self.dir / f"{seq:06d}{suffix}"

    def _read(self, seq: int, *, verify: bool) -> MirrorCopy | None:
        """A complete copy, or `None` if the sidecar is missing or does not match."""
        db, sidecar = self._path(seq, ".db"), self._path(seq, ".json")
        try:
            meta = CatalogMirrorOut.model_validate_json(sidecar.read_text(encoding="utf-8"))
            if meta.seq != seq or db.stat().st_size != meta.bytes:
                return None
            if verify and _sha256(db.read_bytes()) != meta.sha256:
                logger.error("catalog mirror %s does not match its sha256; not used", db.name)
                return None
        except (OSError, ValueError):
            return None
        return MirrorCopy(db, meta)

    def newest(self, *, verify: bool = True) -> MirrorCopy | None:
        """The newest complete copy (with `verify`, also checked against its sha256)."""
        for seq in reversed(self._numbers()):
            copy = self._read(seq, verify=verify)
            if copy is not None:
                return copy
        return None

    # ------------------------------------------------------------------ store

    def store(self, data: bytes, *, client_seq: int | None = None) -> CatalogMirrorOut:
        if len(data) > self.max_bytes:
            raise InvalidCatalog(f"catalog larger than {self.max_bytes} bytes")
        digest = _sha256(data)
        latest = self.newest()
        if latest is not None and latest.meta.sha256 == digest:
            return latest.meta.model_copy(update={"unchanged": True})
        self.dir.mkdir(parents=True, exist_ok=True)
        self._check(data)
        seq = self._link(data, (self._numbers() or [0])[-1] + 1)
        stamp = self.clock.stamp()
        meta = CatalogMirrorOut(
            seq=seq,
            bytes=len(data),
            sha256=digest,
            client_seq=client_seq,
            received_wall=now_iso(),
            boot_seq=stamp.boot_seq,
            mono_s=stamp.mono_s,
        )
        atomic_write_text(self._path(seq, ".json"), meta.model_dump_json(indent=2) + "\n")
        logger.info("catalog mirror %06d stored (%d bytes, client_seq %s)", seq, len(data), client_seq)
        self._prune()
        return meta

    def _temp(self, name: str) -> Path:
        return self.dir / f".{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"

    def _check(self, data: bytes) -> None:
        """`quick_check` on a copy, since opening may modify the file."""
        probe = self._temp("catalog-check")
        try:
            probe.write_bytes(data)
            try:
                conn = sqlite3.connect(f"file:{probe}?mode=rw", uri=True, timeout=5)
                try:
                    rows = conn.execute("PRAGMA quick_check").fetchall()
                    tables = conn.execute(
                        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'"
                    ).fetchone()
                finally:
                    conn.close()
            except sqlite3.Error as error:
                raise InvalidCatalog(f"not a SQLite database: {error}") from error
            result = "; ".join(str(r[0]) for r in rows)
            if result != "ok":
                raise InvalidCatalog(f"quick_check: {result[:300]}")
            if not tables or int(tables[0]) == 0:
                raise InvalidCatalog("the database has no tables")
        finally:
            for extra in ("", "-journal", "-wal", "-shm"):
                with contextlib.suppress(FileNotFoundError):
                    Path(f"{probe}{extra}").unlink()

    def _link(self, data: bytes, first: int) -> int:
        """Write the bytes durably and link them to the first free number from `first`."""
        tmp = self._temp("catalog")
        try:
            with tmp.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            seq = first
            while True:
                try:
                    os.link(tmp, self._path(seq, ".db"))
                    break
                except FileExistsError:
                    seq += 1
            fsync_dir(self.dir)
            return seq
        finally:
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()

    def _prune(self) -> None:
        """Keep the `keep` newest complete copies and remove older or incomplete ones."""
        numbers = self._numbers()
        complete = [n for n in numbers if self._read(n, verify=False) is not None]
        if not complete:
            return
        kept = set(complete[-self.keep :])
        for seq in numbers:
            if seq in kept or seq > complete[-1]:
                continue  # newer than the newest complete copy: an upload in progress
            for suffix in (".json", ".db"):  # sidecar first: without it the copy no longer counts
                with contextlib.suppress(FileNotFoundError):
                    self._path(seq, suffix).unlink()
            logger.info("catalog mirror %06d removed (keeping %d)", seq, self.keep)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def describe(copy: MirrorCopy) -> dict[str, str]:
    """Response headers of `GET /catalog/mirror`."""
    return {
        "X-Mirror-Seq": str(copy.meta.seq),
        "X-Mirror-Sha256": copy.meta.sha256,
        "Content-Disposition": f'attachment; filename="catalog-mirror-{copy.meta.seq:06d}.db"',
    }


__all__ = ["CatalogMirror", "InvalidCatalog", "MirrorCopy", "describe"]
