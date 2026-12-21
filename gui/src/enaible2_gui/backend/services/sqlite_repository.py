"""SQLite catalog of parts and bags.

Each row stores a pydantic model as JSON. The master data is imported only into a new,
empty database; after that the catalog edited in the GUI is authoritative.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path

from ..catalog_data import DEFAULT_DATA_DIR, load_catalog
from ..interfaces import Repository
from ..models import Bag, Part
from ..text import part_number_key

logger = logging.getLogger(__name__)

CORRUPT_SUFFIX = ".corrupt-"
SIDE_FILES = ("-journal", "-wal", "-shm")


# ``metadata`` keys for restoring from the workstation mirror: ``mirror_restore`` (``pending``:
# restore once reachable; ``hold:<reason>``: do not upload until someone edits the catalog),
# ``mirror_baseline`` (``catalog_fingerprint`` after the rebuild) and ``mirror_aside`` (the corrupt file).
RESTORE_PENDING = "pending"
RESTORE_HOLD = "hold:"


def catalog_fingerprint(conn: sqlite3.Connection) -> str:
    """Checksum over everything an operator can change: parts, bags, counter and other
    ``metadata``, and the captures of a teach-in (``capture_uploads``). The notice and the mirror
    keys themselves are excluded."""
    digest = hashlib.sha256()
    for sql in (
        "SELECT class_number, data FROM parts ORDER BY class_number",
        "SELECT id, data FROM bags ORDER BY id",
        "SELECT key, value FROM metadata WHERE substr(key, 1, 7) != 'mirror_' "
        "AND key != 'catalog_notice' ORDER BY key",
        "SELECT capture_id, session FROM capture_uploads ORDER BY capture_id",
    ):
        try:
            rows = conn.execute(sql).fetchall()
        except sqlite3.OperationalError:  # table missing (e.g. a foreign file)
            rows = [("missing",)]
        for row in rows:
            digest.update(repr(tuple(row)).encode("utf-8"))
        digest.update(b"|")
    return digest.hexdigest()


class CatalogCorruptError(sqlite3.DatabaseError):
    """The catalog file is not a sound SQLite database."""


class SqliteRepository(Repository):
    def __init__(
        self,
        db_path: str | Path,
        catalog_dir: str | Path = DEFAULT_DATA_DIR,
        *,
        min_class_number: int = 0,
    ) -> None:
        self._path = Path(db_path)
        self._catalog_dir = Path(catalog_dir)
        self._listeners: list[Callable[[], None]] = []
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        try:
            self._open(self._catalog_dir, min_class_number)
        except Exception:
            self._conn.close()
            raise

    def _open(self, catalog_dir: Path, min_class_number: int) -> None:
        check = self._conn.execute("PRAGMA quick_check").fetchone()
        if check is None or check[0] != "ok":
            raise CatalogCorruptError(f"quick_check: {check[0] if check else 'no answer'}")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS parts (class_number INTEGER PRIMARY KEY, data TEXT NOT NULL)"
        )
        self._conn.execute("CREATE TABLE IF NOT EXISTS bags   (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self._conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS capture_uploads ("
            "capture_id TEXT PRIMARY KEY, endpoint TEXT NOT NULL, session TEXT NOT NULL, "
            "cleanup INTEGER NOT NULL DEFAULT 0, "
            # The upload window of an unconfirmed capture is a duration, not a wall-clock
            # time; ``attempts`` counts deletion attempts.
            "uncertain_s REAL NOT NULL DEFAULT 0, attempts INTEGER NOT NULL DEFAULT 0)"
        )
        self._conn.commit()
        if self._meta("catalog_source") is None:
            if self._is_new():
                # First start: the only time the initial catalog files are read.
                parts, bags = load_catalog(catalog_dir)
                self._import_catalog(parts, bags, min_class_number)
                source = "master_data"
            else:
                logger.info(
                    "Catalog %s has no origin mark: keeping its content, initial files not read", self._path
                )
                source = "existing"
            with self._conn:
                self._set_meta("catalog_source", source)
        elif min_class_number:
            with self._conn:
                self._ensure_class_counter(min_class_number)

    def _is_new(self) -> bool:
        """No part, no bag and no class counter: never used."""
        return (
            self._conn.execute("SELECT 1 FROM parts LIMIT 1").fetchone() is None
            and self._conn.execute("SELECT 1 FROM bags LIMIT 1").fetchone() is None
            and self._meta("next_class_number") is None
        )

    def _meta(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM metadata WHERE key = ?", (key,)).fetchone()
        return str(row[0]) if row else None

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO metadata (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    @property
    def path(self) -> Path:
        return self._path

    def notice(self) -> str:
        """Notice for the UI (e.g. corrupt catalog rebuilt); ``""`` if none."""
        return self._meta("catalog_notice") or ""

    def set_notice(self, text: str) -> None:
        with self._conn:
            self._set_meta("catalog_notice", text)

    def clear_notice(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM metadata WHERE key = 'catalog_notice'")

    def close(self) -> None:
        self._conn.close()

    def add_change_listener(self, listener: Callable[[], None]) -> None:
        """Call ``listener()`` after every committed change to parts, bags or the class
        counter (in the caller's thread)."""
        self._listeners.append(listener)

    def _changed(self) -> None:
        for listener in self._listeners:
            try:
                listener()
            except Exception:
                logger.exception("Catalog change listener failed")

    def replace_database(self, prepared: Path, baseline: str) -> bool:
        """Restore the verified mirror copy if nothing changed since the rebuild.

        Returns False if nothing was replaced. GUI thread only.
        """
        # Short timeout: if another writer holds the file, fail and retry later.
        with closing(sqlite3.connect(str(self._path), timeout=2)) as lock:
            if os.name == "nt":
                # Windows cannot rename a SQLite file under a write lock. Attach the
                # prepared copy and restore the catalog within that same transaction.
                lock.execute("ATTACH DATABASE ? AS mirror", (str(prepared),))
            lock.execute("BEGIN IMMEDIATE")
            row = lock.execute("SELECT value FROM metadata WHERE key = 'mirror_restore'").fetchone()
            if row is None or row[0] != RESTORE_PENDING or catalog_fingerprint(lock) != baseline:
                return False
            counter = lock.execute("SELECT value FROM metadata WHERE key = 'next_class_number'").fetchone()
            minimum = int(counter[0]) if counter else 0
            if os.name == "nt":
                for table, columns in (
                    ("parts", "class_number, data"),
                    ("bags", "id, data"),
                    ("metadata", "key, value"),
                ):
                    lock.execute(f"DELETE FROM main.{table}")
                    lock.execute(f"INSERT INTO main.{table} ({columns}) SELECT {columns} FROM mirror.{table}")
                lock.execute("DELETE FROM main.capture_uploads")
                lock.commit()
            else:
                self._conn.close()
                try:
                    prepared.replace(self._path)
                    _fsync_dir(self._path.parent)
                finally:
                    self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._open(self._catalog_dir, minimum)
        logger.warning("Catalog %s replaced from the workstation mirror", self._path)
        return True

    def _import_catalog(self, parts: list[Part], bags: list[Bag], min_class_number: int = 0) -> None:
        self._validate_import(parts, bags)
        with self._conn:
            for part in parts:
                existing = self.get_part(part.class_number)
                if existing is not None:
                    preserved: dict[str, object] = {
                        "images": existing.images,
                        "instances": existing.instances,
                        "trained": existing.trained,
                        "locally_edited": existing.locally_edited,
                        "retaught_at": existing.retaught_at,
                        "retaught_base_bundle": existing.retaught_base_bundle,
                    }
                    if existing.locally_edited:
                        preserved.update(
                            part_number=existing.part_number,
                            description=existing.description,
                            updated=existing.updated,
                        )
                    part = part.model_copy(update=preserved)
                self._write_part(part)
            for bag in bags:
                existing_bag = self.get_bag(bag.id)
                if existing_bag is not None and existing_bag.locally_edited:
                    bag = bag.model_copy(
                        update={
                            "description": existing_bag.description,
                            "parts": existing_bag.parts,
                            "updated": existing_bag.updated,
                            "locally_edited": True,
                        }
                    )
                self._write_bag(bag)
            max_class = max((part.class_number for part in self.list_parts()), default=-1)
            self._ensure_class_counter(max(max_class + 1, min_class_number))
        logger.info("Imported %d parts and %d packages into %s", len(parts), len(bags), self._path)

    def list_parts(self) -> list[Part]:
        rows = self._conn.execute("SELECT data FROM parts ORDER BY class_number").fetchall()
        return [Part(**json.loads(r[0])) for r in rows]

    def get_part(self, class_number: int) -> Part | None:
        row = self._conn.execute("SELECT data FROM parts WHERE class_number = ?", (class_number,)).fetchone()
        return Part(**json.loads(row[0])) if row else None

    def upsert_part(self, part: Part, *, capture_session: str | None = None) -> None:
        with self._conn:
            self._check_part_number_free(part)
            self._write_part(part)
            self._commit_captures(capture_session)
        self._changed()

    def reserve_class_number(self, taken: Iterable[int] = ()) -> int:
        """Take the next class number now (teach-in starts with it); never reused, and
        above every number in ``taken`` (what the workstation already uses)."""
        with self._conn:
            used = list(taken)
            if used:
                self._ensure_class_counter(max(used) + 1)
            number = self._take_next_class_number()
        self._changed()
        return number

    def create_part(self, part: Part, *, capture_session: str | None = None) -> Part:
        with self._conn:
            if self.get_part(part.class_number) is not None:
                raise ValueError(f"Class number {part.class_number} is already taken")
            self._check_part_number_free(part)
            self._ensure_class_counter(part.class_number + 1)
            self._write_part(part)
            self._commit_captures(capture_session)
        self._changed()
        return part

    def _commit_captures(self, session: str | None) -> None:
        # Saving the part and keeping its images must survive a crash together.
        if session is not None:
            self._conn.execute("DELETE FROM capture_uploads WHERE session = ? AND cleanup = 0", (session,))

    def has_pending_captures(self, endpoint: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM capture_uploads WHERE endpoint = ? LIMIT 1", (endpoint.rstrip("/"),)
            ).fetchone()
            is not None
        )

    def delete_part(self, class_number: int) -> None:
        self._conn.execute("DELETE FROM parts WHERE class_number = ?", (class_number,))
        self._conn.commit()
        self._changed()

    def _write_part(self, part: Part) -> None:
        self._conn.execute(
            "INSERT INTO parts (class_number, data) VALUES (?, ?) "
            "ON CONFLICT(class_number) DO UPDATE SET data = excluded.data",
            (part.class_number, part.model_dump_json()),
        )

    def _check_part_number_free(self, part: Part) -> None:
        key = part_number_key(part.part_number)
        for other in self.list_parts():
            if other.class_number != part.class_number and part_number_key(other.part_number) == key:
                raise ValueError(f"{part.part_number} is already in the catalog")

    def list_bags(self) -> list[Bag]:
        rows = self._conn.execute("SELECT data FROM bags").fetchall()
        return sorted((Bag(**json.loads(r[0])) for r in rows), key=lambda bag: (bag.p_number, bag.id))

    def get_bag(self, bag_id: str) -> Bag | None:
        row = self._conn.execute("SELECT data FROM bags WHERE id = ?", (bag_id,)).fetchone()
        return Bag(**json.loads(row[0])) if row else None

    def upsert_bag(self, bag: Bag) -> None:
        existing = self.get_bag(bag.id)
        if existing is not None:
            bag = bag.model_copy(update={"p_number": existing.p_number})
        elif any(other.p_number == bag.p_number for other in self.list_bags()):
            raise ValueError(f"P{bag.p_number} is already taken")
        with self._conn:
            self._write_bag(bag)
        self._changed()

    def delete_bag(self, bag_id: str) -> None:
        self._conn.execute("DELETE FROM bags WHERE id = ?", (bag_id,))
        self._conn.commit()
        self._changed()

    def _write_bag(self, bag: Bag) -> None:
        self._conn.execute(
            "INSERT INTO bags (id, data) VALUES (?, ?) ON CONFLICT(id) DO UPDATE SET data = excluded.data",
            (bag.id, bag.model_dump_json()),
        )

    def _ensure_class_counter(self, minimum: int) -> None:
        row = self._conn.execute("SELECT value FROM metadata WHERE key = 'next_class_number'").fetchone()
        current = int(row[0]) if row else -1
        next_value = max(current, minimum)
        self._conn.execute(
            "INSERT INTO metadata (key, value) VALUES ('next_class_number', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(next_value),),
        )

    def _take_next_class_number(self) -> int:
        row = self._conn.execute("SELECT value FROM metadata WHERE key = 'next_class_number'").fetchone()
        if row is None:
            self._ensure_class_counter(0)
            row = self._conn.execute("SELECT value FROM metadata WHERE key = 'next_class_number'").fetchone()
        class_number = int(row[0])
        self._conn.execute(
            "UPDATE metadata SET value = ? WHERE key = 'next_class_number'",
            (str(class_number + 1),),
        )
        return class_number

    def _validate_import(self, parts: list[Part], bags: list[Bag]) -> None:
        """The initial catalog must not collide with local records: a part number taught locally
        under another class, or a local bag holding an imported P number."""
        incoming = {p.class_number for p in parts}
        local_numbers = {
            part_number_key(p.part_number): p for p in self.list_parts() if p.class_number not in incoming
        }
        for part in parts:
            clash = local_numbers.get(part_number_key(part.part_number))
            if clash is not None:
                raise ValueError(
                    f"{part.part_number} (class {part.class_number}) is already class {clash.class_number} in the database"
                )
        for incoming_bag in bags:
            for existing_bag in self.list_bags():
                if existing_bag.id == incoming_bag.id and existing_bag.p_number != incoming_bag.p_number:
                    raise ValueError(f"Immutable P number changed for package {incoming_bag.id}")
                if existing_bag.id != incoming_bag.id and existing_bag.p_number == incoming_bag.p_number:
                    raise ValueError(
                        f"P{incoming_bag.p_number} of package {incoming_bag.id} is taken by local bag {existing_bag.id}"
                    )


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _free_aside(path: Path) -> Path:
    n = 1
    while any(Path(f"{path}{side}{CORRUPT_SUFFIX}{n}").exists() for side in ("", *SIDE_FILES)):
        n += 1
    return Path(f"{path}{CORRUPT_SUFFIX}{n}")


def _salvage_class_counter(path: Path) -> int:
    """Best effort: the next class number the broken file knew (0 if unreadable)."""
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    except sqlite3.Error:
        return 0
    found = 0
    try:
        for sql in (
            "SELECT CAST(value AS INTEGER) FROM metadata WHERE key = 'next_class_number'",
            "SELECT MAX(class_number) + 1 FROM parts",
        ):
            try:
                row = conn.execute(sql).fetchone()
            except sqlite3.Error:
                continue
            if row and row[0] is not None:
                found = max(found, int(row[0]))
    finally:
        conn.close()
    return found


LOST = "Changes since then are missing: taught or edited parts, created, edited or deleted bags."


def catalog_notice_text(outcome: str, aside: str | Path, *, seq: int | None = None, detail: str = "") -> str:
    """Notice text for a corrupt catalog, by restore outcome."""
    version = f" (version {seq})" if seq is not None and seq >= 0 else ""
    where = f"The corrupt file was kept at {aside}."
    rebuilt = "The station catalog was corrupt and has been rebuilt from the initial catalog files."
    if outcome == "restored":
        return (
            f"Catalog restored from the workstation backup{version}. The station catalog was corrupt; "
            "changes made after this backup may be missing. " + where
        )
    if outcome == "pending":
        return (
            "The station catalog was corrupt and has been rebuilt provisionally from the initial "
            "catalog files. The workstation backup will be restored as soon as the workstation is "
            "reachable. Until then, do not teach or edit parts or bags, otherwise the provisional "
            "catalog is kept. " + where
        )
    if outcome == "changed":
        return (
            f"{rebuilt} The workstation backup was not restored because the catalog has been edited "
            f"since start; the current catalog is kept. {LOST} Please call a technician. " + where
        )
    if outcome == "no_mirror":
        return f"{rebuilt} The workstation has no catalog backup. {LOST} Please call a technician. " + where
    if outcome == "invalid":
        return (
            f"{rebuilt} The workstation backup{version} is unusable ({detail}) and was not restored. "
            f"{LOST} Please call a technician. " + where
        )
    return f"{rebuilt} {LOST} Please call a technician. " + where


def open_catalog(
    db_path: str | Path, catalog_dir: str | Path = DEFAULT_DATA_DIR, *, restore_from_mirror: bool = False
) -> SqliteRepository:
    """Open the catalog; a corrupt file is moved aside and the catalog rebuilt.

    With `restore_from_mirror` the rebuild is provisional until `core.catalog_mirror`
    restores the workstation's copy.
    """
    path = Path(db_path)
    try:
        return SqliteRepository(path, catalog_dir)
    except sqlite3.DatabaseError as exc:
        logger.error("Catalog %s is corrupt (%s): moving it aside and rebuilding", path, exc)
        aside = _free_aside(path)
        suffix = aside.name[len(path.name) :]
        for side in SIDE_FILES:
            extra = Path(f"{path}{side}")
            if extra.exists():
                extra.replace(Path(f"{path}{side}{suffix}"))
        path.replace(aside)
    counter = _salvage_class_counter(aside)
    repo = SqliteRepository(path, catalog_dir, min_class_number=counter)
    if not restore_from_mirror:
        repo.set_notice(catalog_notice_text("rebuilt", aside))
        return repo
    with repo._conn:
        repo._set_meta("catalog_notice", catalog_notice_text("pending", aside))
        repo._set_meta("mirror_restore", RESTORE_PENDING)
        repo._set_meta("mirror_baseline", catalog_fingerprint(repo._conn))
        repo._set_meta("mirror_aside", str(aside))
    return repo
