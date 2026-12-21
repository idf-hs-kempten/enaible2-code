"""Remove leftovers of writes interrupted by a crash or power loss.

Runs before the service writes anything, so every temp file found belongs to a dead
predecessor. A leftover deletion attic of a class is a finished deletion that only needs
cleaning up. Captures themselves are never touched.
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

TEMP_NAME = re.compile(r"^\..+\.\d+\.[0-9a-f]{8}\.tmp$")
"""`atomic_write_bytes`/`atomic_symlink`: `.<name>.<pid>.<uuid4 hex[:8]>.tmp`."""

ATTIC_NAME = re.compile(r"^\.deleted-\d+-.+$")
"""`CaptureStore.retire_class`: `.deleted-<class_id>-<unique>`."""

OLD_PREVIEWS = "previews"
"""Obsolete preview cache directory."""


def remove_temp_files(directory: Path, *, depth: int = 0) -> int:
    """Remove `atomic_write_bytes` temp files in `directory`, up to `depth` levels below."""
    if not directory.is_dir():
        return 0
    removed = 0
    try:
        entries = list(directory.iterdir())
    except OSError as error:
        logger.warning("cannot list %s: %s", directory, error)
        return 0
    for entry in entries:
        try:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if depth > 0:
                    removed += remove_temp_files(entry, depth=depth - 1)
            elif TEMP_NAME.match(entry.name):
                entry.unlink()
                removed += 1
        except OSError as error:
            logger.warning("cannot remove leftover %s: %s", entry, error)
    if removed:
        logger.info("removed %d leftover temp files under %s", removed, directory)
    return removed


def attics(captures_dir: Path) -> list[Path]:
    if not captures_dir.is_dir():
        return []
    return sorted(p for p in captures_dir.iterdir() if p.is_dir() and ATTIC_NAME.match(p.name))


def remove_old_previews(cache_dir: Path) -> bool:
    old = cache_dir / OLD_PREVIEWS
    if not old.is_dir():
        return False
    shutil.rmtree(old, ignore_errors=True)
    logger.info("removed the old preview cache %s", old)
    return not old.exists()
