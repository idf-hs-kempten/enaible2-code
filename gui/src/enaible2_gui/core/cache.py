"""On-disk cache of the last known StationConfig and catalog, used while the workstation is down."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

TEMP_SUFFIX = ".tmp"
"""Temp files of ``atomic_write_bytes`` end so; a leftover one (power loss) is never used."""


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write via temp file + fsync + rename + directory fsync (power-loss safe): the file
    is always either the old complete one or the new complete one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=TEMP_SUFFIX, dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        Path(tmp).replace(path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    try:
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass


def atomic_write_text(path: Path, text: str) -> None:
    """Text variant of ``atomic_write_bytes`` (UTF-8)."""
    atomic_write_bytes(path, text.encode("utf-8"))


def is_jpeg(data: bytes) -> bool:
    """Complete JPEG: start (SOI) and end marker (EOI); a truncated download has no EOI."""
    return len(data) > 4 and data[:2] == b"\xff\xd8" and data.rstrip(b"\x00")[-2:] == b"\xff\xd9"


def cached_jpeg_ok(path: Path) -> bool:
    """A cached JPEG that is not empty and not truncated (reads only head and tail)."""
    try:
        with path.open("rb") as fh:
            head = fh.read(2)
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 64))
            tail = fh.read()
    except OSError:
        return False
    return size > 4 and head == b"\xff\xd8" and tail.rstrip(b"\x00")[-2:] == b"\xff\xd9"


class JsonCache:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def save(self, name: str, model: BaseModel) -> None:
        try:
            atomic_write_text(self.path(name), model.model_dump_json(indent=2))
        except OSError:
            log.exception("Cannot write cache %s", name)

    def load(self, name: str, model: type[M]) -> M | None:
        path = self.path(name)
        try:
            return model.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None
        except Exception:
            log.warning("Cache %s invalid, ignored", path, exc_info=True)
            return None
