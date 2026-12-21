"""Atomic file writes: write next to the target, then rename.

The target gets a new inode, so other hard links to it (corpus versions) stay unchanged.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO


def write_text(path: Path, text: str, *, encoding: str = "utf-8") -> Path:
    return _replace(path, text.encode(encoding))


def write_bytes(path: Path, payload: bytes) -> Path:
    return _replace(path, payload)


@contextmanager
def opened(path: Path, *, encoding: str = "utf-8") -> Iterator[IO[str]]:
    """Like `path.open("w")` on a sibling file renamed at the end; removed on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding=encoding) as handle:
            yield handle
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _replace(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return path
