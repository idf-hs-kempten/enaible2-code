"""Free disk space, in one unit, and what it means for the station.

Inference and training both decide on free space (write images or not, delete old data,
pause a job). This module is the one place both read it from, in decimal GB.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal

from enaible2_core.station.config import LogSettings

GB = 1e9

DiskLevel = Literal["ok", "low", "critical"]


def free_gb(path: str | Path) -> float:
    """Free space of the filesystem holding `path` (or its nearest existing parent)."""
    target = Path(path)
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free / GB


def level(free: float, settings: LogSettings) -> DiskLevel:
    """`low` below `min_free_gb` (no images, delete old data), `critical` below
    `critical_free_gb` (the operator is told)."""
    if free < settings.critical_gb:
        return "critical"
    if free < settings.min_free_gb:
        return "low"
    return "ok"


def tree_gb(path: str | Path) -> float:
    """Bytes under `path`, as GB. Missing paths count as empty; unreadable entries are
    skipped, so a report does not fail because one file vanished while it was counted."""
    total = 0
    for root, _dirs, files in os.walk(path, onerror=lambda _error: None):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
            except OSError:
                continue
    return total / GB
