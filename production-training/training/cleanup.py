"""Delete intermediate data of finished jobs, keeping job.json, logs and small reports.

Symlinks are never followed.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Iterable
from pathlib import Path

from enaible2_core.station import disk

logger = logging.getLogger(__name__)

REPORT_SUFFIXES = frozenset({".json", ".md", ".yaml", ".yml", ".txt", ".csv", ".log"})
REPORT_MAX_BYTES = 5 * 1024 * 1024
STRIPPED_MARKER = ".stripped"


def free_gb(path: Path) -> float:
    """Free space in GB (1e9); 0 if it cannot be measured."""
    try:
        return disk.free_gb(path)
    except OSError:
        return 0.0


def _keep(path: Path) -> bool:
    if path.name.startswith(".done"):
        return False  # without its outputs the stage is no longer done
    if path.suffix.lower() not in REPORT_SUFFIXES:
        return False
    try:
        return path.stat().st_size <= REPORT_MAX_BYTES
    except OSError:
        return False


def strip_job_dir(job_dir: Path) -> int:
    """Delete everything but logs and reports; returns the bytes freed."""
    freed = 0
    if not job_dir.is_dir():
        return 0
    for child in sorted(job_dir.iterdir()):
        if child.name in {"logs", "job.json", STRIPPED_MARKER} or not child.is_dir() or child.is_symlink():
            continue
        for current, dirs, files in os.walk(child, topdown=False, followlinks=False):
            base = Path(current)
            for name in files:
                path = base / name
                if path.is_symlink():
                    path.unlink(missing_ok=True)
                    continue
                if _keep(path):
                    continue
                with contextlib.suppress(OSError):
                    freed += path.stat().st_size
                    path.unlink()
            for name in dirs:
                path = base / name
                if path.is_symlink():
                    path.unlink(missing_ok=True)
                else:
                    with contextlib.suppress(OSError):
                        path.rmdir()  # only empty ones
    (job_dir / STRIPPED_MARKER).touch()
    return freed


DROPPED_MARKER = ".intermediates-dropped"


def _remove(path: Path) -> int:
    """Delete a file, link or tree without following links; returns the bytes freed."""
    freed = 0
    if path.is_symlink() or path.is_file():
        with contextlib.suppress(OSError):
            freed = 0 if path.is_symlink() else path.stat().st_size
            path.unlink()
        return freed
    if not path.is_dir():
        return 0
    for current, dirs, files in os.walk(path, topdown=False, followlinks=False):
        base = Path(current)
        for name in files:
            entry = base / name
            with contextlib.suppress(OSError):
                if not entry.is_symlink():
                    freed += entry.stat().st_size
                entry.unlink()
        for name in dirs:
            entry = base / name
            with contextlib.suppress(OSError):
                if entry.is_symlink():
                    entry.unlink()
                else:
                    entry.rmdir()
    with contextlib.suppress(OSError):
        path.rmdir()
    return freed


def drop_intermediates(job_dir: Path) -> int:
    """Delete the corpus stage tree and training checkpoints; returns the bytes freed.

    The corpus marker goes too, so a resumed job does not build on a pruned corpus version.
    """
    from training.spec import Layout

    if not job_dir.is_dir() or (job_dir / DROPPED_MARKER).exists() or (job_dir / STRIPPED_MARKER).exists():
        return 0
    layout = Layout(job_dir)
    freed = 0
    layout.marker("corpus").unlink(missing_ok=True)
    freed += _remove(layout.root)
    checkpoints = layout.train_run / "checkpoints"
    freed += _remove(checkpoints)
    (job_dir / DROPPED_MARKER).touch()
    return freed


def is_orphan(job_dir: Path) -> bool:
    """A job directory without logs or stage directories, left by a failed creation."""
    if not job_dir.is_dir() or job_dir.is_symlink():
        return False
    for child in job_dir.iterdir():
        if child.name == "logs" or (child.is_dir() and child.name[:2].isdigit() and child.name[2:3] == "-"):
            return False
    return True


def clear_directory(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(_remove(child) for child in directory.iterdir())


def prune_job_dirs(jobs_dir: Path, ordered_ids: list[str], *, keep: int, protect: set[str]) -> list[str]:
    """Strip all job directories except the `keep` newest and the protected ones."""
    stripped = []
    for position, job_id in enumerate(ordered_ids):
        if position < keep or job_id in protect:
            continue
        job_dir = jobs_dir / job_id
        if not job_dir.is_dir() or (job_dir / STRIPPED_MARKER).exists():
            continue
        freed = strip_job_dir(job_dir)
        logger.info("job %s cleaned up (%.1f GB freed)", job_id, freed / disk.GB)
        stripped.append(job_id)
    return stripped


def make_room(
    jobs_dir: Path,
    candidates: Iterable[str],
    *,
    needed_gb: float,
    free: Callable[[], float],
) -> tuple[float, list[str]]:
    """Strip `candidates` in order until `needed_gb` are free; returns (free, stripped)."""
    current = free()
    stripped: list[str] = []
    for job_id in candidates:
        if current >= needed_gb:
            break
        job_dir = jobs_dir / job_id
        if not job_dir.is_dir() or (job_dir / STRIPPED_MARKER).exists():
            continue
        freed = strip_job_dir(job_dir)
        logger.warning("disk space: job %s cleaned up (%.1f GB freed)", job_id, freed / disk.GB)
        stripped.append(job_id)
        current = free()
    return current, stripped


def prune_corpus(store: Path, *, keep: int, protect: Iterable[int] = ()) -> list[int]:
    """Delete old corpus versions and stale staging directories.

    Versions share scenes through hard links, so a deleted version frees only its own.
    """
    import re
    import shutil

    if not store.is_dir():
        return []
    pattern = re.compile(r"^v(\d+)$")
    versions = sorted(int(m.group(1)) for p in store.iterdir() if p.is_dir() and (m := pattern.match(p.name)))
    link = store / "current"
    current = None
    if link.is_symlink():
        found = pattern.match(str(link.readlink()))
        current = int(found.group(1)) if found else None
    kept = set(versions[-keep:]) | set(protect) | ({current} if current is not None else set())
    removed = []
    for version in versions:
        if version not in kept:
            shutil.rmtree(store / f"v{version}", ignore_errors=True)
            removed.append(version)
    for stale in store.glob(".staging-v*"):
        number = stale.name.removeprefix(".staging-v")
        if number.isdigit() and current is not None and int(number) <= current:
            shutil.rmtree(stale, ignore_errors=True)
    return removed
