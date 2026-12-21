"""Versions of a corpus on disk.

Scenes are shared between versions as hard links, so nothing is written in place. A
version is built in `.staging-v<N>`, renamed to `v<N>` and published by atomically
replacing the `current` link.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable
from pathlib import Path

CURRENT = "current"
IMAGES = "images"
SCENES = "_scene"
VERSION = re.compile(r"^v(\d+)$")


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root

    def versions(self) -> list[int]:
        if not self.root.is_dir():
            return []
        found = (VERSION.match(p.name) for p in self.root.iterdir() if p.is_dir())
        return sorted(int(m.group(1)) for m in found if m)

    def current(self) -> int | None:
        link = self.root / CURRENT
        if not link.is_symlink():
            return None
        match = VERSION.match(str(link.readlink()))
        return int(match.group(1)) if match else None

    def path(self, version: int) -> Path:
        return self.root / f"v{version}"

    def staging(self, version: int) -> Path:
        return self.root / f".staging-v{version}"

    def begin(self, version: int) -> Path:
        """The build directory of the next version. A leftover one (aborted run) is refused."""
        if self.path(version).exists():
            raise FileExistsError(f"{self.path(version)} exists already")
        staging = self.staging(version)
        if staging.exists():
            raise FileExistsError(
                f"{staging} is left over from an aborted run; check and remove it"
            )
        (staging / IMAGES).mkdir(parents=True)
        (staging / SCENES).mkdir()
        return staging

    def discard_unpublished(self) -> list[int]:
        """Remove versions newer than `current`: a run ended between rename and publishing.

        Without `current` only a lone `v1` qualifies. More versions mean the link got lost,
        and then nothing is deleted.
        """
        current, versions = self.current(), self.versions()
        if current is None and versions != [1]:
            return []
        stale = [v for v in versions if v > (current or 0)]
        for version in stale:
            shutil.rmtree(self.path(version))
        return stale

    def carry(self, source: int, staging: Path, files: Iterable[tuple[str, str]]) -> int:
        """Hard-link the kept scenes: `(image file, stem)` per scene."""
        base = self.path(source)
        count = 0
        for file_name, stem in files:
            os.link(base / IMAGES / file_name, staging / IMAGES / file_name)
            os.link(base / SCENES / f"{stem}.json", staging / SCENES / f"{stem}.json")
            count += 1
        return count

    def publish(self, staging: Path, version: int) -> Path:
        """Rename to `v<N>`, then move `current` atomically.

        Everything is on disk before each step, so a power cut never publishes half a version.
        """
        target = self.path(version)
        os.sync()
        staging.rename(target)
        self._sync_root()
        link = self.root / CURRENT
        temporary = self.root / f".{CURRENT}-{version}"
        if temporary.is_symlink() or temporary.exists():
            temporary.unlink()
        temporary.symlink_to(target.name)
        temporary.replace(link)
        self._sync_root()
        return target

    def _sync_root(self) -> None:
        handle = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
