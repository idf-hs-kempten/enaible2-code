"""Ordering without a trustworthy wall clock.

The station has no NTP, so decisions use counters: a sequence number per record, `boot_seq`
(boots counted on the data volume) and `mono_s` (monotonic seconds since boot). The wall
clock is recorded for information only.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from enaible2_core.bundle.io import atomic_write_text, exclusive_lock

BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def boot_id(source: Path = BOOT_ID) -> str:
    """The kernel's id of this boot; `""` where there is none (not Linux)."""
    try:
        return source.read_text(encoding="ascii").strip()
    except OSError:
        return ""


def wall_now() -> str:
    """The wall clock as ISO UTC with milliseconds. Information, never an order."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class Stamp:
    boot_seq: int
    mono_s: float
    wall: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class BootCounter:
    """`boot_seq` stored in `path`, incremented whenever the kernel's boot id changes.

    Without a boot id (not Linux) every process start counts as a boot.
    """

    def __init__(self, path: str | Path, *, source: Path = BOOT_ID) -> None:
        self.path = Path(path)
        self._source = source
        self._lock = threading.Lock()
        self._seq: int | None = None

    def current(self) -> int:
        with self._lock:
            if self._seq is None:
                self._seq = self._resolve()
            return self._seq

    def _resolve(self) -> int:
        now = boot_id(self._source)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with exclusive_lock(self.path.with_name(self.path.name + ".lock")):
            stored = self._read()
            seq = int(stored.get("boot_seq", 0))
            if not now or stored.get("boot_id") != now:
                seq += 1
                atomic_write_text(
                    self.path,
                    json.dumps({"boot_id": now, "boot_seq": seq, "first_wall": wall_now()}) + "\n",
                )
            return seq

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def stamp(self) -> Stamp:
        return Stamp(boot_seq=self.current(), mono_s=round(time.monotonic(), 3), wall=wall_now())
