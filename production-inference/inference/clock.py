"""Clock stamps for records, without ever failing a write.

If `boot.json` cannot be read or written, the stamp says `boot_seq = 0` (unknown).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from enaible2_core.station.clock import BootCounter, Stamp, wall_now

logger = logging.getLogger(__name__)


class StationClock:
    def __init__(self, path: Path) -> None:
        self.counter = BootCounter(path)
        self._warned = False

    def boot_seq(self) -> int:
        try:
            return self.counter.current()
        except Exception as error:
            if not self._warned:
                logger.error("boot counter %s unusable (%s); boot_seq = 0", self.counter.path, error)
                self._warned = True
            return 0

    def stamp(self) -> Stamp:
        return Stamp(boot_seq=self.boot_seq(), mono_s=round(time.monotonic(), 3), wall=wall_now())
