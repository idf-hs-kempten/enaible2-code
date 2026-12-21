"""Optional factory sprites, shown for parts without teach-in captures (`GET /sprites`).

The library is `<sprites_dir>/<class_id>/<id>.png` with `sprites.records.json` next to it.
Files are content-addressed and never change, so rendered JPEGs are cached without expiry.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RECORDS_NAME = "sprites.records.json"
SPRITE_ID = re.compile(r"^[0-9a-f]{12}$")
KINDS = ("thumb", "image")


class FactorySprites:
    def __init__(self, sprites_dir: Path, cache_dir: Path) -> None:
        self.sprites_dir = sprites_dir
        self.cache = cache_dir / "factory-sprites"
        self._order: dict[int, list[str]] | None = None
        self._order_key: tuple[float, int] | None = None

    def _records_key(self) -> tuple[float, int] | None:
        try:
            stat = (self.sprites_dir.parent / RECORDS_NAME).stat()
        except OSError:
            return None
        return stat.st_mtime, stat.st_size

    def _clean_first(self) -> dict[int, list[str]]:
        """Sprite ids per class, those without QC violations first."""
        key = self._records_key()
        if self._order is not None and key == self._order_key:
            return self._order
        order: dict[int, list[tuple[bool, str]]] = {}
        if key is not None:
            try:
                records: list[dict[str, Any]] = json.loads(
                    (self.sprites_dir.parent / RECORDS_NAME).read_text(encoding="utf-8")
                )
                for record in records:
                    stem = Path(str(record["file"])).stem
                    flagged = bool((record.get("qc") or {}).get("violations"))
                    order.setdefault(int(record["class_id"]), []).append((flagged, stem))
            except (OSError, ValueError, KeyError, TypeError) as error:
                logger.warning("factory sprite records unreadable, ordering by name: %s", error)
                order = {}
        self._order = {c: [stem for _, stem in sorted(items)] for c, items in order.items()}
        self._order_key = key
        return self._order

    def ids(self, class_id: int) -> list[str]:
        folder = self.sprites_dir / str(class_id)
        try:
            present = {p.stem for p in folder.glob("*.png") if SPRITE_ID.match(p.stem)}
        except OSError:
            return []
        ranked = [s for s in self._clean_first().get(class_id, []) if s in present]
        return ranked + sorted(present - set(ranked))

    def source(self, class_id: int, sprite_id: str) -> Path | None:
        if class_id < 0 or not SPRITE_ID.match(sprite_id):
            return None
        path = self.sprites_dir / str(class_id) / f"{sprite_id}.png"
        return path if path.is_file() else None

    def rendered(self, class_id: int, sprite_id: str, kind: str) -> Path:
        return self.cache / f"{class_id}-{sprite_id}.{kind}.jpg"
