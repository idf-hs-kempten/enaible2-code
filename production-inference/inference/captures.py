"""Teach-in captures: the images production-training turns into a new class.

    <captures_dir>/<class_id>/<capture_id>.jpg         the image
    <captures_dir>/<class_id>/<capture_id>.json        sidecar: metadata and SAM3 detections
    <captures_dir>/<class_id>/<capture_id>.sprite.png  cut-out sprite
    <cache_dir>/previews-v3/<capture_id>[.thumb].jpg   previews, generated on demand

The sidecar is written last, so a capture exists exactly when its sidecar does.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import shutil
import threading
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from enaible2_core.bundle.io import atomic_write_bytes, atomic_write_text
from enaible2_core.station.api import CaptureOut, CaptureSetOut, CaptureSetsOut, capture_fingerprint
from inference.clock import StationClock
from inference.session import now_iso
from inference.sprites import OK, REASON_TEXT, SPRITE_SUFFIX, CaptureSprite, cut_capture

logger = logging.getLogger(__name__)

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
METADATA_KEYS = ("class_id", "exemplar", "placement", "index", "kind")


class CaptureConflict(ValueError):
    """The id exists with other metadata."""


def max_extent(detections: list[dict[str, Any]]) -> int:
    """Longest box side over all detections, rounded up."""
    sides = [max(d["box_xywh"][2], d["box_xywh"][3]) for d in detections]
    return math.ceil(max(sides, default=0))


def needs_sprite(meta: dict[str, Any]) -> bool:
    return meta.get("sprite") is None


def valid_id(capture_id: str) -> bool:
    return bool(SAFE_ID.match(capture_id)) and ".." not in capture_id


class CaptureStore:
    def __init__(self, root: Path, cache_dir: Path, clock: StationClock | None = None) -> None:
        self.root = Path(root)
        # Bump with every change of `images.draw_preview` or of the thumbnails: previews in
        # an old folder are never served again.
        self.previews = Path(cache_dir) / "previews-v3"
        self.clock = clock or StationClock(self.root.parent / "boot.json")
        self.lock = threading.Lock()

    def _sidecars(self, capture_id: str) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(self.root.glob(f"*/{capture_id}.json"))

    def find(self, capture_id: str) -> dict[str, Any] | None:
        for sidecar in self._sidecars(capture_id):
            try:
                data: dict[str, Any] = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("unreadable capture sidecar %s", sidecar)
                continue
            data["_dir"] = str(sidecar.parent)
            return data
        return None

    def image_path(self, meta: dict[str, Any]) -> Path:
        return Path(meta["_dir"]) / f"{meta['capture_id']}.jpg"

    def sprite_path(self, meta: dict[str, Any]) -> Path:
        return Path(meta["_dir"]) / f"{meta['capture_id']}{SPRITE_SUFFIX}"

    def sprite_png(self, meta: dict[str, Any]) -> bytes | None:
        """The sprite PNG bytes, if there is a sprite and its hash matches."""
        entry = meta.get("sprite") or {}
        if entry.get("reason") != OK:
            return None
        try:
            data = self.sprite_path(meta).read_bytes()
        except OSError:
            return None
        return data if hashlib.sha256(data).hexdigest() == entry.get("sha256") else None

    def ensure_sprite(self, capture_id: str) -> dict[str, Any] | None:
        """Cut a missing sprite, then update the sidecar. Returns the sidecar."""
        meta = self.find(capture_id)
        if meta is None or not needs_sprite(meta):
            return meta
        try:
            jpeg = self.image_path(meta).read_bytes()
        except OSError:
            return meta
        result = cut_capture(jpeg, meta.get("detections") or [])
        with self.lock:
            again = self.find(capture_id)
            if again is None or not needs_sprite(again):
                return again
            folder = Path(again["_dir"])
            self._write_sprite(folder, capture_id, again, result)
            return self.find(capture_id)

    def _write_sprite(
        self, folder: Path, capture_id: str, meta: dict[str, Any], result: CaptureSprite
    ) -> None:
        file_name = f"{capture_id}{SPRITE_SUFFIX}"
        if result.png is not None:
            atomic_write_bytes(folder / file_name, result.png)
        sidecar = {k: v for k, v in meta.items() if k != "_dir"}
        sidecar["sprite"] = result.sidecar(file_name)
        atomic_write_text(folder / f"{capture_id}.json", json.dumps(sidecar, ensure_ascii=False) + "\n")

    def backfill_sprites(self) -> int:
        """Cut the sprites of all captures without one."""
        done = 0
        if not self.root.is_dir():
            return 0
        for sidecar in sorted(self.root.glob("[0-9]*/*.json")):
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not needs_sprite(meta):
                continue
            try:
                self.ensure_sprite(str(meta["capture_id"]))
                done += 1
            except Exception:  # one broken capture does not stop the others
                logger.exception("sprite for capture %s", meta.get("capture_id"))
        return done

    @staticmethod
    def out(meta: dict[str, Any]) -> CaptureOut:
        return CaptureOut(
            capture_id=meta["capture_id"],
            class_id=int(meta["class_id"]),
            exemplar=int(meta["exemplar"]),
            placement=int(meta["placement"]),
            index=int(meta["index"]),
            kind=meta["kind"],
            n_detections=len(meta.get("detections", [])),
            preview_url=f"/captures/{meta['capture_id']}/preview.jpg",
            max_extent_px=max_extent(meta.get("detections", [])),
            thumb_url=f"/captures/{meta['capture_id']}/thumb.jpg",
            sprite_note=REASON_TEXT.get(str((meta.get("sprite") or {}).get("reason", OK)), ""),
        )

    def preview_files(self, capture_id: str) -> tuple[Path, Path]:
        return self.previews / f"{capture_id}.jpg", self.previews / f"{capture_id}.thumb.jpg"

    def check_existing(self, capture_id: str, metadata: dict[str, Any]) -> CaptureOut | None:
        found = self.find(capture_id)
        if found is None:
            return None
        differs = [k for k in METADATA_KEYS if found.get(k) != metadata.get(k)]
        if differs:
            raise CaptureConflict(
                f"capture {capture_id} exists with other {', '.join(differs)}; use a new capture_id"
            )
        return self.out(found)

    def store(
        self,
        capture_id: str,
        metadata: dict[str, Any],
        jpeg: bytes,
        *,
        image_size: tuple[int, int],
        detections: list[dict[str, Any]],
        bundle_id: str | None,
        sprite: CaptureSprite | None = None,
    ) -> CaptureOut:
        """Write image, sprite, then sidecar."""
        folder = self.root / str(int(metadata["class_id"]))
        atomic_write_bytes(folder / f"{capture_id}.jpg", jpeg)
        if sprite is not None and sprite.png is not None:
            atomic_write_bytes(folder / f"{capture_id}{SPRITE_SUFFIX}", sprite.png)
        stamp = self.clock.stamp()
        sidecar = {
            "capture_id": capture_id,
            **{k: metadata[k] for k in METADATA_KEYS},
            "created_at": now_iso(),
            "boot_seq": stamp.boot_seq,
            "mono_s": stamp.mono_s,
            "image": {"width": image_size[0], "height": image_size[1], "bytes": len(jpeg)},
            "bundle_id": bundle_id,
            "detections": detections,
        }
        if sprite is not None:
            sidecar["sprite"] = sprite.sidecar(f"{capture_id}{SPRITE_SUFFIX}")
        atomic_write_text(folder / f"{capture_id}.json", json.dumps(sidecar, ensure_ascii=False) + "\n")
        sidecar["_dir"] = str(folder)
        return self.out(sidecar)

    def delete(self, capture_id: str) -> bool:
        removed = False
        for sidecar in self._sidecars(capture_id):
            # Sidecar first: without it the capture no longer exists, whatever happens next.
            sidecar.unlink(missing_ok=True)
            (sidecar.parent / f"{capture_id}.jpg").unlink(missing_ok=True)
            (sidecar.parent / f"{capture_id}{SPRITE_SUFFIX}").unlink(missing_ok=True)
            removed = True
        for cached in self.preview_files(capture_id):
            cached.unlink(missing_ok=True)
        return removed

    def retire_class(self, class_id: int) -> tuple[int, Path | None]:
        """Rename the class folder out of the way; the caller holds `lock`.

        A reader sees all old captures or none. The attic is removed later by `purge_attic`, or at
        the next start after a crash.
        """
        folder = self.root / str(int(class_id))
        if not folder.is_dir():
            return 0, None
        count = sum(1 for _ in folder.glob("*.json"))
        attic = self.root / f".deleted-{int(class_id)}-{uuid.uuid4().hex}"
        folder.rename(attic)
        return count, attic

    def purge_attic(self, attic: Path) -> None:
        """Remove an attic and the previews of its captures; needs no lock."""
        for sidecar in attic.glob("*.json"):
            for cached in self.preview_files(sidecar.stem):
                cached.unlink(missing_ok=True)
        shutil.rmtree(attic, ignore_errors=True)

    def summary(self, class_id: int, *, with_captures: bool = False) -> CaptureSetOut:
        """Counts and fingerprint of one class; `with_captures` also lists every capture."""
        folder = self.root / str(int(class_id))
        listed: list[dict[str, Any]] = []
        exemplars: Counter[int] = Counter()
        n = with_detections = 0
        pairs: list[str] = []
        if folder.is_dir():
            for sidecar in sorted(folder.glob("*.json")):
                if not sidecar.with_suffix(".jpg").is_file():
                    continue
                # The fingerprint counts every pair on disk, like production-training when
                # it freezes a job's captures (`training.captures.fingerprints`).
                pairs.append(sidecar.stem)
                try:
                    data = json.loads(sidecar.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                n += 1
                if with_captures:
                    listed.append(data)
                exemplars[int(data.get("exemplar", 0))] += 1
                if data.get("detections"):
                    with_detections += 1
        return CaptureSetOut(
            class_id=int(class_id),
            n_images=n,
            exemplars=dict(sorted(exemplars.items())),
            n_with_detections=with_detections,
            fingerprint=capture_fingerprint(pairs) if pairs else "",
            captures=self._listed(listed),
        )

    def _listed(self, metas: list[dict[str, Any]]) -> list[CaptureOut]:
        out: list[CaptureOut] = []
        for meta in metas:
            try:
                out.append(self.out(meta))
            except (KeyError, ValueError, TypeError):
                logger.warning("capture sidecar %s incomplete, not listed", meta.get("capture_id"))
        return sorted(out, key=lambda c: (c.exemplar, c.placement, c.index))

    def summaries(self) -> CaptureSetsOut:
        """Every class folder with at least one capture."""
        sets: list[CaptureSetOut] = []
        if self.root.is_dir():
            for folder in sorted(self.root.iterdir(), key=lambda p: p.name):
                if folder.is_dir() and folder.name.isdigit():
                    summary = self.summary(int(folder.name))
                    if summary.fingerprint:
                        sets.append(summary)
        sets.sort(key=lambda s: s.class_id)
        return CaptureSetsOut(sets=sets)

    def newest_with_detections(self) -> dict[str, Any] | None:
        """The most recent capture with at least one detection, or `None`."""
        best: tuple[tuple[int, float], dict[str, Any]] | None = None
        if not self.root.is_dir():
            return None
        for sidecar in self.root.glob("[0-9]*/*.json"):
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                key = (int(meta.get("boot_seq") or 0), float(meta.get("mono_s") or 0.0))
            except (OSError, ValueError, TypeError):
                continue
            if not meta.get("detections") or not sidecar.with_suffix(".jpg").is_file():
                continue
            if best is None or key > best[0]:
                meta["_dir"] = str(sidecar.parent)
                best = (key, meta)
        return None if best is None else best[1]

    def count(self, class_id: int) -> int:
        return self.summary(class_id).n_images
