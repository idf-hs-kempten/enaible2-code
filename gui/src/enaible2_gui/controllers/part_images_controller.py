"""Teach-in images of the parts, fetched from the workstation and cached locally.

Parts without captures show the factory sprites instead.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, QUrl, Signal

from ..client.api import StationError, describe_error
from ..core.cache import TEMP_SUFFIX, atomic_write_bytes, cached_jpeg_ok, is_jpeg
from ..qt.dispatch import post, run_task
from ..qt.meta import Property, Slot

log = logging.getLogger(__name__)

FACTORY_DIR = "factory"
LIST_RETRY_S = 30.0
"""A parts-list picture that failed (workstation busy or away) is asked for again after this."""


class PartImagesController(QObject):
    changed = Signal()
    thumbsChanged = Signal()
    deleted = Signal(str)

    def __init__(self, station: Any, catalog: Any = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._station = station
        self._catalog = catalog
        self._dir = Path(station.cfg.state_path) / "part-images"
        self._class = -1
        self._generation = 0
        """Answers for an earlier ``load`` are dropped."""
        self._items: list[dict[str, Any]] = []
        self._loading = False
        self._error = ""
        self._deleting = ""
        self._list_thumbs: dict[int, tuple[str, str]] = {}
        """class → (capture-set fingerprint, local thumbnail URL) for the parts list."""
        self._list_pending: set[tuple[int, str]] = set()
        self._list_failed: dict[tuple[int, str], float] = {}
        self._thumbs_revision = 0
        self._poke = QTimer(self)
        self._poke.setSingleShot(True)
        self._poke.timeout.connect(self._bump_thumbs)
        self._previews: deque[str] = deque()
        """Capture ids whose full image is still to be loaded, the next one first."""
        self._preview_busy = ""
        self._remove_stale_files()

    def _file(self, class_number: int, capture_id: str, kind: str, factory: bool = False) -> Path:
        if factory:  # sprite ids are content hashes; one folder for all classes
            return self._dir / FACTORY_DIR / f"{class_number}-{capture_id}.{kind}.jpg"
        return self._dir / str(class_number) / f"{capture_id}.{kind}.jpg"

    @staticmethod
    def _url(path: Path) -> str:
        return QUrl.fromLocalFile(str(path)).toString()

    def _cached(self, class_number: int, capture_id: str, kind: str, factory: bool = False) -> str:
        """Local URL of a sound cached file, ``""`` if there is none (or it is broken)."""
        path = self._file(class_number, capture_id, kind, factory)
        return self._url(path) if cached_jpeg_ok(path) else ""

    def _fetch(self, class_number: int, capture_id: str, kind: str, url: str, factory: bool = False) -> str:
        """Local file URL of one derived JPG; downloads it if the cache has no sound copy
        (worker thread)."""
        path = self._file(class_number, capture_id, kind, factory)
        if not cached_jpeg_ok(path):
            data = self._station.client.get_bytes(url)
            if not is_jpeg(data):
                raise OSError(f"incomplete image ({len(data)} bytes)")
            atomic_write_bytes(path, data)
        return self._url(path)

    def _forget(self, class_number: int, capture_id: str) -> None:
        for kind in ("thumb", "preview"):
            try:
                self._file(class_number, capture_id, kind).unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Image %s not deleted: %s", capture_id, exc)

    def _prune(self, class_number: int, capture_ids: set[str]) -> None:
        """After a fresh list of the workstation: drop cached files of this class whose
        capture is gone there (provably orphaned)."""
        folder = self._dir / str(class_number)
        try:
            files = list(folder.glob("*.jpg"))
        except OSError:
            return
        for path in files:
            capture_id = path.name.split(".", 1)[0]
            if capture_id not in capture_ids:
                try:
                    path.unlink(missing_ok=True)
                    log.info("Removed orphaned thumbnail %s", path.name)
                except OSError as exc:
                    log.warning("Thumbnail %s not removed: %s", path, exc)

    def _remove_stale_files(self) -> None:
        """Leftover temp files (power loss) and files outside a class folder; cache only."""
        if not self._dir.is_dir():
            return
        try:
            stale = [p for p in self._dir.glob(f"*/*{TEMP_SUFFIX}") if p.is_file()]
            stale += [p for p in self._dir.iterdir() if p.is_file()]
        except OSError:
            return
        for path in stale:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("Thumbnail %s not removed: %s", path, exc)

    @Property(int, notify=changed)
    def classNumber(self) -> int:
        return self._class

    @Property(list, notify=changed)
    def items(self) -> list:
        return [dict(i, source=i["preview"]) for i in self._items]

    @Property(bool, notify=changed)
    def factory(self) -> bool:
        """The part has no captures; the images are factory sprites (nothing to delete)."""
        return bool(self._items) and all(i["factory"] for i in self._items)

    @Property(bool, notify=changed)
    def loading(self) -> bool:
        return self._loading

    @Property(str, notify=changed)
    def error(self) -> str:
        return self._error

    @Property(str, notify=changed)
    def deleting(self) -> str:
        """Id of the capture being deleted; empty otherwise."""
        return self._deleting

    @Property(int, notify=thumbsChanged)
    def thumbsRevision(self) -> int:
        return self._thumbs_revision

    @Slot(int)
    def load(self, class_number: int) -> None:
        self._generation += 1
        generation = self._generation
        self._class, self._items, self._error, self._loading = class_number, [], "", True
        self._previews.clear()
        self.changed.emit()
        client = self._station.client

        def work() -> None:
            listed = client.list_captures(class_number).captures
            self._prune(class_number, {c.capture_id for c in listed})
            items = [
                {
                    "factory": False,
                    "previewFailed": False,
                    "id": c.capture_id,
                    "label": f"Sample {c.exemplar} · placement {c.placement} · image {c.index + 1}",
                    "detail": f"{c.n_detections} detected",
                    "detections": c.n_detections,
                    # Why training does not use this image (empty = it does); the thumbnail
                    # shows the cut-out training uses.
                    "note": getattr(c, "sprite_note", "") or "",
                    "thumbUrl": c.thumb_url or c.preview_url,
                    "previewUrl": c.preview_url,
                    "thumb": self._cached(class_number, c.capture_id, "thumb"),
                    "preview": self._cached(class_number, c.capture_id, "preview"),
                }
                for c in listed
            ]
            if not items:  # a factory part: its sprites instead of an empty page
                sprites = client.factory_sprites(class_number).sprites
                items = [
                    {
                        "factory": True,
                        "previewFailed": False,
                        "id": sp.sprite_id,
                        "label": f"Factory image {n}",
                        "detail": "Factory sprite, not captured at this station",
                        "detections": -1,
                        "note": "",
                        "thumbUrl": sp.thumb_url,
                        "previewUrl": sp.image_url,
                        "thumb": self._cached(class_number, sp.sprite_id, "thumb", True),
                        "preview": self._cached(class_number, sp.sprite_id, "preview", True),
                    }
                    for n, sp in enumerate(sprites, 1)
                ]
            post(lambda: self._listed(generation, items))
            for item in items:
                if item["thumb"]:
                    continue
                try:
                    url = self._fetch(class_number, item["id"], "thumb", item["thumbUrl"], item["factory"])
                except (StationError, OSError) as exc:
                    log.warning("Thumbnail %s not loaded: %s", item["id"], exc)
                    continue
                self._post_thumb(generation, item["id"], url)

        def done(_: Any) -> None:
            if generation == self._generation:
                self._loading = False
                self.changed.emit()

        def failed(exc: BaseException) -> None:
            if generation == self._generation:
                self._loading, self._error = False, f"Images not loaded: {describe_error(exc)}"
                self.changed.emit()

        run_task(work, done, failed)

    def _post_thumb(self, generation: int, capture_id: str, url: str) -> None:
        post(lambda: self._update(generation, capture_id, thumb=url))

    @Slot()
    def clear(self) -> None:
        self._generation += 1
        self._class, self._items, self._error, self._loading = -1, [], "", False
        self._previews.clear()
        self.changed.emit()

    def _listed(self, generation: int, items: list[dict[str, Any]]) -> None:
        if generation == self._generation:
            # The list is complete; thumbnails keep arriving one by one.
            self._items, self._loading = items, False
            self.changed.emit()

    def _update(self, generation: int, capture_id: str, **values: Any) -> None:
        if generation != self._generation:
            return
        for item in self._items:
            if item["id"] == capture_id:
                item.update(values)
                self.changed.emit()
                return

    @Slot(str)
    def fetchPreview(self, capture_id: str) -> None:
        """The full image with masks, for the large view: next in line, before the ones
        loaded ahead (once per capture)."""
        item = next((i for i in self._items if i["id"] == capture_id), None)
        if item is not None and item["previewFailed"]:  # asked again on screen: try again
            item["previewFailed"] = False
            self.changed.emit()
        if capture_id in self._previews:
            self._previews.remove(capture_id)
        self._previews.appendleft(capture_id)
        self._next_preview()

    @Slot(list)
    def prefetchPreviews(self, capture_ids: list) -> None:
        """Load these full images ahead, in order, behind the ones already asked for."""
        for capture_id in capture_ids:
            if capture_id and capture_id not in self._previews:
                self._previews.append(str(capture_id))
        self._next_preview()

    def _next_preview(self) -> None:
        """One download at a time: the image on screen never waits behind a whole page."""
        while self._previews and not self._preview_busy:
            capture_id = self._previews.popleft()
            item = next((i for i in self._items if i["id"] == capture_id), None)
            if item is not None and not item["preview"] and not item["previewFailed"]:
                self._start_preview(item)

    def _start_preview(self, item: dict[str, Any]) -> None:
        capture_id, url, factory = item["id"], item["previewUrl"], item["factory"]
        generation, class_number = self._generation, self._class
        self._preview_busy = capture_id

        def done(local: str) -> None:
            self._preview_busy = ""
            self._update(generation, capture_id, preview=local)
            self._next_preview()

        def failed(exc: BaseException) -> None:
            log.warning("Mask preview %s not loaded: %s", capture_id, exc)
            self._preview_busy = ""
            self._update(generation, capture_id, previewFailed=True)
            self._next_preview()

        run_task(lambda: self._fetch(class_number, capture_id, "preview", url, factory), done, failed)

    @Slot(str)
    def deleteImage(self, capture_id: str) -> None:
        if self._deleting or not any(i["id"] == capture_id and not i["factory"] for i in self._items):
            return
        self._deleting, self._error = capture_id, ""
        self.changed.emit()
        class_number = self._class

        def done(_: Any) -> None:
            self._deleting = ""
            self._items = [i for i in self._items if i["id"] != capture_id]
            self._forget(class_number, capture_id)
            self._list_thumbs.pop(class_number, None)
            log.info("Image %s of class %d deleted", capture_id, class_number)
            if self._catalog is not None:
                part = self._catalog._repo.get_part(class_number)
                self._catalog.mark_retaught(
                    class_number,
                    images=len(self._items),
                    instances=part.instances if part is not None else 0,
                    base_bundle=self._station.state.active_bundle_id or "",
                )
            monitor = getattr(self._station, "monitor", None)
            if monitor is not None:  # counts and fingerprint changed on the workstation
                monitor.refresh(catalog=False, config=False, captures=True)
            self.changed.emit()
            self.deleted.emit(capture_id)

        def failed(exc: BaseException) -> None:
            self._deleting, self._error = "", f"Image not deleted: {describe_error(exc)}"
            self.changed.emit()

        run_task(lambda: self._station.client.delete_capture(capture_id), done, failed)

    @Slot(int, result=str)
    def listThumb(self, class_number: int) -> str:
        """Local URL of one image of the part for the parts list: from its captures, or a
        factory sprite for a part without any; ``""`` while unknown (fetched in the
        background, then ``thumbsChanged``) and for a part with neither."""
        found = self._station.state.capture_set(class_number)
        if found is None:  # the capture sets are not known yet: ask again shortly
            self._poke_later(2.0)
            return ""
        fingerprint = found.fingerprint or FACTORY_DIR
        cached = self._list_thumbs.get(class_number)
        if cached is not None and cached[0] == fingerprint:
            return cached[1]
        key = (class_number, fingerprint)
        failed_at = self._list_failed.get(key)
        if failed_at is not None and time.monotonic() - failed_at < LIST_RETRY_S:
            return cached[1] if cached is not None else ""
        if key not in self._list_pending:
            self._list_pending.add(key)
            client = self._station.client

            def work() -> str:
                if found.fingerprint:
                    listed = client.list_captures(class_number).captures
                    self._prune(class_number, {c.capture_id for c in listed})
                    if listed:
                        best = next((c for c in listed if c.n_detections > 0), listed[0])
                        return self._fetch(
                            class_number, best.capture_id, "thumb", best.thumb_url or best.preview_url
                        )
                sprites = client.factory_sprites(class_number).sprites
                if not sprites:
                    return ""
                return self._fetch(class_number, sprites[0].sprite_id, "thumb", sprites[0].thumb_url, True)

            def done(url: str) -> None:
                self._list_pending.discard(key)
                self._list_failed.pop(key, None)
                self._list_thumbs[class_number] = (fingerprint, url)
                self._bump_thumbs()

            def failed(exc: BaseException) -> None:
                # The list shows the neutral icon; asked again after LIST_RETRY_S.
                log.warning("List image of class %d not loaded: %s", class_number, exc)
                self._list_pending.discard(key)
                self._list_failed[key] = time.monotonic()
                self._poke_later(LIST_RETRY_S)

            run_task(work, done, failed)
        return cached[1] if cached is not None else ""

    def _poke_later(self, seconds: float) -> None:
        """QML asks ``listThumb`` again when ``thumbsRevision`` changes."""
        if not self._poke.isActive():
            self._poke.start(int(seconds * 1000))

    def _bump_thumbs(self) -> None:
        self._thumbs_revision += 1
        self.thumbsChanged.emit()
