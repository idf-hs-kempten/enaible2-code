"""Teach-in wizard: new parts and additional images for existing parts.

The flow is described in docs/ARCHITECTURE.md (Teach-in).
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from enaible2_core.station.api import TEACH_MAX_EXTENT_PX
from enaible2_core.station.retry import Backoff, retry
from PySide6.QtCore import QObject, QUrl, Signal

from ..backend.text import PART_NUMBER_MAX_LENGTH, clean_text, part_number_key, valid_part_number
from ..client.api import RETRYABLE, StationError, describe_error
from ..core.cache import TEMP_SUFFIX, atomic_write_bytes, is_jpeg
from ..core.capture_cleanup import CaptureCleanup
from ..core.sequencer import SequencePlan
from ..core.training_lock import TEACH_INTERRUPTED, TEACH_LOCKED, TEACH_SIMULATED, is_training_running
from ..core.worker import SerialWorker
from ..hardware.jpeg import encode_jpeg
from ..qt.dispatch import post, run_task
from ..qt.meta import Property, Slot

log = logging.getLogger(__name__)

UPLOAD_BACKOFF = Backoff(initial_s=0.5, factor=2.0, max_s=5.0)


class _CaptureCancelled(StationError):
    pass


class CaptureController(QObject):
    changed = Signal()
    finished = Signal(int)

    def __init__(self, station: Any, catalog: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._station = station
        self._catalog = catalog
        self._session = 0
        self._shutdown = False
        self._reset_state()
        self._cleanup = CaptureCleanup(
            catalog._repo._path,
            station.client,
            station.preview_dir,
            lambda capture_id: post(lambda: self._deleted(capture_id)),
        )
        station.add_shutdown_hook(self.shutdown)
        self._training_blocked = bool(station.state.training_blocked)
        self._simulated = station.cfg.backend != "fake" and station.state.camera_kind == "dummy"
        """Pictures of the dummy camera must not reach a real workstation."""
        station.state.snapshotChanged.connect(self._on_snapshot)
        station.state.hardwareChanged.connect(self.changed)

    def _on_snapshot(self) -> None:
        blocked = bool(self._station.state.training_blocked)
        if blocked != self._training_blocked:
            self._training_blocked = blocked
            self.changed.emit()

    def _reset_state(self) -> None:
        # A new session: uploads still in flight belong to the old one and are dropped
        # (``_uploaded``), so the counter of this session starts at zero.
        self._session += 1
        self._journal_session = uuid.uuid4().hex
        self._cancelled = threading.Event()
        self._discarding: set[str] = set()
        self._active = False
        self._class_number = -1
        self._part_number = ""
        self._description = ""
        self._exemplar = 1
        self._placement = 1
        self._captures: list[dict[str, Any]] = []
        self._running = False
        self._uploading = 0
        self._phase = ""
        self._error = ""
        self._last: dict[str, Any] = {}
        self._sequencer: Any = None
        self._teach = None
        self._add_part = -1
        self._existing = 0
        self._counting_existing = False

    @property
    def teach(self):  # type: ignore[no-untyped-def]
        return self._teach or self._station.state.station_config.teach

    @Property(bool, notify=changed)
    def active(self) -> bool:
        return self._active

    @Property(int, notify=changed)
    def classNumber(self) -> int:
        return self._class_number

    @Property(str, notify=changed)
    def part_number(self) -> str:
        return self._part_number

    @Property(str, notify=changed)
    def description(self) -> str:
        return self._description

    @Property(bool, notify=changed)
    def adding(self) -> bool:
        """More images for an existing part (``beginAdd``); ``False`` for a new part."""
        return self._add_part >= 0

    @Property(int, notify=changed)
    def existingImages(self) -> int:
        """Images the part had on the workstation when adding started."""
        return self._existing

    @Property(int, notify=changed)
    def partImagesTotal(self) -> int:
        """Stored plus confirmed new images: what the part has after ``finish()``."""
        return self._existing + sum(1 for c in self._captures if c["confirmed"])

    @Property(bool, notify=changed)
    def readyToCapture(self) -> bool:
        return self._active and not self._counting_existing and not self.lockText and self._hardware_ready()

    @Property(bool, notify=changed)  # type: ignore[arg-type]
    def hardwareReady(self) -> bool:
        return self._hardware_ready()

    def _hardware_ready(self) -> bool:
        return self._station.state.camera_state == "connected" and not self._station.state.gpio_fault

    @Property(str, notify=changed)  # type: ignore[arg-type]
    def hardwareError(self) -> str:
        state = self._station.state
        if state.gpio_fault:
            return f"Shaker or traffic light fault: {state.gpio_fault}"
        if state.camera_state != "connected":
            return "Camera not ready – " + (state.camera_detail or "connecting.")
        return ""

    @Property(bool, notify=changed)  # type: ignore[arg-type]
    def trainingBlocked(self) -> bool:
        """Training holds the GPU: no teach-in, no capture."""
        return self._training_blocked

    @Property(str, notify=changed)  # type: ignore[arg-type]
    def lockText(self) -> str:
        """Why nothing can be taught now; empty when it can."""
        if self._simulated:
            return TEACH_SIMULATED
        return TEACH_LOCKED if self._training_blocked else ""

    @Property(bool, notify=changed)  # type: ignore[arg-type]
    def teachLocked(self) -> bool:
        return bool(self.lockText)

    @Property(int, notify=changed)
    def exemplar(self) -> int:
        return self._exemplar

    @Property(int, notify=changed)
    def placement(self) -> int:
        return self._placement

    @Property(int, notify=changed)
    def exemplars(self) -> int:
        return self.teach.exemplars

    @Property(int, notify=changed)
    def placements(self) -> int:
        return self.teach.placements

    @Property(int, notify=changed)
    def imagesPerPlacement(self) -> int:
        return self.teach.images_per_placement

    @Property(int, notify=changed)
    def imagesTotal(self) -> int:
        return self.teach.images_total

    @Property(int, notify=changed)
    def taken(self) -> int:
        return len(self._captures)

    @Property(int, notify=changed)
    def confirmedTotal(self) -> int:
        return sum(1 for c in self._captures if c["confirmed"])

    def _here(self) -> list[dict[str, Any]]:
        return [
            c for c in self._captures if c["exemplar"] == self._exemplar and c["placement"] == self._placement
        ]

    def _unconfirmed(self) -> list[dict[str, Any]]:
        return sorted((c for c in self._here() if not c["confirmed"]), key=lambda c: c["index"])

    @Property(int, notify=changed)
    def placementCount(self) -> int:
        return len(self._here())

    @Property(int, notify=changed)
    def placementConfirmed(self) -> int:
        return sum(1 for c in self._here() if c["confirmed"])

    @Property(bool, notify=changed)
    def placementDone(self) -> bool:
        return (
            self.placementConfirmed >= self.teach.images_per_placement
            and not self._discarding
            and not self._busy()
        )

    @Property(bool, notify=changed)
    def reviewing(self) -> bool:
        """The series is over and images of this placement still wait for confirm/discard."""
        return not self._busy() and bool(self._unconfirmed())

    @Property(dict, notify=changed)
    def reviewItem(self) -> dict:
        """The next image to review, with its position in the placement (``position``)."""
        pending = self._unconfirmed()
        if not pending or self._busy():
            return {}
        here = sorted(self._here(), key=lambda c: c["index"])
        item = pending[0]
        return dict(item, position=here.index(item) + 1, of=len(here), open=len(pending))

    @Property(bool, notify=changed)
    def isLastPlacement(self) -> bool:
        if self._add_part >= 0:
            return False  # adding: as many rounds as the caretaker wants
        return self._exemplar >= self.teach.exemplars and self._placement >= self.teach.placements

    @Property(bool, notify=changed)
    def allDone(self) -> bool:
        """``finish()`` is possible: every image confirmed; a new part also needs
        ``teach.images_total`` of them, adding stops whenever the caretaker wants."""
        confirmed = self.confirmedTotal
        if self._busy() or self._discarding or confirmed != len(self._captures):
            return False
        return self._add_part >= 0 or confirmed >= self.teach.images_total

    @Property(bool, notify=changed)
    def running(self) -> bool:
        return self._busy()

    def _busy(self) -> bool:
        return self._running or self._uploading > 0

    @Property(str, notify=changed)
    def phase(self) -> str:
        return self._phase

    @Property(str, notify=changed)
    def error(self) -> str:
        return self._error

    @Property(bool, notify=changed)
    def discarding(self) -> bool:
        pending = self._unconfirmed()
        return not self._busy() and bool(pending) and pending[0]["id"] in self._discarding

    @Property(str, notify=changed)
    def instruction(self) -> str:
        """What to do now: changes with the state, not only with exemplar and placement."""
        if self._busy():
            return "Capturing images. Please wait."
        if self._unconfirmed():
            return "Review the images: is the part fully marked? Confirm or discard."
        if self.placementDone:
            if self._add_part >= 0:
                return 'Round done. Capture more images or finish with "Next".'
            if self.isLastPlacement:
                return 'All images confirmed. Tap "Next" to save.'
            return "Placement done, all images confirmed."
        missing = self.teach.images_per_placement - len(self._here())
        if self._here() and missing > 0:
            return (
                f"Capture {missing} more {'image' if missing == 1 else 'images'}. "
                "Reposition the bag if needed."
            )
        if self._add_part >= 0:
            return "One part per bag. Lay the bag flat" + (
                " and orient it differently than before." if self._here() or self._placement > 1 else "."
            )
        e, p = self._exemplar, self._placement
        if p == 1:
            return f"Sample {e} of {self.teach.exemplars}: put one part in its own bag and lay it flat."
        return f"Turn over / reposition the bag (placement {p} of {self.teach.placements})."

    @Property(dict, notify=changed)
    def last(self) -> dict:
        return self._last

    @Property(list, notify=changed)
    def placementCaptures(self) -> list:
        return [dict(c, discarding=c["id"] in self._discarding) for c in self._here()]

    @Slot(str, str, result=str)
    def begin(self, part_number: str, description: str) -> str:
        if self._shutdown:
            return "The application is shutting down."
        if self.lockText:
            return self.lockText
        part_number, description = clean_text(part_number), clean_text(description)
        if not part_number:
            return "Please enter a part number."
        if not valid_part_number(part_number):
            return f"The part number may have at most {PART_NUMBER_MAX_LENGTH} characters."
        if not self._catalog.isPartNumberAvailable(part_number):
            return f"{part_number} is already in the catalog."
        if self._active and part_number_key(self._part_number) == part_number_key(part_number):
            self._part_number, self._description = part_number, description
            self.changed.emit()
            return ""
        if self._active:
            self.abort()
        self._reset_state()
        self._clear_previews()
        self._teach = self._station.state.station_config.teach
        # Above every class the workstation already uses (catalog, captures): a fresh GUI
        # database must not hand out a number whose old captures are still stored.
        self._class_number = self._catalog._repo.reserve_class_number(
            taken=self._station.state.taken_class_numbers()
        )
        self._part_number, self._description = part_number, description
        self._active = True
        log.info("Teach-in started: %s, class %d", part_number, self._class_number)
        self.changed.emit()
        return ""

    @Slot(int, result=str)
    def beginAdd(self, class_number: int) -> str:
        """Take more images of an existing part; its stored images stay."""
        if self._shutdown:
            return "The application is shutting down."
        if self._busy():
            return "A capture is running."
        if self.lockText:
            return self.lockText
        part = self._catalog._repo.get_part(class_number)
        if part is None:
            return "Part not found."
        if self._active:
            self.abort()
        self._reset_state()
        self._clear_previews()
        self._teach = self._station.state.station_config.teach
        self._class_number = part.class_number
        self._part_number, self._description = part.part_number, part.description
        self._add_part = class_number
        found = self._station.state.capture_set(class_number)
        self._existing = found.n_images if found is not None else part.images
        # New exemplar numbers: the images of this session stay apart from the stored ones.
        known = list(found.exemplars) if found is not None else []
        self._exemplar = max([part.instances, *known, 0]) + 1
        self._active = True
        log.info("Adding images: %s (class %d), %d stored", part.part_number, class_number, self._existing)
        # The overview may not be in yet (just started) or be a second old: ask directly.
        session = self._session
        self._counting_existing = True

        def counted(found: Any) -> None:
            if session != self._session:
                return
            self._existing = found.n_images
            self._counting_existing = False
            if not self._captures:
                self._exemplar = max([part.instances, *found.exemplars, 0]) + 1
            self.changed.emit()

        def failed(exc: BaseException) -> None:
            if session != self._session:
                return
            log.warning("Could not count images of class %d: %s", class_number, exc)
            self._active = False
            self._counting_existing = False
            self._error = "Could not count the stored images. Please open the dialog again."
            self.changed.emit()

        run_task(lambda: self._station.client.list_captures(class_number), counted, failed)
        self.changed.emit()
        return ""

    @Slot()
    def capturePlacement(self) -> None:
        if self.lockText and self._active:
            self._error = self.lockText
            self.changed.emit()
            return
        if self._shutdown or not self.readyToCapture or self._busy() or self._discarding:
            return
        if self._unconfirmed():
            return  # review first
        missing = self.teach.images_per_placement - len(self._here())
        if missing <= 0:
            return
        hw = self._station.hardware
        if not hw.busy.acquire(blocking=False):
            self._error = "Camera/shaker are busy."
            self.changed.emit()
            return
        cfg = self._station.state.station_config
        plan = SequencePlan.from_settings(
            cfg.shaker, self.teach.shake_cycles, self.teach.images_during_shake, max_shots=missing
        )
        exemplar, placement, session = self._exemplar, self._placement, self._session
        class_id, journal_session, cancelled = self._class_number, self._journal_session, self._cancelled
        start_index = max((c["index"] for c in self._here()), default=-1) + 1
        quality = cfg.camera.jpg_quality
        self._running = True
        self._error = ""
        self._phase = "still"
        self.changed.emit()
        sender = SerialWorker(name="capture-sender")
        sender.start()
        sequencer = hw.sequencer()
        self._sequencer = sequencer
        # This series only: the workstation stopped answering, the remaining images are dropped.
        link_lost = threading.Event()

        def stop_series() -> None:
            link_lost.set()
            sequencer.cancel()

        def on_frame(i: int, kind: str, rgb: Any) -> None:
            if cancelled.is_set() or link_lost.is_set():
                return
            post(lambda: self._uploading_delta(+1, session))
            sender.submit(
                lambda: self._upload(
                    rgb,
                    quality,
                    exemplar,
                    placement,
                    start_index + i,
                    kind,
                    session,
                    class_id,
                    journal_session,
                    cancelled,
                    link_lost,
                    stop_series,
                )
            )

        def work() -> None:
            error = ""
            try:
                sequencer.run(plan, on_frame, on_phase=lambda ph: post(lambda: self._set_phase(ph, session)))
            except Exception as exc:
                log.exception("Teach-in capture failed")
                error = f"Capture failed: {exc}"
            finally:
                hw.busy.release()
            sender.drain(300)
            sender.stop()
            post(lambda: self._sequence_done(error, session))

        threading.Thread(target=work, name="teach", daemon=True).start()

    def _set_phase(self, phase: str, session: int) -> None:
        if session != self._session:
            return
        self._phase = phase
        self.changed.emit()

    def _uploading_delta(self, delta: int, session: int) -> None:
        if session == self._session:
            self._uploading += delta
            self.changed.emit()

    def _sequence_done(self, error: str, session: int) -> None:
        if session != self._session:
            return  # aborted meanwhile; a new session may already be running
        self._running = False
        self._sequencer = None
        self._phase = ""
        if error:
            self._error = error
        self.changed.emit()

    def _upload(
        self,
        rgb: Any,
        quality: int,
        exemplar: int,
        placement: int,
        index: int,
        kind: str,
        session: int,
        class_id: int,
        journal_session: str,
        cancelled: threading.Event,
        link_lost: threading.Event,
        stop_series: Callable[[], None],
    ) -> None:
        if cancelled.is_set():
            return  # aborted: the session changed, nothing to count down
        if link_lost.is_set():
            # An earlier image of this series found no workstation: drop this one instead
            # of waiting out its own retry deadline.
            post(lambda: self._upload_skipped(session))
            return
        client = self._station.client
        capture_id = uuid.uuid4().hex
        timeout = self._station.cfg.server.capture_timeout_s
        registered = False
        try:
            jpeg = encode_jpeg(rgb, quality)
            # A crash after PUT but before its response must still leave a deletion ID.
            self._cleanup.register(capture_id, journal_session, timeout)
            registered = True

            def put() -> Any:
                if cancelled.is_set():
                    raise _CaptureCancelled()
                return client.put_capture(
                    capture_id,
                    jpeg,
                    class_id=class_id,
                    exemplar=exemplar,
                    placement=placement,
                    index=index,
                    kind=kind,
                    read_timeout_s=timeout,
                )

            out = retry(
                put,
                retry_on=RETRYABLE,
                deadline_s=timeout * 2,
                backoff=UPLOAD_BACKOFF,
                should_stop=cancelled.is_set,
            )
            self._cleanup.acknowledged(capture_id)
            if cancelled.is_set():
                self._cleanup.queue([capture_id])
                return
            if out.max_extent_px > TEACH_MAX_EXTENT_PX:
                self._cleanup.queue([capture_id])
                extent = out.max_extent_px
                post(lambda: self._upload_too_large(extent, session))
                return
            preview = ""
            try:
                preview = self._fetch_preview(capture_id, out.preview_url)
            except Exception as exc:
                log.warning("Mask preview not available: %s", exc)
            item = {
                "id": out.capture_id,
                "exemplar": exemplar,
                "placement": placement,
                "index": index,
                "kind": kind,
                "detections": out.n_detections,
                "preview": preview,
                "previewUrl": out.preview_url,
                "previewLoading": False,
                "confirmed": False,
            }
            if cancelled.is_set():
                self._cleanup.queue([capture_id])
            else:
                post(lambda: self._uploaded(item, session))
        except Exception as exc:
            if registered:
                self._cleanup.queue([capture_id])
            if is_training_running(exc):
                msg = TEACH_INTERRUPTED
            else:
                msg = f"Image not uploaded: {describe_error(exc)}"
                if isinstance(exc, RETRYABLE) and not cancelled.is_set():
                    stop_series()
                    msg += " Capture stopped. Please capture the missing images again."
            post(lambda: self._upload_failed(msg, session))
        finally:
            if registered:
                self._cleanup.upload_finished(capture_id)

    def _upload_failed(self, msg: str, session: int) -> None:
        if session != self._session:
            return
        self._uploading -= 1
        self._error = msg
        self.changed.emit()

    def _upload_skipped(self, session: int) -> None:
        if session != self._session:
            return
        self._uploading -= 1
        self.changed.emit()

    def _upload_too_large(self, extent: int, session: int) -> None:
        if session != self._session:
            return
        self._uploading -= 1
        self._error = (
            f"Image discarded: part too large ({extent} px, max. {TEACH_MAX_EXTENT_PX} px). "
            "If two parts touch, separate them; otherwise the part is too long for the "
            "system and cannot be taught."
        )
        self.changed.emit()

    def _uploaded(self, item: dict[str, Any], session: int) -> None:
        if session != self._session or not self._active:
            self._cleanup.queue([item["id"]])
            return
        self._uploading -= 1
        self._captures.append(item)
        self._last = dict(
            item,
            warning="No part detected. Reposition the bag and discard this image."
            if item["detections"] == 0
            else "",
        )
        self.changed.emit()

    @Slot(str)
    def confirm(self, capture_id: str) -> None:
        item = next((c for c in self._captures if c["id"] == capture_id), None)
        if (
            item is None
            or self._busy()
            or capture_id in self._discarding
            or not item.get("preview")
            or item.get("previewLoading")
            or not Path(QUrl(item["preview"]).toLocalFile()).is_file()
        ):
            return
        item["confirmed"] = True
        self.changed.emit()

    def _fetch_preview(self, capture_id: str, url: str) -> str:
        data = self._station.client.get_bytes(url)
        if not is_jpeg(data):
            raise OSError(f"incomplete image ({len(data)} bytes)")
        path = Path(self._station.preview_dir) / f"{capture_id}.jpg"
        atomic_write_bytes(path, data)
        return QUrl.fromLocalFile(str(path)).toString()

    @Slot(str)
    def retryPreview(self, capture_id: str) -> None:
        item = next((c for c in self._captures if c["id"] == capture_id), None)
        if (
            not self._active
            or item is None
            or not item.get("previewUrl")
            or item.get("previewLoading")
            or item.get("confirmed")
            or capture_id in self._discarding
        ):
            return
        session, url = self._session, item["previewUrl"]
        item.update(preview="", previewLoading=True)
        self.changed.emit()

        def done(preview: str) -> None:
            current = next((c for c in self._captures if c["id"] == capture_id), None)
            if session != self._session or current is None or capture_id in self._discarding:
                if preview:
                    try:
                        Path(QUrl(preview).toLocalFile()).unlink(missing_ok=True)
                    except OSError as exc:
                        log.warning("Stale mask preview not deleted: %s", exc)
                return
            current.update(preview=preview, previewLoading=False)
            if self._last.get("id") == capture_id:
                self._last.update(preview=preview, previewLoading=False)
            self.changed.emit()

        def failed(exc: BaseException) -> None:
            log.warning("Mask preview still not available: %s", exc)

            done("")

        run_task(lambda: self._fetch_preview(capture_id, url), done, failed)

    @Slot(str)
    def discard(self, capture_id: str) -> None:
        item = next((c for c in self._captures if c["id"] == capture_id), None)
        if item is None or capture_id in self._discarding:
            return
        self._cleanup.queue([capture_id], wake=False)
        self._discarding.add(capture_id)
        self.changed.emit()  # the UI lets go of the preview file before it is deleted
        self._cleanup.wake()

    def _deleted(self, capture_id: str) -> None:
        if not any(c["id"] == capture_id for c in self._captures):
            return
        self._captures = [c for c in self._captures if c["id"] != capture_id]
        self._discarding.discard(capture_id)
        if self._last.get("id") == capture_id:
            self._last = {}
        self.changed.emit()

    @Slot()
    def nextPlacement(self) -> None:
        if not self.placementDone:
            return
        if self._add_part >= 0:
            self._placement += 1  # one more round
        elif self._placement < self.teach.placements:
            self._placement += 1
        elif self._exemplar < self.teach.exemplars:
            self._exemplar += 1
            self._placement = 1
        self._last = {}
        self._error = ""
        self.changed.emit()

    @Slot(result=int)
    def finish(self) -> int:
        """Class number of the stored part; ``-1`` when nothing was stored (also while
        images are missing or not confirmed)."""
        if not self._active or not self.allDone:
            return -1
        try:
            if self._add_part >= 0:
                class_number = self._add_part
                if self._captures and not self._catalog.mark_retaught(
                    class_number,
                    images=self._existing + len(self._captures),
                    instances=self._exemplar,
                    base_bundle=self._station.state.active_bundle_id or "",
                    capture_session=self._journal_session,
                ):
                    raise ValueError("Part is no longer in the catalog.")
            else:
                class_number = self._catalog.create_taught_part(
                    self._part_number,
                    self._description,
                    self._class_number,
                    images=len(self._captures),
                    instances=self.teach.exemplars,
                    capture_session=self._journal_session,
                )
        except Exception as exc:
            log.exception("Could not save the teach-in")
            self._error = f"Saving failed: {exc}"
            self.changed.emit()
            return -1
        log.info("%s (class %d): %d images saved", self._part_number, class_number, len(self._captures))
        self._reset_state()
        self._refresh_captures()
        self.changed.emit()
        self.finished.emit(class_number)
        return class_number

    def _refresh_captures(self) -> None:
        """Counts and fingerprints changed on the workstation: fetch them again."""
        monitor = getattr(self._station, "monitor", None)
        if monitor is not None:
            monitor.refresh(catalog=False, config=False, captures=True)

    def _clear_previews(self) -> None:
        """Mask previews of earlier sessions are not shown again: remove them."""
        directory = Path(self._station.preview_dir)
        if not directory.is_dir():
            return
        for path in [*directory.glob("*.jpg"), *directory.glob(f"*{TEMP_SUFFIX}")]:
            try:
                path.unlink()
            except OSError as exc:
                log.warning("Preview %s not deleted: %s", path, exc)

    @Slot()
    def abort(self) -> None:
        """Leave the wizard: stop the sequence, delete uploaded images (best effort)."""
        if self._sequencer is not None:
            self._sequencer.cancel()
        self._cancelled.set()
        self._cleanup.abandon(self._journal_session, wake=False)
        self._reset_state()  # the UI lets go of the preview files before they are deleted
        self._cleanup.wake()
        self._refresh_captures()
        self.changed.emit()

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        try:
            if self._active:
                self.abort()
        finally:
            self._cleanup.stop()
