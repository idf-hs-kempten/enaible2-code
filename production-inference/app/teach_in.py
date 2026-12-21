"""Teach-in captures and the part images the GUI shows."""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from PIL import Image

from app.errors import CAPTURE_REFUSED, ApiError, short_error
from app.model_host import ModelHost
from app.training_proxy import TrainingProxy, active_job_classes
from enaible2_core.bundle import Bundle
from enaible2_core.bundle.io import atomic_write_bytes
from enaible2_core.geometry import rle
from enaible2_core.station.api import (
    TEACH_THUMB_PX,
    CaptureOut,
    CaptureSetOut,
    CaptureSetsOut,
    CapturesExportInfo,
    FactorySpriteOut,
    FactorySpritesOut,
    JobCreate,
    ShotKind,
)
from inference import captures_export
from inference.captures import CaptureConflict, CaptureStore, valid_id
from inference.clock import StationClock
from inference.factory_sprites import KINDS as SPRITE_KINDS
from inference.factory_sprites import FactorySprites
from inference.images import (
    ImageDecodeError,
    crop_thumb,
    decode_upload,
    draw_preview,
    encode_jpeg,
    jpeg_for_storage,
)
from inference.pipeline import DetectedInstance, PipelineLike, SegmenterLike
from inference.settings import ServiceSettings
from inference.sprites import CUTOUT_FAILED, CaptureSprite, cut_capture, thumbnail
from inference.station_config import ConfigStore
from inference.watchdog import Watchdog

logger = logging.getLogger("enaible.teach_in")

RENDER_SLOTS = 2
"""Concurrent preview renderings; each needs hundreds of MB."""
RENDER_WAIT_S = 30.0


class TeachIn:
    def __init__(
        self,
        settings: ServiceSettings,
        config: ConfigStore,
        host: ModelHost,
        captures: CaptureStore,
        training: TrainingProxy,
        clock: StationClock,
        watchdog: Watchdog,
    ) -> None:
        self.settings = settings
        self.config = config
        self.host = host
        self.captures = captures
        self.training = training
        self.clock = clock
        self.watchdog = watchdog
        self.factory_sprites = FactorySprites(settings.sprites_dir, settings.cache_dir)
        self.render_slots = threading.BoundedSemaphore(RENDER_SLOTS)
        """Rendering capture previews: at most `RENDER_SLOTS` at a time."""

    def put(
        self,
        capture_id: str,
        data: bytes,
        *,
        class_id: int,
        exemplar: int,
        placement: int,
        index: int,
        kind: ShotKind,
    ) -> CaptureOut:
        if not valid_id(capture_id):
            raise ApiError(400, "invalid_id", "capture_id may contain letters, digits, '.', '_' and '-'")
        metadata = {
            "class_id": class_id,
            "exemplar": exemplar,
            "placement": placement,
            "index": index,
            "kind": kind,
        }
        try:
            with self.captures.lock:
                existing = self.captures.check_existing(capture_id, metadata)
        except CaptureConflict as error:
            raise ApiError(409, "capture_conflict", str(error)) from error
        if existing is not None:
            return existing
        self.host.refuse_while_training(CAPTURE_REFUSED)
        self.host.require_detector()
        try:
            image = decode_upload(data)
        except ImageDecodeError as error:
            raise ApiError(400, "invalid_image", str(error)) from error
        detections, bundle = self._detect(capture_id, image)
        bundle_id = bundle.bundle_id if bundle is not None else None
        if bundle is not None and class_id in set(bundle.classes.class_ids):
            logger.warning(
                "capture %s for class %d, which the active model %s already knows (re-teach)",
                capture_id,
                class_id,
                bundle_id,
            )
        jpeg = jpeg_for_storage(data, image, self.config.current.camera.jpg_quality)
        # The training sprite, from the bytes that are stored (CPU, no lock).
        try:
            sprite = cut_capture(jpeg, detections)
        except Exception:
            logger.exception("capture %s: cutting the sprite failed", capture_id)
            sprite = CaptureSprite(None, CUTOUT_FAILED)
        try:
            with self.captures.lock:
                again = self.captures.check_existing(capture_id, metadata)
                if again is not None:
                    return again
                return self.captures.store(
                    capture_id,
                    metadata,
                    jpeg,
                    image_size=image.size,
                    detections=detections,
                    bundle_id=bundle_id,
                    sprite=sprite,
                )
        except CaptureConflict as error:
            raise ApiError(409, "capture_conflict", str(error)) from error
        except OSError as error:
            raise ApiError(503, "storage_error", f"cannot store capture: {error}", retryable=True) from error

    def _detect(self, capture_id: str, image: Image.Image) -> tuple[list[dict[str, Any]], Bundle | None]:
        """The parts SAM3 finds on a capture, and the bundle whose pipeline looked for them."""
        if not self.host.gpu_lock.acquire(timeout=self.settings.capture_deadline_s):
            raise ApiError(503, "timeout", "the GPU is busy; repeat the request", retryable=True)
        try:
            current = self.host.loaded
            detector: PipelineLike | SegmenterLike | None = (
                current.pipeline if current is not None else self.host.segmenter
            )
            if detector is None:  # unloaded for training meanwhile
                self.host.refuse_while_training(CAPTURE_REFUSED)
                raise ApiError(503, "not_ready", "no detector loaded", retryable=True)
            with self.watchdog.busy("capture", self.settings.stall_capture_s):
                found, _timings = detector.detect(image)
        except ApiError:
            raise
        except Exception as error:
            logger.exception("capture %s: detection failed", capture_id)
            raise ApiError(
                503, "pipeline_error", f"detection failed: {short_error(error)}", retryable=True
            ) from error
        finally:
            self.host.gpu_lock.release()
        return [_detection_entry(det) for det in found], current.bundle if current is not None else None

    def delete(self, capture_id: str) -> None:
        if not valid_id(capture_id):
            raise ApiError(400, "invalid_id", "invalid capture_id")
        with self.captures.lock:
            self.captures.delete(capture_id)

    def delete_class(self, class_id: int) -> CaptureSetOut:
        """Delete all captures of a class, refused while a training job uses the class.

        Jobs work on a frozen copy, so this is for clarity rather than safety. With training
        unreachable it refuses and the GUI retries.
        """
        current = active_job_classes(self.training)
        if current is None:
            raise ApiError(
                503,
                "training_unreachable",
                "cannot tell whether a training job uses these captures, try again",
                retryable=True,
            )
        if class_id in current:
            raise ApiError(
                409, "training_running", f"a training job currently uses the captures of class {class_id}"
            )
        with self.captures.lock:
            removed, attic = self.captures.retire_class(class_id)
        if attic is not None:
            self.captures.purge_attic(attic)  # file I/O without a lock
        logger.info("captures of class %d deleted (%d images) for re-teaching", class_id, removed)
        return self.captures.summary(class_id)

    def check_job(self, job: JobCreate) -> None:
        """Refuse a job whose new classes lack enough captures (same rule as production-training)."""
        needed = self.config.current.teach.images_total
        short: list[str] = []
        for entry in job.new_classes:
            found = self.captures.summary(entry.class_id)
            if found.n_images < needed:
                short.append(f"class {entry.class_id}: {found.n_images}/{needed} images")
            elif found.n_with_detections == 0:
                short.append(f"class {entry.class_id}: no image with a SAM3 detection")
        if short:
            raise ApiError(409, "captures_incomplete", "not enough teaching captures: " + "; ".join(short))

    def capture_set(self, class_id: int) -> CaptureSetOut:
        return self.captures.summary(class_id, with_captures=True)

    def capture_sets(self) -> CaptureSetsOut:
        return self.captures.summaries()

    def export_info(self) -> CapturesExportInfo:
        try:
            return captures_export.info(self.settings.captures_dir)
        except OSError as error:
            raise ApiError(503, "storage_error", f"captures not readable: {error}", retryable=True) from error

    def export(self) -> Iterator[bytes]:
        try:
            return captures_export.stream(self.settings.captures_dir, self.clock)
        except OSError as error:
            raise ApiError(503, "storage_error", f"captures not readable: {error}", retryable=True) from error

    # ------------------------------------------------------------------ images

    def preview(self, capture_id: str) -> Path:
        return self._capture_image(
            capture_id, 0, lambda image, meta: draw_preview(image, meta.get("detections", []))
        )

    def thumb(self, capture_id: str) -> Path:
        """Fixed-scale view for the part list: the sprite, or the photo around the part if there is none."""
        if valid_id(capture_id):
            try:
                self.captures.ensure_sprite(capture_id)  # captures stored without a sprite
            except Exception:
                logger.exception("sprite for capture %s", capture_id)
        meta = self.captures.find(capture_id) if valid_id(capture_id) else None
        png = self.captures.sprite_png(meta) if meta is not None else None
        if png is not None and meta is not None:
            target = self.captures.preview_files(capture_id)[1]
            source = self.captures.sprite_path(meta)
            if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
                return target
            rendered = thumbnail(png, side_px=TEACH_THUMB_PX)
            if rendered is not None:
                atomic_write_bytes(target, rendered)
                return target
        return self._capture_image(
            capture_id,
            1,
            lambda image, meta: crop_thumb(image, meta.get("detections", []), side=TEACH_THUMB_PX),
        )

    def _capture_image(self, capture_id: str, which: int, render: Any) -> Path:
        """Render a derived JPEG of a capture, cached until the capture changes."""
        if not valid_id(capture_id):
            raise ApiError(400, "invalid_id", "invalid capture_id")
        meta = self.captures.find(capture_id)
        if meta is None:
            raise ApiError(404, "unknown_capture", f"capture {capture_id} does not exist")
        source = self.captures.image_path(meta)
        target = self.captures.preview_files(capture_id)[which]

        def fresh() -> bool:
            return target.is_file() and target.stat().st_mtime >= source.stat().st_mtime

        try:
            if fresh():
                return target
            if not self.render_slots.acquire(timeout=RENDER_WAIT_S):
                raise ApiError(503, "busy", "previews are being rendered; repeat the request", retryable=True)
            try:
                if fresh():  # rendered by an identical request meanwhile
                    return target
                image = decode_upload(source.read_bytes())
                # Atomic (temp file, fsync, rename): a power cut never leaves a truncated
                # file that would then be served as fresh forever.
                atomic_write_bytes(target, encode_jpeg(render(image, meta), 85))
            finally:
                self.render_slots.release()
        except (OSError, ImageDecodeError) as error:
            raise ApiError(
                404, "unknown_capture", f"capture {capture_id} image unreadable: {error}"
            ) from error
        return target

    def factory_list(self, class_id: int) -> FactorySpritesOut:
        return FactorySpritesOut(
            class_id=class_id,
            sprites=[
                FactorySpriteOut(
                    sprite_id=sprite_id,
                    class_id=class_id,
                    thumb_url=f"/sprites/{class_id}/{sprite_id}/thumb.jpg",
                    image_url=f"/sprites/{class_id}/{sprite_id}/image.jpg",
                )
                for sprite_id in self.factory_sprites.ids(class_id)
            ],
        )

    def factory_image(self, class_id: int, sprite_id: str, kind: str) -> Path:
        """`thumb` at the fixed thumbnail scale, `image` for the full view."""
        source = self.factory_sprites.source(class_id, sprite_id)
        if source is None or kind not in SPRITE_KINDS:
            raise ApiError(404, "unknown_sprite", f"factory sprite {class_id}/{sprite_id} does not exist")
        target = self.factory_sprites.rendered(class_id, sprite_id, kind)
        if target.is_file():
            return target
        if not self.render_slots.acquire(timeout=RENDER_WAIT_S):
            raise ApiError(503, "busy", "previews are being rendered; repeat the request", retryable=True)
        try:
            if target.is_file():
                return target
            if kind == "thumb":
                rendered = thumbnail(source.read_bytes(), side_px=TEACH_THUMB_PX)
            else:
                rendered = thumbnail(
                    source.read_bytes(),
                    side_px=TEACH_THUMB_PX,
                    width=TEACH_THUMB_PX,
                    height=TEACH_THUMB_PX * 9 // 16,
                )
            if rendered is None:
                raise ApiError(404, "unknown_sprite", f"factory sprite {class_id}/{sprite_id} unreadable")
            target.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(target, rendered)
        except OSError as error:
            raise ApiError(
                404, "unknown_sprite", f"factory sprite {class_id}/{sprite_id}: {error}"
            ) from error
        finally:
            self.render_slots.release()
        return target


def _detection_entry(det: DetectedInstance) -> dict[str, Any]:
    """A detection as the sidecar of the capture stores it."""
    entry: dict[str, Any] = {
        "superclass": det.superclass,
        "box_xywh": [float(v) for v in det.box_xywh],
        "score": float(det.score),
        "mask_coverage": det.mask_coverage,
    }
    if det.mask is not None:
        entry["mask"] = {
            "size": [int(det.mask.shape[0]), int(det.mask.shape[1])],
            "counts": rle.encode(det.mask),
        }
    return entry
