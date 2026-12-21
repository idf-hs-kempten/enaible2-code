"""The model on the GPU and everything that changes it.

The lock order, exclusive training and the start without a model are described in
docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import dataclasses
import gc
import logging
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from app.errors import MODEL_CHANGE_REFUSED, NO_MODEL_DETAIL, TRAINING_DETAIL, ApiError, short_error
from app.gpu_share import GpuShare
from enaible2_core.bundle import Bundle, BundleError, Registry
from enaible2_core.station.api import BLOCKED_BY_TRAINING, TRAINING_RUNNING, BomLine, InspectionCreate
from enaible2_core.station.config import StationConfig
from inference.captures import CaptureStore
from inference.images import ImageDecodeError, decode_upload
from inference.pipeline import PipelineLike, SegmenterLike
from inference.session import InspectionSession, Snapshot
from inference.settings import ServiceSettings
from inference.station_config import ActivePolicy, ConfigStore, PolicyResolver
from inference.watchdog import Watchdog

logger = logging.getLogger("enaible.model_host")

ADMIN_WAIT_S = 120.0
"""Longest wait for `admin_lock` (an activation with smoke test, a load attempt)."""
LOCK_WAIT_S = 1.0
"""Longest wait of the loader for `admin_lock`; its next pass tries again."""
SMOKE_IMAGE_SIZE = (1024, 768)
"""Size of the synthetic blank image of the smoke test."""

PipelineFactory = Callable[[Bundle, ServiceSettings, str], PipelineLike]
SegmenterFactory = Callable[[Path, ServiceSettings, str], SegmenterLike]
DeviceResolver = Callable[[ServiceSettings], tuple[str, str | None]]


class DeviceUnavailable(RuntimeError):
    pass


def default_factory(bundle: Bundle, settings: ServiceSettings, device: str) -> PipelineLike:
    from inference.pipeline import Pipeline

    return Pipeline(bundle, settings, device=device)


def default_segmenter(checkpoint: Path, settings: ServiceSettings, device: str) -> SegmenterLike:
    from inference.pipeline import Segmenter

    return Segmenter(checkpoint, settings, device=device)


def default_device(settings: ServiceSettings) -> tuple[str, str | None]:
    """Return `(device, warning)`. Missing CUDA is an error unless `PROD_ALLOW_CPU=1`."""
    requested = settings.device
    if not requested.startswith("cuda"):
        return requested, None
    import torch

    if torch.cuda.is_available():
        if ":" in requested:
            index = int(requested.split(":", 1)[1])
            if index >= torch.cuda.device_count():
                raise DeviceUnavailable(
                    f"{requested} requested but only {torch.cuda.device_count()} GPU(s) visible"
                )
        return requested, None
    if settings.allow_cpu:
        return "cpu", "CUDA requested but not available, running on the CPU (PROD_ALLOW_CPU=1), slow"
    raise DeviceUnavailable(
        "CUDA requested but not available (driver, NVIDIA_VISIBLE_DEVICES?); "
        "set PROD_ALLOW_CPU=1 to serve from the CPU"
    )


class _Unloaded:
    """Stand-in for a pipeline unloaded for training; any use raises."""

    def __init__(self, bundle_id: str, device: str, class_ids: tuple[int, ...]) -> None:
        self.bundle_id = bundle_id
        self.device = device
        self.class_ids = class_ids

    def detect(self, image: Image.Image) -> tuple[list[Any], dict[str, float]]:
        raise RuntimeError("the model is unloaded for training")

    def analyse(self, image: Image.Image, *, temperature: float) -> Any:
        raise RuntimeError("the model is unloaded for training")

    def probe(self, image: Image.Image) -> None:
        raise RuntimeError("the model is unloaded for training")

    def close(self) -> None:
        pass


@dataclass
class LoadedModel:
    bundle: Bundle
    pipeline: PipelineLike
    policy: ActivePolicy
    policy_error: str | None
    device: str
    device_warning: str | None


def take_snapshot(bundle: Bundle, policy: ActivePolicy, config: StationConfig) -> Snapshot:
    """Model, thresholds and settings an inspection keeps until its end."""
    return Snapshot(
        bundle_id=bundle.bundle_id,
        state_dict_sha256=bundle.manifest.state_dict_sha256,
        class_table=bundle.classes,
        model_class_ids=tuple(int(c) for c in bundle.classes.class_ids),
        policy=policy.policy,
        policy_source=policy.source,
        settings=config.pool,
        config_hash=config.config_hash(),
    )


class ModelHost:
    """The model on the GPU: loading, unloading for training, activation and rollback.

    `admin_lock` serialises everything that changes the model, `gpu_lock` all GPU work.
    """

    def __init__(
        self,
        settings: ServiceSettings,
        config: ConfigStore,
        captures: CaptureStore,
        watchdog: Watchdog,
        *,
        pipeline_factory: PipelineFactory | None = None,
        segmenter_factory: SegmenterFactory | None = None,
        resolve_device: DeviceResolver | None = None,
    ) -> None:
        self.settings = settings
        self.config = config
        self.captures = captures
        self.watchdog = watchdog
        self.factory = pipeline_factory or default_factory
        self.segmenter_factory = segmenter_factory or default_segmenter
        self.resolve_device = resolve_device or default_device
        self.registry = Registry(settings.models_dir)
        self.resolver = PolicyResolver()
        self.gpu_share = GpuShare(settings.gpu_dir)
        self.gpu_lock = threading.Lock()
        self.admin_lock = threading.Lock()

        self.loaded: LoadedModel | None = None
        self.parked: LoadedModel | None = None
        """The model unloaded for training, without pipeline: catalog, settings and
        `/health` keep showing it."""
        self.segmenter: SegmenterLike | None = None
        """SAM3 alone for captures while no bundle is active (`PROD_SAM3_CHECKPOINT`)."""
        self.segmenter_error: str | None = None
        self.no_model = False
        """True while the registry has no active bundle (fresh station)."""
        self.blocked: str | None = None
        """`training` while the model is unloaded for training."""
        self.status_detail = "starting"
        self.load_error: str | None = None
        self.load_attempts = 0

    # ------------------------------------------------------------------ reading the model

    def require(self) -> LoadedModel:
        loaded = self.loaded
        if loaded is None:
            raise ApiError(503, "not_ready", self.load_error or self.status_detail, retryable=True)
        return loaded

    def view(self) -> LoadedModel | None:
        """The loaded model, or the one parked for training, for GPU-free reads."""
        return self.loaded or self.parked

    def require_view(self) -> LoadedModel:
        view = self.view()
        if view is None:
            raise ApiError(503, "not_ready", self.load_error or self.status_detail, retryable=True)
        return view

    def refuse_while_training(self, detail: str) -> None:
        """Raise `409 training_running` while training has the GPU or is about to get it."""
        if self.blocked is not None or self.gpu_share.training_active():
            raise ApiError(409, TRAINING_RUNNING, detail)

    def require_detector(self) -> None:
        if self.loaded is not None or self.segmenter is not None:
            return
        if self.no_model:
            detail = (
                f"{NO_MODEL_DETAIL}; set PROD_SAM3_CHECKPOINT to store captures before the first model"
                if self.settings.sam3_checkpoint is None
                else self.segmenter_error or "SAM3 for captures is loading"
            )
            raise ApiError(503, "not_ready", detail, retryable=True)
        raise ApiError(503, "not_ready", self.load_error or self.status_detail, retryable=True)

    # ------------------------------------------------------------------ loading

    def try_load(self, delay: float, *, before: Callable[[], None]) -> str:
        """One load attempt under `admin_lock`: `loaded`, `blocked` (training) or `failed`.

        `before` runs once the GPU is free for loading: whoever sees `loaded` set also sees
        what it did. `delay` is the time to the next attempt, for the error text.
        """
        with self.admin_lock:
            if self.loaded is not None:
                return "loaded"
            claim = self.gpu_share.claim()
            if claim == "training":
                self.block_for_training()
                return "blocked"
            self.blocked = None
            before()
            try:
                if claim == "held":
                    raise RuntimeError(
                        "inference.lock is held by another process (a second inference service?)"
                    )
                self._load_active()
            except Exception as error:
                if self.segmenter is None:
                    self.gpu_share.release()
                self.load_attempts += 1
                if self.registry.active_id() is None:
                    if not self.no_model:
                        logger.warning("%s (%s)", NO_MODEL_DETAIL, short_error(error))
                    self.no_model = True
                    self.load_error = NO_MODEL_DETAIL
                    return "failed"
                self.no_model = False
                bundle_id = self.registry.active_id() or "?"
                self.load_error = (
                    f"model {bundle_id} cannot be loaded (attempt {self.load_attempts}, "
                    f"next in {delay:.0f} s): {short_error(error)}; no automatic switch, "
                    "another model can be activated under Models"
                )
                logger.error("%s", self.load_error, exc_info=error)
                return "failed"
        return "loaded"

    def _load_active(self) -> None:
        self.status_detail = "checking the model registry"
        bundle = self.registry.ensure_active()
        device, warning = self.resolve_device(self.settings)
        self.status_detail = f"loading {bundle.bundle_id} on {device}"
        logger.info("%s", self.status_detail)
        pipeline = self.factory(bundle, self.settings, device)
        policy, policy_error = self.resolver.resolve_or_shipped(bundle, self.config.current.pool)
        self._install(LoadedModel(bundle, pipeline, policy, policy_error, device, warning))

    def _install(self, new: LoadedModel) -> None:
        with self.gpu_lock, self.watchdog.busy("model swap", self.settings.stall_admin_s):
            old = self.loaded
            self.loaded = new
            self.parked = None
            self.blocked = None
        self.no_model = False
        self.load_error = None
        self.status_detail = "ready"
        if old is not None and old.pipeline is not new.pipeline:
            try:
                old.pipeline.close()
            except Exception:
                logger.exception("closing the previous pipeline failed")
        if self.segmenter is not None:
            self._close_segmenter()  # the bundle's pipeline detects from now on
        logger.info(
            "serving %s on %s (policy %s, accept_at=%.6f, final_at=%.6f)",
            new.bundle.bundle_id,
            new.device,
            new.policy.source,
            new.policy.policy.accept_at,
            new.policy.policy.final_at,
        )

    def swap_policy(self, loaded: LoadedModel, policy: ActivePolicy) -> None:
        """Serve `loaded` with another policy, unless the model changed meanwhile."""
        with self.gpu_lock, self.watchdog.busy("policy swap", self.settings.stall_admin_s):
            if self.loaded is loaded:
                self.loaded = dataclasses.replace(loaded, policy=policy, policy_error=None)

    def close(self) -> None:
        loaded, self.loaded = self.loaded, None
        if loaded is not None:
            try:
                loaded.pipeline.close()
            except Exception:
                logger.exception("closing the pipeline failed")
        self._close_segmenter()
        self.gpu_share.release()

    # ------------------------------------------------------------------ SAM3 alone, while no bundle is active

    def load_segmenter(self) -> None:
        """Without an active bundle, load SAM3 alone so captures can be segmented."""
        checkpoint = self.settings.sam3_checkpoint
        if checkpoint is None or self.segmenter is not None:
            return
        if not self.admin_lock.acquire(timeout=LOCK_WAIT_S):
            return
        try:
            if self.loaded is not None or self.segmenter is not None:
                return
            if self.gpu_share.claim() != "ok":
                return
            try:
                device, _warning = self.resolve_device(self.settings)
                segmenter = self.segmenter_factory(checkpoint, self.settings, device)
            except Exception as error:
                self.gpu_share.release()
                self.segmenter_error = f"SAM3 {checkpoint} cannot be loaded: {short_error(error)}"
                logger.error("%s", self.segmenter_error, exc_info=error)
                return
            with self.gpu_lock:
                self.segmenter = segmenter
            self.segmenter_error = None
        finally:
            self.admin_lock.release()

    def _close_segmenter(self) -> None:
        with self.gpu_lock:
            segmenter, self.segmenter = self.segmenter, None
        if segmenter is not None:
            try:
                segmenter.close()
            except Exception:
                logger.exception("closing the SAM3 segmenter failed")
            del segmenter
            _free_cuda()

    def unload_segmenter_for_training(self) -> None:
        if self.segmenter is None or not self.admin_lock.acquire(timeout=LOCK_WAIT_S):
            return
        try:
            if self.loaded is None and self.segmenter is not None:
                self._close_segmenter()
                self.gpu_share.release()
                logger.warning("SAM3 segmenter unloaded for training, GPU released")
        finally:
            self.admin_lock.release()

    # ------------------------------------------------------------------ training takes the GPU

    def block_for_training(self) -> None:
        if self.blocked != BLOCKED_BY_TRAINING:
            logger.warning("training has the GPU: %s", TRAINING_DETAIL)
        self.blocked = BLOCKED_BY_TRAINING
        self.status_detail = TRAINING_DETAIL

    def release_if_idle(self) -> None:
        """Release `inference.lock` when nothing is loaded and training wants the GPU."""
        if not self.gpu_share.held or not self.admin_lock.acquire(blocking=False):
            return
        try:
            if self.loaded is None and self.segmenter is None:
                self.gpu_share.release()
        finally:
            self.admin_lock.release()

    def unload_for_training(self) -> str | None:
        """Unload the pipeline and release `inference.lock`; returns the unloaded bundle.

        `admin_lock` is only tried briefly; during an activation the next loader pass retries.
        """
        if not self.admin_lock.acquire(timeout=LOCK_WAIT_S):
            return None
        try:
            loaded = self.loaded
            if loaded is None or not self.gpu_share.training_active():
                return None
            self.block_for_training()
            with self.gpu_lock, self.watchdog.busy("unload", self.settings.stall_admin_s):
                self.loaded = None
                self.parked = dataclasses.replace(
                    loaded,
                    pipeline=_Unloaded(
                        loaded.bundle.bundle_id,
                        loaded.device,
                        tuple(int(c) for c in loaded.bundle.classes.class_ids),
                    ),
                )
                try:
                    loaded.pipeline.close()
                except Exception:
                    logger.exception("closing the pipeline for training failed")
            bundle_id = loaded.bundle.bundle_id
            del loaded
            _free_cuda()
            self.gpu_share.release()
        finally:
            self.admin_lock.release()
        return bundle_id

    # ------------------------------------------------------------------ activation and rollback

    def activate(self, bundle_id: str, reason: str) -> None:
        if bundle_id not in self.registry.ids():
            raise ApiError(404, "unknown_bundle", f"bundle {bundle_id} does not exist")
        self.refuse_while_training(MODEL_CHANGE_REFUSED)
        if not self.admin_lock.acquire(timeout=ADMIN_WAIT_S):
            raise ApiError(409, "busy", "another model operation is running", retryable=True)
        try:
            with self._gpu_for_model_change():
                self._activate(bundle_id, reason)
        finally:
            self.admin_lock.release()

    def _activate(self, bundle_id: str, reason: str) -> None:
        loaded = self.loaded
        if (
            loaded is not None
            and loaded.bundle.bundle_id == bundle_id
            and self.registry.active_id() == bundle_id
        ):
            return
        holder: dict[str, Any] = {}
        try:
            self.registry.activate(bundle_id, reason=reason, smoke_test=self._smoke_test(holder), deep=True)
        except BundleError as error:
            if holder.get("reached"):
                raise ApiError(409, "smoke_test_failed", str(error)) from error
            raise ApiError(409, "bundle_invalid", str(error)) from error
        self._install(holder["loaded"])

    def rollback(self, reason: str) -> None:
        self.refuse_while_training(MODEL_CHANGE_REFUSED)
        if not self.admin_lock.acquire(timeout=ADMIN_WAIT_S):
            raise ApiError(409, "busy", "another model operation is running", retryable=True)
        try:
            with self._gpu_for_model_change():
                self._rollback(reason)
        finally:
            self.admin_lock.release()

    def _rollback(self, reason: str) -> None:
        holder: dict[str, Any] = {}
        try:
            self.registry.rollback(smoke_test=self._smoke_test(holder), deep=True)
        except BundleError as error:
            if holder.get("reached"):
                raise ApiError(409, "smoke_test_failed", str(error)) from error
            raise ApiError(409, "no_rollback_target", str(error)) from error
        self._install(holder["loaded"])
        logger.info("rolled back (%s)", reason)

    @contextmanager
    def _gpu_for_model_change(self) -> Iterator[None]:
        """Take the GPU for an activation or rollback; refused during training."""
        self.refuse_while_training(MODEL_CHANGE_REFUSED)
        claim = self.gpu_share.claim() if self.loaded is None else "ok"
        if claim == "training":
            raise ApiError(409, TRAINING_RUNNING, MODEL_CHANGE_REFUSED)
        if claim == "held":
            raise ApiError(409, "busy", "inference.lock is held by another process", retryable=True)
        if self.loaded is None and self.segmenter is not None:
            self._close_segmenter()  # room for the smoke test; the loader reloads it if needed
        try:
            yield
        finally:
            if self.loaded is None and self.segmenter is None:
                self.gpu_share.release()

    def _smoke_test(self, holder: dict[str, Any]) -> Callable[[Bundle], None]:
        def smoke(bundle: Bundle) -> None:
            holder["reached"] = True
            device, warning = self.resolve_device(self.settings)
            with self.watchdog.busy("model load", self.settings.stall_admin_s):
                pipeline = self.factory(bundle, self.settings, device)
            try:
                policy, policy_error = self.resolver.resolve_or_shipped(bundle, self.config.current.pool)
                self._smoke_run(bundle, pipeline, policy)
            except Exception:
                pipeline.close()
                raise
            holder["loaded"] = LoadedModel(bundle, pipeline, policy, policy_error, device, warning)

        return smoke

    def _smoke_image(self) -> tuple[Image.Image, str | None]:
        """The smoke-test image: `PROD_SMOKE_IMAGE`, else the newest capture with a detection, else `None`."""
        configured = self.settings.smoke_image
        if configured is not None:
            return decode_upload(configured.read_bytes()), str(configured)
        meta = self.captures.newest_with_detections()
        if meta is not None:
            try:
                path = self.captures.image_path(meta)
                return decode_upload(path.read_bytes()), f"capture {meta['capture_id']}"
            except (OSError, ImageDecodeError) as error:
                logger.warning("smoke test: capture %s unreadable: %s", meta.get("capture_id"), error)
        return Image.new("RGB", SMOKE_IMAGE_SIZE, (128, 128, 128)), None

    def _smoke_run(self, bundle: Bundle, pipeline: PipelineLike, policy: ActivePolicy) -> None:
        """Run a new pipeline once before it serves.

        On a real image SAM3 must find a part and the shot must pass through the evidence pool; on
        the blank image only detector and classifier have to run.
        """
        image, source = self._smoke_image()
        with self.gpu_lock, self.watchdog.busy("smoke test", self.settings.stall_admin_s):
            analysis = pipeline.analyse(image, temperature=policy.policy.temperature)
            if source is None:
                pipeline.probe(image)
        if source is not None and not analysis.detections:
            raise RuntimeError(f"smoke test: SAM3 found no instance on {source}")
        first = int(bundle.classes.class_ids[0])
        request = InspectionCreate(
            inspection_id="smoke-test",
            bag_id="smoke",
            bom=[BomLine(class_id=first, qty=max(1, len(analysis.detections)))],
        )
        snapshot = take_snapshot(bundle, policy, self.config.current)
        session = InspectionSession(request, snapshot, max_shots=1)
        result, _record = session.add_shot(0, "still", analysis)
        logger.info(
            "smoke test %s on %s: %d detections, Q=%s, decision %s",
            bundle.bundle_id,
            source or "a blank image",
            result.n_detections,
            result.confidence,
            result.decision,
        )


def _free_cuda() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info(
                "CUDA after unloading: %.2f GB allocated, %.2f GB reserved",
                torch.cuda.memory_allocated() / 1e9,
                torch.cuda.memory_reserved() / 1e9,
            )
    except Exception:  # pragma: no cover - best effort
        logger.warning("empty_cache after unloading failed", exc_info=True)
