"""The inference service: wires its parts together, runs the background threads, reports health.

| Part | Module |
|---|---|
| model on the GPU, activation, rollback | `app.model_host` |
| inspections and data log | `app.inspections` |
| teach-in captures and part images | `app.teach_in` |
| model activation and shutdown after training | `app.after_training` |

`app.server` is a thin FastAPI adapter over these.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any

from app import power
from app.after_training import AfterTraining
from app.errors import NO_MODEL_DETAIL, TRAINING_DETAIL, ApiError, short_error
from app.inspections import Inspections
from app.model_host import ADMIN_WAIT_S, DeviceResolver, ModelHost, PipelineFactory, SegmenterFactory
from app.teach_in import TeachIn
from app.training_proxy import TrainingProxy, all_jobs
from enaible2_core.bag.policy import PoolSettings
from enaible2_core.bundle.manifest import ClassEntry
from enaible2_core.station import disk
from enaible2_core.station.api import (
    BLOCKED_BY_TRAINING,
    TRAINING_RUNNING,
    CatalogMirrorOut,
    CatalogOut,
    ConfigOut,
    DiskOut,
    HealthOut,
    ModelsOut,
    PolicyPreviewOut,
    PowerOffOut,
)
from enaible2_core.station.config import StationConfig
from enaible2_core.station.retry import Backoff
from inference.captures import CaptureStore
from inference.catalog_mirror import CatalogMirror, InvalidCatalog, MirrorCopy
from inference.clock import StationClock
from inference.datalog import DataLog, free_gb
from inference.leftovers import attics, remove_old_previews, remove_temp_files
from inference.settings import ServiceSettings
from inference.station_config import ConfigStore
from inference.watchdog import Watchdog

logger = logging.getLogger("enaible.service")

LOADER_TICK_S = 1.0
"""How often the loader checks `training.lock`."""
JETSON_OFF_GRACE_S = 15.0
"""Requests the GUI still had in flight right after its power-off note do not mean it is back."""


class StationService:
    def __init__(
        self,
        settings: ServiceSettings,
        *,
        pipeline_factory: PipelineFactory | None = None,
        segmenter_factory: SegmenterFactory | None = None,
        resolve_device: DeviceResolver | None = None,
        training_transport: Any = None,
    ) -> None:
        self.settings = settings
        # Before this process writes anything: temp files of a dead predecessor
        # (`inference.leftovers`). Later one of our own could be among them.
        self._remove_temp_leftovers()
        self.config = ConfigStore(settings.config_path)
        self.config.load()
        self.env_errors = list(settings.errors)
        self.clock = StationClock(settings.boot_path)
        # Opened and checked in the `startup` thread (`_startup`): quick_check of a large
        # file takes a while, and /health answers meanwhile.
        self.datalog = DataLog(settings.log_dir, self.clock, backup_dir=settings.backup_dir, defer=True)
        self.captures = CaptureStore(settings.captures_dir, settings.cache_dir, self.clock)
        self.catalog_mirror = CatalogMirror(settings.mirror_dir, self.clock)
        self.watchdog = Watchdog(
            settings.watchdog_journal,
            stamp=lambda: self.clock.stamp().as_dict(),
            interval_s=settings.watchdog_interval_s,
        )
        self.training = TrainingProxy(
            settings.training_url,
            timeout_s=settings.training_timeout_s,
            slow_timeout_s=settings.training_slow_timeout_s,
            transport=training_transport,
        )
        self.host = ModelHost(
            settings,
            self.config,
            self.captures,
            self.watchdog,
            pipeline_factory=pipeline_factory,
            segmenter_factory=segmenter_factory,
            resolve_device=resolve_device,
        )
        self.inspections = Inspections(settings, self.config, self.host, self.datalog, self.watchdog)
        self.teach_in = TeachIn(
            settings, self.config, self.host, self.captures, self.training, self.clock, self.watchdog
        )
        self.after_training = AfterTraining(settings, self.host, self.training)

        self.disk_sizes: dict[str, float | None] = {}
        """`db_gb`, `images_gb`, `captures_gb` as of the last janitor pass."""
        self.training_seen = False
        """Whether training held `training.lock` at the loader's last look."""
        self.peers: dict[str, bool] = {"training": False}
        self._jetson_off_at: float | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        settings = self.settings

        def running() -> bool:
            return not self._stop.is_set()

        for name, target, silent_s, required in (
            # Checks the data log and cleans up leftovers, then ends. quick_check of a
            # large database takes minutes without a heartbeat in between.
            (
                "startup",
                self._startup,
                settings.stall_admin_s,
                lambda: running() and not self.datalog.started.is_set(),
            ),
            # Runs for the process lifetime (load, unload for training, `follow_up`); one
            # pass can take as long as a load or an activation with smoke test.
            (
                "loader",
                self._loader,
                max(settings.stall_admin_s, settings.stall_thread_s),
                running,
            ),
            ("janitor", self._janitor, settings.stall_thread_s, running),
            (
                "peers",
                self._peer_poll,
                max(settings.stall_thread_s, 2 * settings.peer_poll_s + 4 * settings.training_timeout_s),
                running,
            ),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            self.watchdog.watch(name, thread, silent_s=silent_s, required=required)
            thread.start()
            self._threads.append(thread)
        self.watchdog.start()
        # Once, unwatched: cut missing sprites of stored captures (CPU).
        threading.Thread(target=self._backfill_sprites, name="sprites", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self.watchdog.stop()
        for thread in self._threads:
            thread.join(timeout=2.0)
        self.inspections.close()
        self.host.close()
        self.training.close()
        self.datalog.close()

    def wait_ready(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.host.loaded is not None and self.datalog.started.is_set():
                return True
            time.sleep(0.02)
        return self.host.loaded is not None and self.datalog.started.is_set()

    def _startup(self) -> None:
        """Open the data log (repairing it if needed) and mark open inspections as interrupted.

        Until `datalog.started` is set, `PUT /inspections` answers 503.
        """
        self.datalog.startup()
        interrupted = self.datalog.interrupted_at_start
        if interrupted:
            logger.warning("%d inspections were open when the service stopped; logged as fault", interrupted)
        for warning in self.datalog.warnings:
            logger.error("%s", warning)
        self._finish_leftovers()

    def _remove_temp_leftovers(self) -> None:
        """Remove temp files from the trees only inference writes to."""
        settings = self.settings
        try:
            remove_temp_files(settings.config_path.parent)
            remove_temp_files(settings.boot_path.parent)
            remove_temp_files(settings.log_dir)
            remove_temp_files(settings.captures_dir, depth=1)
            remove_temp_files(settings.cache_dir, depth=1)
            remove_temp_files(settings.mirror_dir)
        except Exception:
            logger.exception("removing leftover temp files failed")

    def _finish_leftovers(self) -> None:
        """Finish interrupted class deletions and remove leftover installs and preview caches."""
        try:
            for attic in attics(self.settings.captures_dir):
                logger.warning("finishing the interrupted deletion of %s", attic.name)
                self.captures.purge_attic(attic)
            remove_old_previews(self.settings.cache_dir)
            removed = self.host.registry.discard_incoming()
            if removed:
                logger.warning("removed leftovers of interrupted bundle installs: %s", removed)
        except Exception:
            logger.exception("cleaning up leftovers failed")

    def _backfill_sprites(self) -> None:
        try:
            done = self.captures.backfill_sprites()
        except Exception:
            logger.exception("cutting missing sprites failed")
            return
        if done:
            logger.info("cut sprites for %d stored captures", done)

    # ------------------------------------------------------------------ background

    def _loader(self) -> None:
        """Load the active model and hand the GPU to training when it asks.

        A failed load is retried with backoff and never switches to another model: the cause
        (missing CUDA, damaged SAM3 checkpoint) would usually hit the other bundle too.
        """
        backoff = Backoff(initial_s=1.0, factor=2.0, max_s=30.0)
        delays = backoff.delays()
        delay = next(delays)
        retry_at = 0.0
        last_error = ""
        while not self._stop.is_set():
            self.watchdog.beat("loader")
            try:
                training = self.host.gpu_share.training_active()
                self.training_seen = training
                if self.host.loaded is not None:
                    if training:
                        self._unload_for_training()
                    else:
                        self.after_training.follow_up()
                elif training:
                    self.host.unload_segmenter_for_training()
                    self.host.block_for_training()
                    self.host.release_if_idle()
                elif time.monotonic() >= retry_at:
                    outcome = self.host.try_load(delay, before=self.after_training.schedule)
                    if outcome == "loaded":
                        delays = backoff.delays()
                        delay = next(delays)
                        retry_at = 0.0
                        continue  # straight on: `follow_up` without a second's pause
                    if outcome == "failed":
                        self.host.status_detail = f"retrying in {delay:.0f} s"
                        retry_at = time.monotonic() + delay
                        delay = next(delays)
                        if self.host.no_model:
                            self.host.load_segmenter()
                            self.after_training.follow_up()
                last_error = ""
            except Exception as error:  # a dead loader would restart the service in a loop
                text = f"{type(error).__name__}: {error}"
                if text != last_error:
                    last_error = text
                    logger.exception("loader pass failed, trying again (repeats are not logged)")
            if self._stop.wait(LOADER_TICK_S):
                return

    def _unload_for_training(self) -> None:
        bundle_id = self.host.unload_for_training()
        if bundle_id is None:
            return
        aborted = self.inspections.close_all("training")
        logger.warning(
            "model %s unloaded for training, GPU released (%d open inspection(s) aborted)",
            bundle_id,
            aborted,
        )

    def _janitor(self) -> None:
        last_disk: float | None = None
        while True:
            self.watchdog.beat("janitor")
            try:
                self.inspections.expire()
                if not self.datalog.started.is_set():
                    pass  # only after the start-up check
                elif last_disk is None or time.monotonic() - last_disk >= self.settings.janitor_interval_s:
                    last_disk = time.monotonic()
                    self.disk_pass()
            except Exception:
                logger.exception("janitor pass failed")
            if self._stop.wait(min(30.0, self.settings.janitor_interval_s)):
                return

    def disk_pass(self) -> None:
        """Run the disk guard and measure the sizes `/health` reports."""
        self.datalog.maintain(self.config.current.log, beat=functools.partial(self.watchdog.beat, "janitor"))
        sizes: dict[str, float | None] = {}
        for key, measure in (
            ("db_gb", lambda: self.datalog.db_bytes() / 1e9),
            ("images_gb", lambda: self.datalog.images_bytes() / 1e9),
            ("captures_gb", lambda: disk.tree_gb(self.settings.captures_dir)),
        ):
            try:
                sizes[key] = round(measure(), 3)
            except Exception as error:
                logger.warning("cannot measure %s: %s", key, error)
                sizes[key] = None
        self.disk_sizes = sizes

    def _peer_poll(self) -> None:
        """Poll training for `/health`.

        Every exception is caught: an uncaught one (say, a typo in PROD_TRAINING_URL) would end
        the thread and the watchdog would restart the service in a loop.
        """
        last_logged: dict[str, float] = {}
        while True:
            self.watchdog.beat("peers")
            try:
                self.peers = {"training": self.training.reachable()}
            except Exception as error:
                self.peers = {"training": False}
                key = f"{type(error).__name__}: {error}"[:200]
                now = time.monotonic()
                if now - last_logged.get(key, -1e9) >= 3600.0:
                    last_logged[key] = now
                    logger.error(
                        "training probe failed (repeats are not logged for 1 h): %s", key, exc_info=error
                    )
            if self._stop.wait(self.settings.peer_poll_s):
                return

    # ------------------------------------------------------------------ health

    def config_errors(self) -> str | None:
        parts = [*self.env_errors]
        if self.config.error:
            parts.append(self.config.error)
        loaded = self.host.view()
        if loaded is not None and loaded.policy_error:
            parts.append(loaded.policy_error)
        return "; ".join(parts) if parts else None

    def liveness(self) -> str | None:
        """The reason `/health/live` must answer 503, or `None`."""
        reason = self.watchdog.check()
        if reason is None and not self.watchdog.alive() and not self._stop.is_set():
            reason = "watchdog thread is not running"
        return reason

    def disk_out(self) -> DiskOut | None:
        free = free_gb(self.settings.log_dir)
        if free is None:
            return None
        return DiskOut(
            free_gb=round(free, 2),
            level=disk.level(free, self.config.current.log),
            pruned_inspections=self.datalog.pruned_inspections,
            **self.disk_sizes,
        )

    def warnings(self) -> list[str]:
        found = list(self.datalog.warnings)
        problem = self.host.gpu_share.problem
        if problem:
            found.append(problem)
        if self.host.segmenter_error and self.host.loaded is None:
            found.append(self.host.segmenter_error)
        return found

    def health(self) -> HealthOut:
        loaded = self.host.loaded
        space = self.disk_out()
        config_error = self.config_errors()
        version = f"enaible2-inference {self.settings.station_version}"
        busy = self.watchdog.current()
        warnings = self.warnings()
        blocked = self.host.blocked or (BLOCKED_BY_TRAINING if self.training_seen else None)
        common: dict[str, Any] = {
            "service": "inference",
            "config_error": config_error,
            "disk_free_gb": None if space is None else space.free_gb,
            "peers": dict(self.peers),
            "busy": busy[0] if busy else None,
            "busy_s": round(busy[1], 1) if busy else None,
            "restarts": self.watchdog.restarts(),
            "disk": space,
            "warnings": warnings,
            "inspection_blocked": blocked,
            "auto_activation": self.after_training.auto_activation,
        }
        if self.watchdog.tripped:
            return HealthOut(
                status="error", ready=False, detail=f"{version}: watchdog: {self.watchdog.tripped}", **common
            )
        if blocked is not None:
            # Healthy, just without a model: `starting`, not a fault; `/health/live` stays 200.
            view = self.host.view()
            return HealthOut(
                status="starting",
                ready=False,
                detail=f"{version}: {TRAINING_DETAIL}",
                bundle_id=view.bundle.bundle_id if view else None,
                device=loaded.device if loaded else None,
                **common,
            )
        if loaded is None:
            detail = self.host.load_error or self.host.status_detail
            if self.host.no_model:
                detail = NO_MODEL_DETAIL + (
                    "; captures are segmented with SAM3 only"
                    if self.host.segmenter is not None
                    else "; captures need PROD_SAM3_CHECKPOINT"
                )
            return HealthOut(
                status="error" if self.host.load_error else "starting",
                ready=False,
                detail=f"{version}: {detail}",
                **common,
            )
        if not self.datalog.started.is_set():
            return HealthOut(
                status="starting",
                ready=False,
                detail=f"{version}: data log database is being checked",
                bundle_id=loaded.bundle.bundle_id,
                device=loaded.device,
                **common,
            )
        reasons: list[str] = [*warnings]
        if loaded.device_warning:
            reasons.append(loaded.device_warning)
        if config_error:
            reasons.append("configuration error")
        if not self.datalog.healthy:
            reasons.append(f"data log: {self.datalog.last_error}")
        if space is not None and space.level == "critical":
            reasons.append(f"storage critical: only {space.free_gb:.1f} GB free, images are not logged")
        elif space is not None and space.level == "low":
            reasons.append(
                f"only {space.free_gb:.1f} GB free: images are not logged, older log data is deleted"
            )
        return HealthOut(
            status="degraded" if reasons else "ready",
            ready=True,
            detail=f"{version}: " + ("; ".join(reasons) if reasons else "ready"),
            bundle_id=loaded.bundle.bundle_id,
            device=loaded.device,
            **common,
        )

    # ------------------------------------------------------------------ catalog and config

    def catalog(self) -> CatalogOut:
        loaded = self.host.require_view()
        table = loaded.bundle.classes
        by_id = {c.class_id: c for c in table.classes}
        classes = [by_id.get(c, ClassEntry(class_id=c)) for c in table.class_ids]
        return CatalogOut(bundle_id=loaded.bundle.bundle_id, classes=classes)

    def config_out(self) -> ConfigOut:
        loaded = self.host.view()
        policy = loaded.policy if loaded else None
        fit = policy.policy.fit if policy else None
        return ConfigOut(
            config=self.config.current,
            config_hash=self.config.current.config_hash(),
            policy_source=policy.source if policy else "shipped",
            accept_at=policy.policy.accept_at if policy else None,
            final_at=policy.policy.final_at if policy else None,
            synth_frr_final=fit.synth_frr_final if fit else None,
            error=self.config_errors(),
        )

    def put_config(self, new: StationConfig) -> ConfigOut:
        """Runs under `admin_lock`, so the model that serves afterwards is fitted to the new settings."""
        if not self.host.admin_lock.acquire(timeout=ADMIN_WAIT_S):
            raise ApiError(409, "busy", "a model operation is running; repeat the request", retryable=True)
        try:
            return self._put_config(new)
        finally:
            self.host.admin_lock.release()

    def _put_config(self, new: StationConfig) -> ConfigOut:
        loaded = self.host.loaded
        active = loaded.policy if loaded else None
        if loaded is None and self.host.blocked is not None and new.pool != self.config.current.pool:
            raise ApiError(
                409,
                TRAINING_RUNNING,
                "inspection settings can only be changed after training – training is running",
            )
        if loaded is not None and (new.pool != self.config.current.pool or loaded.policy_error):
            try:
                active = self.host.resolver.resolve(loaded.bundle, new.pool)
            except Exception as error:
                raise ApiError(409, "policy_refused", short_error(error).split(": ", 1)[-1]) from error
        elif loaded is None and new.pool != self.config.current.pool:
            raise ApiError(
                503,
                "not_ready",
                "pool settings can only be checked once a model is loaded",
                retryable=True,
            )
        try:
            self.config.save(new)
        except OSError as error:
            raise ApiError(
                503, "config_not_writable", f"cannot write station.toml: {error}", retryable=True
            ) from error
        if loaded is not None and active is not None:
            self.host.swap_policy(loaded, active)
        logger.info("station config applied (%s)", new.config_hash()[:19])
        return self.config_out()

    def preview(self, settings: PoolSettings) -> PolicyPreviewOut:
        loaded = self.host.require_view()
        try:
            fitted = self.host.resolver.preview(loaded.bundle, settings)
        except Exception as error:
            return PolicyPreviewOut(ok=False, error=short_error(error).split(": ", 1)[-1])
        fit = fitted.fit
        return PolicyPreviewOut(
            ok=True,
            accept_at=fitted.accept_at,
            final_at=fitted.final_at,
            synth_frr_accept=fit.synth_frr_accept if fit else None,
            synth_frr_final=fit.synth_frr_final if fit else None,
            synth_far_accept=fit.synth_far_accept if fit else None,
            synth_far_final=fit.synth_far_final if fit else None,
        )

    def store_catalog_mirror(self, data: bytes, client_seq: int | None) -> CatalogMirrorOut:
        try:
            return self.catalog_mirror.store(data, client_seq=client_seq)
        except InvalidCatalog as error:
            raise ApiError(422, "invalid_catalog", str(error)) from error
        except OSError as error:
            raise ApiError(
                503, "storage_error", f"cannot store the catalog mirror: {error}", retryable=True
            ) from error

    def newest_catalog_mirror(self) -> MirrorCopy:
        try:
            copy = self.catalog_mirror.newest()
        except OSError as error:
            raise ApiError(
                503, "storage_error", f"catalog mirror not readable: {error}", retryable=True
            ) from error
        if copy is None:
            raise ApiError(404, "no_mirror", "the workstation holds no copy of the catalog")
        return copy

    # ------------------------------------------------------------------ models

    def models(self) -> ModelsOut:
        try:
            bundles = self.host.registry.list_bundles()
            previous_id = self.host.registry.previous_id()
        except OSError as error:
            raise ApiError(503, "registry_unreadable", str(error), retryable=True) from error
        return ModelsOut(
            active_id=self.host.registry.active_id(),
            factory_id=self.host.registry.factory_id(),
            bundles=bundles,
            auto_activation=self.after_training.auto_activation,
            previous_id=previous_id,
        )

    def activate(self, bundle_id: str, reason: str) -> ModelsOut:
        self.host.activate(bundle_id, reason)
        return self.models()

    def rollback(self, reason: str) -> ModelsOut:
        self.host.rollback(reason)
        return self.models()

    # ------------------------------------------------------------------ power

    def poweroff(self, reason: str) -> PowerOffOut:
        """Power off both hosts, or only the GUI host while a training job is queued or running."""
        training = self.host.gpu_share.training_active()
        if not training:
            jobs = all_jobs(self.training) or []
            training = any(job.status in ("queued", "running") for job in jobs)
        try:
            if training:
                out = power.note_jetson_off(self.settings.power_dir, reason)
                self._jetson_off_at = time.monotonic()
                return out
            return power.request_poweroff(self.settings.power_dir, reason)
        except power.PowerUnavailable as error:
            raise ApiError(503, "poweroff_unavailable", str(error)) from error

    def jetson_seen(self) -> None:
        """A `GET /health` means the GUI host is back, which cancels its power-off note."""
        at = self._jetson_off_at
        if at is not None and time.monotonic() - at < JETSON_OFF_GRACE_S:
            return
        self._jetson_off_at = None
        power.jetson_back(self.settings.power_dir)
