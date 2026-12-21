"""Background link to the workstation: health, catalog and config.

Polls `/health` every `interval_s`, also while it fails. Catalog and config are cached
on disk and used at boot, so the GUI keeps its last settings while the workstation is down.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from enaible2_core.bundle.manifest import BundleInfo
from enaible2_core.station.api import (
    CaptureSetOut,
    CaptureSetsOut,
    CatalogOut,
    ConfigOut,
    HealthOut,
    JobsOut,
    JobState,
    ModelsOut,
)

from ..client.api import IncompatibleError, StationClient, StationError, describe_error
from .cache import JsonCache

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Snapshot:
    connection: str = "unknown"
    """unknown (never reached yet) | online | offline"""
    health: HealthOut | None = None
    training: HealthOut | None = None
    training_error: str = ""
    catalog: CatalogOut | None = None
    config: ConfigOut | None = None
    models: ModelsOut | None = None
    """``GET /models``, fetched with the catalog (for the active manifest's new_classes)."""
    captures: CaptureSetsOut | None = None
    """``GET /captures/sets``: teaching captures on the workstation, per class with fingerprint."""
    jobs: JobsOut | None = None
    """``GET /training/jobs``, kept current only while training blocks inspection (otherwise
    the last fetched list): stage and remaining time for the home page, job warnings."""
    catalog_from_cache: bool = False
    config_from_cache: bool = False
    error: str = ""
    failures: int = 0
    ever_online: bool = False
    since_start_s: float = 0.0
    incompatible: str = ""
    """A workstation answer did not fit this GUI's contracts (fields, technical): the two
    devices run different releases. Stays set until the GUI restarts; an update of the Jetson
    restarts it anyway."""

    @property
    def active_bundle_id(self) -> str | None:
        if self.catalog is not None and self.catalog.bundle_id:
            return self.catalog.bundle_id
        if self.health is not None:
            return self.health.bundle_id
        return None

    @property
    def active_new_classes(self) -> frozenset[int] | None:
        """``manifest.new_classes`` of the active bundle (new *and* re-taught classes);
        ``None`` while unknown."""
        active = self.active_bundle_id
        if self.models is None or not active:
            return None
        for bundle in self.models.bundles:
            if bundle.bundle_id == active:
                return frozenset(bundle.manifest.new_classes) if bundle.manifest else frozenset()
        return None

    def _active_bundle(self) -> BundleInfo | None:
        active = self.active_bundle_id
        if self.models is None or not active:
            return None
        return next((b for b in self.models.bundles if b.bundle_id == active), None)

    @property
    def active_capture_sets(self) -> dict[int, str] | None:
        """``manifest.capture_sets`` of the active bundle; ``None`` while unknown or for a
        bundle trained before the field existed (it lists ``new_classes`` but no prints)."""
        bundle = self._active_bundle()
        if bundle is None or bundle.manifest is None:
            return None
        manifest = bundle.manifest
        if manifest.job_id and manifest.new_classes and not manifest.capture_sets:
            return None
        return dict(manifest.capture_sets)

    def capture_set(self, class_id: int) -> CaptureSetOut | None:
        """The workstation's captures of a class; an empty set when it has none, ``None``
        while the list was never fetched."""
        if self.captures is None:
            return None
        found = next((s for s in self.captures.sets if s.class_id == class_id), None)
        return found or CaptureSetOut(class_id=class_id, n_images=0)

    @property
    def inspection_blocked(self) -> str:
        """Why inspection is not possible although the service answers
        (``HealthOut.inspection_blocked``); ``""`` otherwise and while it is unreachable.
        Any unknown value is treated like ``"training"`` (contract in enaible2-core)."""
        if self.connection != "online" or self.health is None:
            return ""
        return (self.health.inspection_blocked or "").strip()

    @property
    def training_job(self) -> JobState | None:
        """The queued or running job from the last job list."""
        return self.jobs.current if self.jobs is not None else None

    def job(self, job_id: str) -> JobState | None:
        """A job from the last job list (running or recently finished)."""
        if self.jobs is None:
            return None
        found = [j for j in (self.jobs.current, *self.jobs.recent) if j is not None and j.job_id == job_id]
        return found[0] if found else None

    @property
    def ready(self) -> bool:
        return self.connection == "online" and self.health is not None and self.health.ready

    @property
    def starting(self) -> bool:
        return self.connection == "online" and self.health is not None and self.health.status == "starting"


class StationMonitor(threading.Thread):
    def __init__(
        self,
        client: StationClient,
        cache: JsonCache,
        *,
        interval_s: float = 1.0,
        offline_after_failures: int = 3,
        config_every_s: float = 30.0,
        training_every_s: float = 15.0,
        jobs_every_s: float = 10.0,
        on_update: Callable[[Snapshot], None] | None = None,
    ) -> None:
        super().__init__(name="monitor", daemon=True)
        self._client = client
        self._cache = cache
        self._interval = interval_s
        self._offline_after = offline_after_failures
        self._config_every = config_every_s
        self._training_every = training_every_s
        self._jobs_every = jobs_every_s
        self._on_update = on_update
        self._stop_event = threading.Event()
        self._wake = threading.Event()
        # Pause on shutdown: ``_paused`` and ``_polling`` are guarded by ``_cond``. The lock is
        # held only while setting the flags, never across a request.
        self._cond = threading.Condition()
        self._paused = False
        self._polling = False
        self._last_jobs = -1e9
        self._jobs_retry_at = -1e9
        self._jobs_blocked: bool | None = None
        """Lock state at the last successfully fetched job list."""
        self._jobs_for_auto = ""
        """``auto_activation.job_id`` for which the job list was already fetched."""
        self._force_catalog = False
        self._force_config = False
        self._force_captures = False
        self._last_captures = -1e9
        self._t0 = time.monotonic()
        catalog = cache.load("catalog", CatalogOut)
        config = cache.load("config", ConfigOut)
        self.snapshot = Snapshot(
            catalog=catalog,
            config=config,
            models=cache.load("models", ModelsOut),
            captures=cache.load("captures", CaptureSetsOut),
            catalog_from_cache=catalog is not None,
            config_from_cache=config is not None,
        )
        self._last_config = 0.0
        self._last_training = -1e9
        self._incompatible = ""

    def stop(self) -> None:
        self._stop_event.set()
        self._wake.set()

    def pause_and_wait(self, timeout_s: float) -> bool:
        """Start no new poll and wait for a running one to finish (at most ``timeout_s``).
        ``True``: none is running any more. Callable from any thread."""
        with self._cond:
            self._paused = True
            return self._cond.wait_for(lambda: not self._polling, timeout_s)

    def resume(self) -> None:
        """After a failed shutdown: poll as usual again."""
        with self._cond:
            self._paused = False
        self._wake.set()

    @property
    def paused(self) -> bool:
        with self._cond:
            return self._paused

    def refresh(self, catalog: bool = True, config: bool = True, captures: bool = True) -> None:
        self._force_catalog |= catalog
        self._force_config |= config
        self._force_captures |= captures
        self._wake.set()

    def _note(self, exc: StationError) -> None:
        if isinstance(exc, IncompatibleError) and not self._incompatible:
            self._incompatible = str(exc)
            log.error("Workstation and Jetson do not match (check the release): %s", exc)

    def _publish(self, snap: Snapshot) -> None:
        if snap.incompatible != self._incompatible:
            snap = replace(snap, incompatible=self._incompatible)
        self.snapshot = snap
        if self._on_update is not None:
            try:
                self._on_update(snap)
            except Exception:
                log.exception("Monitor update failed")

    def poll_once(self) -> float:
        """One round; returns the delay until the next one. Public for tests."""
        snap = replace(self.snapshot, since_start_s=time.monotonic() - self._t0)
        try:
            health = self._client.health()
        except StationError as exc:
            self._note(exc)
            failures = snap.failures + 1
            connection = (
                "offline"
                if failures >= self._offline_after or snap.connection == "offline"
                else snap.connection
            )
            if connection == "offline" and snap.connection != "offline":
                log.warning("Lost connection to the inference service: %s", exc)
            self._publish(replace(snap, failures=failures, connection=connection, error=describe_error(exc)))
            return self._interval
        if snap.connection != "online":
            log.info("Inference service reachable: %s (%s)", health.status, health.detail)
        snap = replace(snap, connection="online", health=health, failures=0, error="", ever_online=True)
        now = time.monotonic()
        if health.ready:
            bundle_changed = snap.catalog is None or snap.catalog.bundle_id != (
                health.bundle_id or snap.catalog.bundle_id
            )
            if bundle_changed or self._force_catalog or snap.catalog_from_cache:
                try:
                    catalog = self._client.catalog()
                    self._cache.save("catalog", catalog)
                    snap = replace(snap, catalog=catalog, catalog_from_cache=False)
                    self._force_catalog = False
                except StationError as exc:
                    self._note(exc)
                    log.warning("Cannot fetch catalog: %s", exc)
                try:
                    models = self._client.models()
                    self._cache.save("models", models)
                    snap = replace(snap, models=models)
                except StationError as exc:
                    self._note(exc)
                    log.warning("Cannot fetch model list: %s", exc)
            if (
                self._force_config
                or snap.config_from_cache
                or snap.config is None
                or now - self._last_config > self._config_every
            ):
                try:
                    config = self._client.get_config()
                    self._cache.save("config", config)
                    snap = replace(snap, config=config, config_from_cache=False)
                    self._last_config = now
                    self._force_config = False
                except StationError as exc:
                    self._note(exc)
                    log.warning("Cannot fetch config: %s", exc)
            if (
                self._force_captures
                or snap.captures is None
                or now - self._last_captures > self._config_every
            ):
                try:
                    captures = self._client.capture_sets()
                    self._cache.save("captures", captures)
                    snap = replace(snap, captures=captures)
                    self._last_captures = now
                    self._force_captures = False
                except StationError as exc:
                    self._note(exc)
                    log.warning("Cannot fetch captures: %s", exc)
        snap = self._poll_jobs(snap, health, now)
        if now - self._last_training > self._training_every:
            self._last_training = now
            try:
                snap = replace(snap, training=self._client.training_health(), training_error="")
            except StationError as exc:
                self._note(exc)
                snap = replace(snap, training=None, training_error=describe_error(exc))
        self._publish(snap)
        return self._interval

    def _poll_jobs(self, snap: Snapshot, health: HealthOut, now: float) -> Snapshot:
        """Job list while training blocks inspection and for a new auto-activation result."""
        blocked = bool((health.inspection_blocked or "").strip())
        auto = health.auto_activation
        new_auto = auto is not None and auto.job_id != self._jobs_for_auto
        due = blocked and (snap.jobs is None or now - self._last_jobs > self._jobs_every)
        if not (due or new_auto or blocked != self._jobs_blocked) or now < self._jobs_retry_at:
            return snap
        try:
            jobs = self._client.training_jobs()
        except StationError as exc:
            self._note(exc)
            log.info("Cannot fetch training jobs: %s", exc)
            self._jobs_retry_at = now + self._jobs_every  # not again every second

            return snap
        self._last_jobs = now
        self._jobs_blocked = blocked
        if auto is not None:
            self._jobs_for_auto = auto.job_id
        return replace(snap, jobs=jobs)

    def run(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                paused = self._paused
                self._polling = not paused
            if paused:
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            try:
                delay = self.poll_once()
            except Exception:
                log.exception("Monitor round failed")
                delay = 5.0
            finally:
                with self._cond:
                    self._polling = False
                    self._cond.notify_all()
            self._wake.wait(delay)
            self._wake.clear()
