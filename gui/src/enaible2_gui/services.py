"""Composition of the station: client, monitor, hardware and the shared GUI state.

Worker threads never touch `StationState` directly; they post into the GUI thread.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from enaible2_core.station.api import CaptureSetOut
from enaible2_core.station.config import StationConfig
from PySide6.QtCore import QObject, Signal

from .backend.models import Part
from .client.api import StationClient
from .config import AppConfig
from .core.cache import JsonCache
from .core.monitor import Snapshot, StationMonitor
from .core.power import WorkstationWaker
from .core.sequencer import BusFrameSource, CaptureSequencer
from .hardware.camera import CameraParams, DummyCamera, create_camera
from .hardware.camera_worker import CameraWorker
from .hardware.frames import FrameBus
from .hardware.gpio import (
    CHANNELS,
    LIGHT_CHANNELS,
    GpioBase,
    MockGpio,
    Shaker,
    create_gpio,
    install_safety_hooks,
)
from .hardware.shaker_process import ShakerProcess
from .hardware.traffic_light import TrafficLightThread
from .hardware.trigger import Calibration, Reading, Thresholds, TriggerStore, TriggerWorker
from .qt.dispatch import post

log = logging.getLogger(__name__)

EXIT_CAMERA_HANG = 3
"""Exit code when the camera driver hung in this process (systemd restarts the GUI)."""


class StationState(QObject):
    snapshotChanged = Signal()
    hardwareChanged = Signal()
    presenceChanged = Signal(bool)
    triggerEvent = Signal(str)
    """``ready`` (hand gone, bag still: start) or ``hand`` (hand in view during an inspection)."""
    triggerReading = Signal()
    configChanged = Signal()

    def __init__(self, snapshot: Snapshot | None = None) -> None:
        super().__init__()
        self.snapshot = snapshot or Snapshot()
        self.camera_state = "connecting"
        self.camera_detail = ""
        self.camera_kind = ""
        self.gpio_kind = ""
        self.gpio_fault = ""
        self.presence: bool | None = None
        self.trigger_uncalibrated = False
        """The trigger cannot calibrate (no empty plate found): nothing is detected."""
        self.trigger_reading: Reading | None = None
        self.shaker_on = False
        self._config_hash = self.station_config.config_hash()

    @property
    def station_config(self) -> StationConfig:
        cfg = self.snapshot.config
        return cfg.config if cfg is not None else StationConfig()

    @property
    def trained_classes(self) -> set[int] | None:
        """Classes of the active model; ``None`` while no catalog is known."""
        cat = self.snapshot.catalog
        return {c.class_id for c in cat.classes} if cat is not None else None

    @property
    def active_bundle_id(self) -> str | None:
        """The bundle the active catalog belongs to (health as fallback)."""
        return self.snapshot.active_bundle_id

    @property
    def active_new_classes(self) -> frozenset[int] | None:
        return self.snapshot.active_new_classes

    def capture_set(self, class_id: int) -> CaptureSetOut | None:
        """The workstation's captures of a class (empty set: none); ``None`` while unknown."""
        return self.snapshot.capture_set(class_id)

    def retrain_pending(self, part: Part) -> bool:
        """Trained, but the active model was not trained on the captures stored now
        (``serialize.retrain_pending``). A part the model does not know is "new" instead."""
        from .controllers.serialize import retrain_pending, trained_of  # controllers import us

        if trained_of(part, self.trained_classes) is False:
            return False
        found = self.capture_set(part.class_number)
        return retrain_pending(
            part,
            self.active_bundle_id,
            self.active_new_classes,
            fingerprint=found.fingerprint if found is not None else None,
            active_capture_sets=self.snapshot.active_capture_sets,
        )

    def taken_class_numbers(self) -> set[int]:
        """Class numbers the workstation already uses: active catalog and captures."""
        taken = set(self.trained_classes or ())
        if self.snapshot.captures is not None:
            taken |= {s.class_id for s in self.snapshot.captures.sets}
        return taken

    def class_name(self, class_id: int) -> tuple[str, str] | None:
        cat = self.snapshot.catalog
        if cat is None:
            return None
        for entry in cat.classes:
            if entry.class_id == class_id:
                return entry.part_number, entry.description
        return None

    @property
    def training_blocked(self) -> str:
        """Non-empty while a training run holds the workstation GPU: no inspection, no
        teach-in, no model switch. Any unknown reason from the workstation counts as
        ``"training"``."""
        return self.snapshot.inspection_blocked

    @property
    def camera_fault(self) -> str:
        if self.camera_state == "reconnecting":
            return f"Camera fault: {self.camera_detail}"
        return ""

    def set_snapshot(self, snap: Snapshot) -> None:
        self.snapshot = snap
        new_hash = self.station_config.config_hash()
        self.snapshotChanged.emit()
        if new_hash != self._config_hash:
            self._config_hash = new_hash
            self.configChanged.emit()

    def set_camera(self, state: str, detail: str) -> None:
        self.camera_state, self.camera_detail = state, detail
        self.hardwareChanged.emit()

    def set_gpio_fault(self, fault: str) -> None:
        """Runtime faults of the outputs come and go."""
        if fault == self.gpio_fault:
            return
        self.gpio_fault = fault
        self.hardwareChanged.emit()

    def set_presence(self, present: bool) -> None:
        if present == self.presence:
            return
        self.presence = present
        self.presenceChanged.emit(present)

    def trigger_event(self, event: str) -> None:
        """An event of ``hardware.trigger``: presence changes, ``ready``/``hand`` and the
        notices ``uncalibrated``/``calibrated`` (home page "Trigger not ready")."""
        if event in ("present", "gone"):
            self.set_presence(event == "present")
        elif event in ("uncalibrated", "calibrated"):
            uncalibrated = event == "uncalibrated"
            if uncalibrated != self.trigger_uncalibrated:
                self.trigger_uncalibrated = uncalibrated
                self.hardwareChanged.emit()
        else:
            self.triggerEvent.emit(event)

    def set_trigger_reading(self, reading: Reading) -> None:
        self.trigger_reading = reading
        self.triggerReading.emit()


def make_outputs(
    cfg: AppConfig, duration_s: float, gpio: GpioBase | None = None
) -> tuple[GpioBase, Shaker | ShakerProcess]:
    """Lamps and shaker. On the Jetson the shaker runs in its helper process; elsewhere it is
    an in-process `Shaker` on `MockGpio`.
    """
    if gpio is not None:
        return gpio, Shaker(gpio, duration_s, cfg.gpio.shaker_guard_s)
    lights = create_gpio(cfg.gpio, channels=LIGHT_CHANNELS)
    if lights.kind == "jetson":
        shaker = ShakerProcess(
            backend="jetson",
            pin=cfg.gpio.shaker_pin,
            active_low=cfg.gpio.active_low,
            duration_s=duration_s,
            guard_s=cfg.gpio.shaker_guard_s,
        )
        return lights, shaker
    mock = MockGpio(channels=CHANNELS)
    mock.fault = lights.fault
    return mock, Shaker(mock, duration_s, cfg.gpio.shaker_guard_s)


class Hardware:
    """Camera + GPIO + trigger of the Jetson. One capture sequence at a time."""

    def __init__(
        self,
        cfg: AppConfig,
        state: StationState,
        *,
        gpio: GpioBase | None = None,
        on_camera_hang: Callable[[str], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.state = state
        station = state.station_config
        self.bus = FrameBus()
        self.camera = create_camera(
            cfg.camera.backend,
            serial=cfg.camera.serial,
            pixel_format=cfg.camera.pixel_format,
            dummy_image_dir=cfg.camera.dummy_image_dir,
            bridge_python=cfg.camera.bridge_python,
            bridge_site_dir=cfg.camera.bridge_site_dir,
        )
        self.gpio, self.shaker = make_outputs(cfg, station.shaker.duration_s, gpio)
        install_safety_hooks(self.gpio)
        self.gpio.all_off()
        self.shaker.off()
        self.lights = TrafficLightThread(self.gpio)
        self.camera_worker = CameraWorker(
            self.camera,
            self.bus,
            CameraParams.from_station(station.camera),
            max_grab_failures=cfg.camera.max_grab_failures,
            on_state=lambda s, d: post(lambda: state.set_camera(s, d)),
            frame_timeout_s=cfg.camera.frame_timeout_s,
            open_timeout_s=cfg.camera.open_timeout_s,
            on_hang=on_camera_hang or self.exit_for_restart,
        )
        self.trigger_defaults = Thresholds(cfg.trigger.bag_pct, cfg.trigger.hand_pct)
        self.trigger_store = TriggerStore(cfg.state_path / "trigger.json")
        self.trigger: TriggerWorker | None = None
        if not isinstance(self.camera, DummyCamera):
            t = cfg.trigger
            self.trigger = TriggerWorker(
                self.bus,
                default_thresholds=self.trigger_defaults,
                store=self.trigger_store,
                poll_interval_s=t.poll_interval_s,
                stale_frame_s=t.stale_frame_s,
                still_delta_pct=t.still_delta_pct,
                start_count=t.start_count,
                abort_count=t.abort_count,
                empty_count=t.empty_count,
                on_event=lambda e: post(lambda: state.trigger_event(e)),
                on_reading=lambda r: post(lambda: state.set_trigger_reading(r)),
            )
        self.busy = threading.Lock()
        state.camera_kind = self.camera.kind
        state.gpio_kind = self.gpio.kind
        state.gpio_fault = self.output_fault
        self.gpio.add_listener(self._outputs_changed)
        if isinstance(self.shaker, ShakerProcess):
            self.shaker.add_listener(self._outputs_changed)
        state.configChanged.connect(self.apply_station)

    @property
    def output_fault(self) -> str:
        """Fault of shaker and traffic light; empty while they switch."""
        faults = [self.gpio.fault, self.shaker.fault if isinstance(self.shaker, ShakerProcess) else ""]
        return " · ".join(f for f in faults if f)

    def exit_for_restart(self, detail: str) -> None:
        """The camera driver hung: outputs off, flush the log and `os._exit`, so systemd restarts
        the GUI. A normal exit could hang on the stuck thread.
        """
        log.critical("GUI exiting: %s", detail)
        try:
            self.outputs_off()
        finally:
            logging.shutdown()
            os._exit(EXIT_CAMERA_HANG)

    def outputs_off(self) -> None:
        """Shaker and lamps off (any thread, any number of times)."""
        try:
            self.shaker.off()
        except Exception:
            log.exception("Shaker could not be switched off")
        self.gpio.all_off()

    def _outputs_changed(self) -> None:
        # Any thread (the writer's): only the GUI thread touches the state.
        post(lambda: self.state.set_gpio_fault(self.output_fault))

    @property
    def is_dummy(self) -> bool:
        return isinstance(self.camera, DummyCamera)

    def start(self) -> None:
        self.lights.start()
        self.camera_worker.start()
        if self.trigger is not None:
            self.trigger.start()
        elif self.is_dummy:
            self.state.set_presence(False)

    def stop(self) -> None:
        if self.trigger is not None:
            self.trigger.stop()
        self.camera_worker.stop()
        self.shaker.off()
        if isinstance(self.shaker, ShakerProcess):
            self.shaker.stop()
        self.lights.stop()
        self.gpio.cleanup()
        if self.camera_worker.ident is not None:  # also stopped before it ever started (startup error)
            self.camera_worker.join(3.0)

    def apply_station(self) -> None:
        station = self.state.station_config
        self.shaker.set_duration(station.shaker.duration_s)
        self.camera_worker.set_params(CameraParams.from_station(station.camera))

    def sequencer(self) -> CaptureSequencer:
        timeout = max(3.0, 3 * self.state.station_config.camera.grab_timeout_ms / 1000)
        return CaptureSequencer(BusFrameSource(self.bus), self.shaker, grab_timeout_s=timeout)

    # -- trigger (live detection requires a real camera; settings are always available) --
    @property
    def trigger_thresholds(self) -> Thresholds:
        if self.trigger is not None:
            return self.trigger.thresholds
        return self.trigger_store.thresholds or self.trigger_defaults

    def set_inspecting(self, active: bool) -> None:
        """An inspection started/ended: the trigger watches for a hand (N) meanwhile."""
        if self.trigger is not None:
            if active:
                self.trigger.start_inspection()
            else:
                self.trigger.end_inspection()

    def set_trigger_live(self, live: bool) -> None:
        if self.trigger is not None:
            self.trigger.set_live(live)

    def set_trigger_thresholds(self, thresholds: Thresholds) -> str:
        if self.trigger is None:
            return thresholds.error() or self.trigger_store.save(thresholds=thresholds)
        return self.trigger.set_thresholds(thresholds)

    def calibrate_trigger(self, done: Callable[[Calibration | None, str], None]) -> None:
        """Calibrate on the next frame; ``done`` runs on the trigger thread."""
        if self.trigger is None:
            done(None, "No trigger (dummy camera).")

            return
        self.trigger.request_calibration(done)

    def test_shaker(self) -> bool:
        """One shake of ``duration_s`` on a worker thread; ``False`` when busy."""
        if not self.busy.acquire(blocking=False):
            return False

        def work() -> None:
            try:
                self.shaker.on()
                time.sleep(self.state.station_config.shaker.duration_s)
            finally:
                self.shaker.off()
                self.busy.release()

        threading.Thread(target=work, name="shaker-test", daemon=True).start()
        return True


class Station:
    """Everything the controllers need, built once in ``app.py``."""

    def __init__(
        self, cfg: AppConfig, *, transport: Any = None, gpio: GpioBase | None = None, fake: Any = None
    ) -> None:
        self.cfg = cfg
        cfg.state_path.mkdir(parents=True, exist_ok=True)
        self.fake = fake
        self.client = StationClient(
            cfg.server.url,
            connect_timeout_s=cfg.server.connect_timeout_s,
            read_timeout_s=cfg.server.read_timeout_s,
            transport=transport,
        )
        self.cache = JsonCache(cfg.cache_dir)
        # Wake-on-LAN only towards a real workstation: not from the fake backend, not when a
        # test hands in a transport.
        self.waker = (
            WorkstationWaker(cfg.power, cfg.server.url, cfg.state_path)
            if cfg.backend == "remote" and transport is None
            else None
        )

        def on_update(snap: Snapshot) -> None:
            if self.waker is not None:
                self.waker.observe(snap)
            post(lambda: self.state.set_snapshot(snap))

        self.monitor = StationMonitor(
            self.client,
            self.cache,
            interval_s=cfg.server.health_interval_s,
            offline_after_failures=cfg.server.offline_after_failures,
            on_update=on_update,
        )
        self.state = StationState(self.monitor.snapshot)
        self.hardware = Hardware(cfg, self.state, gpio=gpio)
        self.started_at = time.monotonic()
        self.preview_dir = Path(cfg.state_path) / "previews"
        self._shutdown_hooks: list[Callable[[], None]] = []

    def start(self) -> None:
        self.hardware.start()
        self.monitor.start()

    def stop(self) -> None:
        self.monitor.stop()
        self.hardware.outputs_off()
        for hook in self._shutdown_hooks:
            try:
                hook()
            except Exception:
                log.exception("Background task could not be stopped")

        try:
            self.hardware.stop()
        finally:
            self.client.close()

    def add_shutdown_hook(self, hook: Callable[[], None]) -> None:
        self._shutdown_hooks.append(hook)
