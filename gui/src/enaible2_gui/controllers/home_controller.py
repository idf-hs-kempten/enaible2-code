"""Home screen: the inspection flow and its display state.

The states and their precedence are described in docs/ARCHITECTURE.md (Home screen state).
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from ..backend.interfaces import Repository
from ..client.api import INCOMPATIBLE_TEXT
from ..core.inspection import InspectionRunner, Outcome, Progress, bom_for
from ..core.results import count_rows, part_label, result_lines
from ..core.sequencer import SequencePlan
from ..hardware.traffic_light import pattern_for_home_state
from ..qt.dispatch import post
from ..qt.meta import Property, Slot
from ..services import StationState
from . import serialize
from .training_controller import job_to_dict

log = logging.getLogger(__name__)

TITLES = {
    "starting": ("SYSTEM STARTING …", "Wait for the inspection service to start."),
    "idle": ("READY", "Place the bag."),
    "blocked": ("INSPECTION NOT POSSIBLE", "The current model cannot inspect this bag."),
    "nobag": ("PLEASE SELECT A BAG", "Choose the bag type to inspect."),
    "remove": (
        "REMOVE BAG",
        "Remove the bag. If this message stays on screen when the tray is empty, clean the plate.",
    ),
    "noplate": (
        "TRIGGER NOT READY",
        "Empty the bag tray and clean the plate. The trigger calibrates automatically.",
    ),
    "training": ("TRAINING IN PROGRESS", "Inspection is paused during training."),
    "poweroff": ("POWERING OFF …", "Please wait."),
    "checking": ("INSPECTING", "Please wait and leave the bag in place."),
    "ok": ("BAG OK", "The contents match the order."),
    "nok": ("BAG NOT OK", "Please check the contents."),
    "fault": ("FAULT", "Please call the supervisor."),
}

PHASES = {
    "": "Preparing …",
    "still": "Still image",
    "shake": "Shaking",
    "settle": "Settling",
    "answer": "Evaluating",
}

RunnerFactory = Callable[..., Any]


class HomeController(QObject):
    changed = Signal()

    def __init__(
        self,
        repository: Repository,
        state: StationState,
        *,
        runner_factory: RunnerFactory | None = None,
        set_lights: Callable[[str], None] | None = None,
        startup_grace_s: float = 180.0,
        fault_hold_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        on_inspection: Callable[[bool], None] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._repo = repository
        self._state = state
        self._runner_factory = runner_factory
        self._set_lights = set_lights or (lambda p: None)
        self._on_inspection = on_inspection or (lambda active: None)
        self._grace = startup_grace_s
        self._fault_hold = fault_hold_s
        self._clock = clock
        self._t0 = clock()
        # Empty: the operator selects a bag after every start.
        self._selected_id = ""
        self._runner: Any = None
        self._progress = Progress(0, 0, "")
        self._result: Outcome | None = None
        self._result_at = 0.0
        self._fault_detail = ""
        self._fault_until = 0.0
        self._training_until = 0.0
        """Show ``training`` until then after ``409 training_running``, even before ``/health``
        reports the lock."""
        self._powering_off = False
        self._blocked: dict[str, list[int]] = {}
        self._armed = True
        self._removed = False
        """The bag was taken off during the running inspection: its verdict is discarded."""
        self._hand_abort = False
        self._ready = False
        """The trigger reported ``ready`` for the bag on the plate and nothing has started yet."""
        self._ready_away = False
        """That report came while another page was open, e.g. for a bag of the teach-in."""
        self._page_active = True
        self._display = ""
        self._display_detail = ""
        self._last_lights = ""

        self._tick = QTimer(self)
        self._tick.setInterval(500)
        self._tick.timeout.connect(self._on_tick)
        self._tick.start()

        self._snap_key: tuple[object, ...] = ()
        state.snapshotChanged.connect(self._on_snapshot)
        state.hardwareChanged.connect(self._update)
        state.configChanged.connect(self._update)
        state.presenceChanged.connect(self._on_presence)
        state.triggerEvent.connect(self._on_trigger_event)
        self._update()

    def _bag(self):
        return self._repo.get_bag(self._selected_id) if self._selected_id else None

    def _bag_dict(self) -> dict:
        bag = self._bag()
        if bag is None:
            return {}
        parts = {p.class_number: p for p in self._repo.list_parts()}
        return serialize.bag_to_dict(bag, parts, self._state.trained_classes)

    def _derive(self) -> tuple[str, str]:
        now = self._clock()
        if self._powering_off:
            return "poweroff", ""
        if self._runner is not None:
            return "checking", ""
        st = self._state
        if st.gpio_fault:
            return "fault", st.gpio_fault
        if st.camera_fault:
            return "fault", st.camera_fault
        if st.snapshot.incompatible:
            return "fault", INCOMPATIBLE_TEXT
        if st.training_blocked or now < self._training_until:
            health = st.snapshot.health
            return "training", health.detail if health is not None and st.training_blocked else ""
        if self._fault_detail and now < self._fault_until:
            return "fault", self._fault_detail
        snap = st.snapshot
        if not snap.ready:
            health = snap.health
            if snap.starting:
                return "starting", health.detail if health else ""
            if not snap.ever_online and now - self._t0 < self._grace:
                return "starting", snap.error
            if snap.connection == "online" and health is not None:
                return "fault", f"Inspection backend {health.status}: {health.detail}"
            if snap.connection == "unknown" and now - self._t0 < self._grace:
                return "starting", ""
            return "fault", snap.error or "Inspection backend not reachable"
        if st.camera_state != "connected":
            return "starting", "Connecting camera"
        if self._result is not None:
            return self._result.kind, ""
        bag = self._bag_dict()
        if not bag:
            # A selected bag that has been deleted meanwhile also ends up here.
            return "nobag", ""
        if not bag["inspectable"] or self._selected_id in self._blocked:
            return "blocked", ""
        if st.station_config.inspection.auto_trigger:
            if st.trigger_uncalibrated:
                return "noplate", ""
            if not self._armed and st.presence:
                return "remove", ""
        return "idle", ""

    def _snapshot_key(self) -> tuple[object, ...]:
        """What the home page shows from the snapshot (it is republished every second)."""
        snap = self._state.snapshot
        health = snap.health
        return (
            snap.connection,
            snap.ready,
            snap.starting,
            snap.ever_online,
            snap.error,
            snap.incompatible,
            (health.status, health.detail, health.inspection_blocked) if health is not None else None,
            self._state.trained_classes,
            self._job_key(),
        )

    def _job_key(self) -> tuple[object, ...] | None:
        """What the home page shows of the running job (only while inspection is locked)."""
        job = self._state.snapshot.training_job if self._state.training_blocked else None
        if job is None:
            return None
        running = next((s for s in job.stages if s.status == "running"), None)
        return (
            job.job_id,
            job.status,
            job.stage,
            job.eta_s,
            job.progress,
            job.detail,
            (running.title, running.detail) if running is not None else None,
        )

    def _on_snapshot(self) -> None:
        key = self._snapshot_key()
        always, self._snap_key = key != self._snap_key, key
        self._update(always=always)

    def _on_tick(self) -> None:
        # Only time-based transitions (result hold, fault hold, start grace) come from the
        # tick: notify QML only when they change the display. Rebuilding every binding
        # twice a second made the on-screen keyboard stutter.
        self._update(always=False)

    @Slot()
    def _update(self, always: bool = True) -> None:
        now = self._clock()
        cfg = self._state.station_config.inspection
        if self._result is not None and cfg.result_hold_s > 0 and now - self._result_at >= cfg.result_hold_s:
            self._result = None
        if self._fault_detail and now >= self._fault_until:
            self._fault_detail = ""
        if self._training_until and now >= self._training_until:
            self._training_until = 0.0
        display, detail = self._derive()
        pattern = pattern_for_home_state(display)
        if pattern != self._last_lights:
            self._last_lights = pattern
            self._set_lights(pattern)
        moved = (display, detail) != (self._display, self._display_detail)
        if moved:
            if display != self._display:
                log.info("Display: %s %s", display, detail)
            self._display, self._display_detail = display, detail
        if always or moved:
            self.changed.emit()
        self._start_when_ready()

    @Property(str, notify=changed)
    def state(self) -> str:
        return self._display

    @Property(str, notify=changed)
    def trafficState(self) -> str:
        return {
            "ok": "ok",
            "nok": "nok",
            "fault": "fault",
            "checking": "warn",
            "starting": "warn",
            "nobag": "warn",
            "noplate": "warn",
            "remove": "warn",
            "training": "warn",
            "poweroff": "off",
        }.get(self._display, "idle")

    @Property(str, notify=changed)
    def statusTitle(self) -> str:
        return TITLES.get(self._display, TITLES["fault"])[0]

    @Property(str, notify=changed)
    def statusHint(self) -> str:
        if self._display == "idle":
            auto = self._state.station_config.inspection.auto_trigger
            return "Place the bag." if auto else "Place the bag and tap Start inspection."
        return TITLES.get(self._display, TITLES["fault"])[1]

    @Property(str, notify=changed)
    def faultDetail(self) -> str:
        return self._display_detail if self._display == "fault" else ""

    @Property(str, notify=changed)  # type: ignore[arg-type]
    def statusNote(self) -> str:
        """What to do, under the status title (only where the title alone is not enough)."""
        return TITLES[self._display][1] if self._display in ("remove", "noplate") else ""

    @Property(dict, notify=changed)  # type: ignore[arg-type]
    def trainingInfo(self) -> dict:
        """Stage, stage detail, progress and remaining time of the running job for the
        ``training`` display; ``{}`` while the job list has not arrived yet."""
        job = self._state.snapshot.training_job if self._display == "training" else None
        if job is None:
            return {}
        info = job_to_dict(job)
        return {
            "stage": info["stageTitle"] or info["statusText"],
            "detail": info["stageDetail"] or info["detail"],
            "progress": info["progress"],
            "eta": info["eta"],
            "status": info["status"],
        }

    @Property(list, notify=changed)
    def resultLines(self) -> list:
        if self._result is None or self._result.result is None:
            return []
        return result_lines(self._result.result, self._state.class_name)

    @Property(dict, notify=changed)
    def selectedBag(self) -> dict:
        return self._bag_dict()

    @Property(list, notify=changed)
    def blockedParts(self) -> list:
        """Display names of the parts that make the selected bag uninspectable."""
        bag = self._bag_dict()
        names = []
        for class_id in bag.get("untrained", []):
            part = self._repo.get_part(class_id)
            names.append(f"{part.part_number} {part.description}" if part else f"Class {class_id}")
        for class_id in self._blocked.get(self._selected_id, []):
            found = self._state.class_name(class_id)
            names.append(part_label(*found) if found else f"Class {class_id}")
        return names

    @Property(list, notify=changed)
    def counts(self) -> list:
        if self._result is not None and self._result.result is not None:
            return count_rows(self._result.result, self._state.class_name)
        bag = self._bag()
        if bag is None:
            return []
        rows = []
        for line in bag.parts:
            part = self._repo.get_part(line.class_number)
            rows.append(
                {
                    "part_number": part.part_number if part else f"Class {line.class_number}",
                    "description": part.description if part else "",
                    "expected": line.qty,
                    "actual": "-",
                    "match": None,
                }
            )
        return rows

    @Property(int, notify=changed)
    def shotsUsed(self) -> int:
        return self._progress.shots_taken

    @Property(int, notify=changed)
    def maxShots(self) -> int:
        return self._progress.max_shots or self._state.station_config.inspection.max_shots

    @Property(str, notify=changed)
    def phaseText(self) -> str:
        return PHASES.get(self._progress.phase, "")

    @Property(bool, notify=changed)
    def canStart(self) -> bool:
        return self._display in ("idle", "ok", "nok", "remove") and bool(self._bag_dict().get("inspectable"))

    @Property(bool, notify=changed)
    def busy(self) -> bool:
        return self._runner is not None

    @Property(bool, notify=changed)
    def autoTrigger(self) -> bool:
        return self._state.station_config.inspection.auto_trigger

    @Property(dict, notify=changed)
    def connection(self) -> dict:
        snap = self._state.snapshot
        if snap.inspection_blocked:
            # During training the inference service reports `starting` (model unloaded) but
            # is reachable. The home screen shows "Training in progress".
            return {"state": "online", "label": "Connected"}
        if snap.ready:
            health = snap.health
            degraded = health is not None and health.status == "degraded"
            return {
                "state": "degraded" if degraded else "online",
                "label": "Connected (degraded)" if degraded else "Connected",
            }
        if snap.starting or snap.connection == "unknown":
            return {"state": "starting", "label": "Connecting"}
        return {"state": "offline", "label": "No connection"}

    @Slot(str)
    def selectBag(self, bag_id: str) -> None:
        if self._runner is not None:
            return
        self._selected_id = bag_id
        self._result = None
        self._update()

    @Slot()
    def refresh(self) -> None:
        self._update()

    @Slot(bool)
    def setActive(self, active: bool) -> None:
        """The home page is visible; the auto trigger only fires then (not while teaching)."""
        returning = active and not self._page_active
        self._page_active = active
        if returning and self._ready and self._ready_away:
            # Placed on another page, possibly a single part of the teach-in: ask for it to be
            # taken off instead of inspecting it.
            self._ready = self._armed = False
            self._update()

    @Slot()
    def startInspection(self) -> None:
        self._update()
        if not self.canStart or self._runner_factory is None:
            return
        bag = self._bag()
        if bag is None:
            return
        pairs = []
        for line in bag.parts:
            if self._repo.get_part(line.class_number) is None:
                return
            pairs.append((line.class_number, line.qty))
        cfg = self._state.station_config
        plan = SequencePlan.from_settings(
            cfg.shaker, cfg.inspection.shake_cycles, cfg.inspection.images_during_shake
        )
        self._result = None
        self._armed = False
        self._removed = False
        self._ready = False
        self._progress = Progress(0, plan.total_shots, "")
        bag_label = f"P{bag.p_number}"

        def progress(p: Progress) -> None:
            post(lambda: self._on_progress(p))

        def done(outcome: Outcome) -> None:
            post(lambda: self._on_outcome(bag.id, outcome))

        self._runner = self._runner_factory(bag_label, bom_for(pairs), plan, cfg, progress, done)
        self._on_inspection(True)
        self._update()

    @Slot()
    def cancelInspection(self) -> None:
        if self._runner is not None:
            self._runner.cancel()

    def _on_progress(self, p: Progress) -> None:
        if self._runner is None:
            return
        self._progress = p
        self.changed.emit()

    def _on_outcome(self, bag_id: str, outcome: Outcome) -> None:
        self._runner = None
        self._on_inspection(False)
        if self._hand_abort:
            # Aborted because of a hand in view: the bag is still there; start again once
            # the hand is gone (the trigger then reports ``ready`` again).
            self._hand_abort = False
            self._armed = self._removed or outcome.kind == "cancelled"
        log.info("Inspection %s: %s %s", bag_id, outcome.kind, outcome.detail)
        if outcome.kind in ("ok", "nok") and self._removed:
            # The verdict was already on its way. Shown now it would stand for the next bag.
            log.info("Verdict discarded: the bag was taken off before it arrived")
        elif outcome.kind in ("ok", "nok"):
            self._result = outcome
            self._result_at = self._clock()
        elif outcome.kind == "fault":
            self._fault_detail = outcome.detail or "Inspection failed"
            self._fault_until = self._clock() + self._fault_hold
        elif outcome.kind == "blocked":
            self._blocked[bag_id] = outcome.unknown_classes
        elif outcome.kind == "training":
            # No verdict, no fault: training has taken over the GPU.
            self._training_until = self._clock() + self._fault_hold
        self._update()

    # ``hardware.trigger`` reports bag on/off (presence), ``ready`` (hand gone and bag
    # still) and ``hand`` (hand in view during the inspection). Only ``ready`` starts an
    # inspection; there is no timer here (``trigger_delay_s`` is unused).
    @Slot(bool)
    def _on_presence(self, present: bool) -> None:
        if present:
            if self._armed and self._result is not None:
                # A new bag: a verdict held with ``result_hold_s`` belongs to the previous one.
                self._result = None
                self._update()
        else:
            self._armed = True
            self._ready = False
            self._removed = self._runner is not None
            self.cancelInspection()
            if self._result is not None and self._state.station_config.inspection.result_hold_s == 0:
                self._result = None
            self._update()

    @Slot(str)
    def _on_trigger_event(self, event: str) -> None:
        if event == "ready":
            self._ready = bool(self._state.presence)
            self._ready_away = not self._page_active
            self._start_when_ready()
        elif event == "hand" and self._runner is not None:
            # Better let an inspection run than abort it wrongly: the trigger reports
            # ``hand`` only for a clearly new dark area (well above what shaking causes).
            log.info("Inspection aborted: hand in view")

            self._hand_abort = True
            self.cancelInspection()

    def _start_when_ready(self) -> None:
        """Start for the bag on the plate, now or as soon as the display allows it: the trigger
        reports ``ready`` only once, perhaps before a bag type was selected."""
        reading = self._state.trigger_reading
        if (
            self._ready
            and self._armed
            and self._page_active
            and self._display == "idle"
            and self._state.station_config.inspection.auto_trigger
            # Moved or a hand in view since then: the trigger reports ``ready`` again.
            and (reading is None or reading.state == "ready")
        ):
            self._ready = False
            self.startInspection()

    def set_powering_off(self, active: bool) -> None:
        """ "Powering off …": lamps off, no inspection; a running one is cancelled. ``False``
        after a failed power off: normal operation."""
        if active == self._powering_off:
            return
        self._powering_off = active
        if active:
            self.cancelInspection()
        self._update()

    def report_fault(self, detail: str) -> None:
        """An internal error elsewhere (exception hook): show the fault state for a while."""
        self._fault_detail = detail
        self._fault_until = self._clock() + max(self._fault_hold, 30.0)
        self._update()

    def shutdown(self) -> None:
        self._tick.stop()
        if self._runner is not None:
            self._runner.cancel()


def make_runner_factory(station: Any) -> RunnerFactory:
    """Production factory: an ``InspectionRunner`` on its own thread."""

    def factory(bag_label, bom, plan, cfg, on_progress, on_done):
        hw = station.hardware
        server = station.cfg.server
        if not hw.busy.acquire(blocking=False):
            post(lambda: on_done(Outcome("fault", detail="Hardware busy (teach-in/test running)")))

            class _Noop:
                def cancel(self) -> None:
                    pass

            return _Noop()
        runner = InspectionRunner(
            station.client,
            hw.sequencer,
            bag_id=bag_label,
            bom=bom,
            plan=plan,
            jpeg_quality=cfg.camera.jpg_quality,
            max_shots=cfg.inspection.max_shots,
            shot_deadline_s=server.shot_deadline_s,
            shot_timeout_s=server.shot_timeout_s,
            on_progress=on_progress,
        )

        def work() -> None:
            try:
                outcome = runner.run()
            except Exception as exc:  # never let a bug look like a verdict
                log.exception("Inspection sequence crashed")
                outcome = Outcome("fault", detail=f"Internal error: {exc}")
            finally:
                hw.busy.release()
            on_done(outcome)

        threading.Thread(target=work, name="inspection", daemon=True).start()
        return runner

    return factory
