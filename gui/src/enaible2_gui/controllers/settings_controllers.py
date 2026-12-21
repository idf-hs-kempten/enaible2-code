"""Settings tabs: Overview (status), Models, System (hardware tests, trigger)."""

from __future__ import annotations

import logging
import math
import shutil
from typing import Any

from enaible2_core.station.api import ModelsOut
from PySide6.QtCore import QObject, Signal

from ..client.api import ApiError, describe_error
from ..core.training_lock import MODELS_LOCKED, is_training_running
from ..hardware.trigger import Calibration, Thresholds
from ..qt.dispatch import post, run_task
from ..qt.meta import Property, Slot
from .notice_controller import auto_activation_info

log = logging.getLogger(__name__)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        if abs(value) < 1 and value != 0:
            return f"{value * 100:.2f} %" if value >= 0.001 else f"{value:.2e}"
        return f"{value:.3g}"
    return str(value)


MAIN_METRICS = {
    # Keys from production-training (`training/gates.py` → the bundle's `metrics.json`),
    # measured on the optional evaluation set of real bag images: rejection rate in %,
    # false accepts as a count.
    "eval_bags_frr": ("False rejection rate", "rate"),
    "eval_bags_false_accepts": ("False accepts", "count"),
    "eval_bags_far_upper": ("False accept rate upper bound", "rate"),
}
"""Metrics shown in the model list and the comparison, in this order. When none is present
(older bundle, model without an evaluation set) the list shows the available numbers raw."""


def _rate(value: float) -> str:
    """Rate as percent with three significant digits: 0.0973 → "9.73 %"."""
    return f"{value * 100:.3g} %"


def metric_to_dict(key: str, value: float | int, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    label, kind = MAIN_METRICS.get(key, (key.replace("_", " "), ""))
    if kind == "rate":
        text = _rate(float(value))
    elif kind == "count":
        text = str(int(value))
        negatives = (metrics or {}).get(key.replace("_false_accepts", "_negatives"))
        if isinstance(negatives, int | float) and not isinstance(negatives, bool) and negatives > 0:
            text += f" of {int(negatives)}"
    else:
        text = _fmt(value)
    return {"key": key, "label": label, "value": text, "raw": float(value)}


def metric_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """The main metrics of a bundle; without them all numbers raw (sorted)."""
    main = [k for k in MAIN_METRICS if k in metrics]
    keys = main or sorted(metrics)
    return [metric_to_dict(k, metrics[k], metrics) for k in keys]


BUSY_TEXT = {
    # Labels of production-inference's `watchdog.busy(...)` (app/).
    "shot": "image",
    "capture": "capture",
    "model swap": "loading model",
    "policy swap": "calibration",
    "smoke test": "smoke test",
}

DISK_TEXT = {
    "low": "Disk space low – older log data is being deleted",
    "critical": "Disk space critical – images are no longer stored",
}


def busy_text(h: Any) -> str:
    """`` · busy: image (3 s)`` while the workstation's GPU is busy; ``""`` otherwise
    (also for servers that do not report ``busy``)."""
    label = getattr(h, "busy", None)
    if not label:
        return ""
    seconds = getattr(h, "busy_s", None)
    return f" · busy: {BUSY_TEXT.get(label, label)}" + (f" ({seconds:.0f} s)" if seconds is not None else "")


def workstation_disk(h: Any) -> dict[str, Any] | None:
    """Overview row for the workstation's data disk, by ``disk.level``; servers without
    ``disk`` only send ``disk_free_gb`` (shown without a level)."""
    if h is None:
        return None
    disk = getattr(h, "disk", None)
    if disk is not None:
        level = disk.level
        detail = f"{disk.free_gb:.0f} GB free"
        if level in DISK_TEXT:
            detail = f"{DISK_TEXT[level]} · {detail}"
        parts = [
            (disk.db_gb, "DB"),
            (disk.images_gb, "images"),
            (disk.captures_gb, "captures"),
        ]
        used = [f"{name} {value:.1f} GB" for value, name in parts if value is not None]
        if used:
            detail += " · " + ", ".join(used)
        if disk.pruned_inspections:
            detail += f" · {disk.pruned_inspections} old inspections deleted"
        return {"ok": level == "ok", "warn": level == "low", "detail": detail, "level": level}
    if h.disk_free_gb is not None:
        return {"ok": True, "warn": False, "detail": f"{h.disk_free_gb:.0f} GB free", "level": ""}
    return None


class StatusController(QObject):
    """Health of inference, training, camera, GPIO and disk for the overview tab."""

    changed = Signal()

    def __init__(self, station: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._station = station
        station.state.snapshotChanged.connect(self.changed)
        station.state.hardwareChanged.connect(self.changed)
        self._mirror: dict[str, Any] | None = None

    def set_mirror(self, row: dict[str, Any] | None) -> None:
        """Row "Catalog backup" (``MirrorStatus.overview``); GUI thread."""
        if row != self._mirror:
            self._mirror = row
            self.changed.emit()

    @Property(list, notify=changed)
    def items(self) -> list:
        st = self._station.state
        snap = st.snapshot
        h = snap.health
        if snap.inspection_blocked:
            inf = {
                "ok": False,
                "warn": True,
                "detail": "Training in progress. Inspection paused and model unloaded.",
            }
        elif snap.ready:
            inf = {
                "ok": h.status == "ready",
                "warn": h.status != "ready",
                "detail": f"{h.status} · {h.device or '-'} · model {h.bundle_id or '-'}"
                + (f" · {h.detail}" if h.status == "degraded" and h.detail else "")
                + busy_text(h),
            }
        elif snap.starting:
            inf = {"ok": False, "warn": True, "detail": f"starting: {h.detail if h else ''}"}
        else:
            inf = {"ok": False, "warn": False, "detail": snap.error or "not reachable"}
        if h is not None and h.config_error:
            inf = {"ok": False, "warn": True, "detail": f"Configuration error: {h.config_error}"}
        t = snap.training
        tr = (
            {"ok": t.ready, "warn": not t.ready, "detail": f"{t.status} {t.detail}".strip()}
            if t is not None
            else {"ok": False, "warn": True, "detail": snap.training_error or "unknown"}
        )
        cam_ok = st.camera_state == "connected"
        cam = {
            "ok": cam_ok,
            "warn": st.camera_state == "connecting",
            "detail": f"{st.camera_kind} · {st.camera_state}"
            + (f" · {st.camera_detail}" if not cam_ok and st.camera_detail else ""),
        }
        gpio = {
            "ok": not st.gpio_fault,
            "warn": st.gpio_kind == "mock" and not st.gpio_fault,
            "detail": st.gpio_fault or ("Jetson.GPIO" if st.gpio_kind == "jetson" else "Mock (no GPIO)"),
        }
        try:
            usage = shutil.disk_usage(self._station.cfg.state_path)
            free = usage.free / 1e9
            disk = {"ok": free > 2, "warn": free <= 2, "detail": f"{free:.1f} GB free"}
        except OSError as exc:
            disk = {"ok": False, "warn": True, "detail": str(exc)}
        rows = [
            ("Inference", "cpu", inf),
            ("Training", "bolt", tr),
            ("Camera", "camera", cam),
            ("Shaker & traffic light", "shake", gpio),
            ("Jetson disk", "image", disk),
        ]
        ws = workstation_disk(h)
        if ws is not None:
            rows.append(("Workstation disk", "image", ws))
        if self._mirror is not None:
            rows.append(("Catalog backup", "refresh", dict(self._mirror)))
        # Notices of the inference service (e.g. database restored from backup); they also
        # appear in the banner at the bottom (``NoticeController``).
        for warning in h.warnings if h is not None and snap.connection == "online" else []:
            rows.append(("Notice", "alert", {"ok": False, "warn": True, "detail": warning}))
        if h is not None and h.restarts:
            rows.append(
                (
                    "Watchdog",
                    "refresh",
                    {"ok": False, "warn": True, "detail": f"Restarts by watchdog: {h.restarts}"},
                )
            )
        return [dict(item, label=label, icon=icon) for label, icon, item in rows]

    @Property(str, notify=changed)
    def bundleId(self) -> str:
        cat = self._station.state.snapshot.catalog
        return cat.bundle_id if cat is not None else ""

    @Property(int, notify=changed)
    def modelClasses(self) -> int:
        cat = self._station.state.snapshot.catalog
        return len(cat.classes) if cat is not None else 0

    @Property(bool, notify=changed)
    def fromCache(self) -> bool:
        return self._station.state.snapshot.config_from_cache


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.0f} %"


def _class_name(part_number: Any, description: Any) -> str:
    part_number, description = str(part_number or "").strip(), str(description or "").strip()
    return " ".join(x for x in (part_number, description) if x) or "?"


def parse_class_report(raw: Any) -> dict[str, Any] | None:
    """A bundle's class report reduced to strings and numbers for QML, or None if unreadable."""
    if not isinstance(raw, dict) or not isinstance(raw.get("classes"), list):
        return None
    flagged_raw = raw.get("degraded")
    flagged = (
        {int(x) for x in flagged_raw if isinstance(x, int) and not isinstance(x, bool)}
        if isinstance(flagged_raw, list)
        else set()
    )
    rows: list[dict[str, Any]] = []
    for entry in raw["classes"]:
        if not isinstance(entry, dict):
            continue
        class_id = entry.get("class_id")
        if not isinstance(class_id, int) or isinstance(class_id, bool):
            continue
        before, after, delta = _num(entry.get("before")), _num(entry.get("after")), _num(entry.get("delta"))
        if delta is None and before is not None and after is not None:
            delta = after - before
        support = _num(entry.get("support"))
        rows.append(
            {
                "classId": class_id,
                "part_number": str(entry.get("part_number") or ""),
                "description": str(entry.get("description") or ""),
                "name": _class_name(entry.get("part_number"), entry.get("description")),
                "before": _pct(before),
                "after": _pct(after),
                "delta": "" if delta is None else f"{delta * 100:+.0f} pts".replace("-", "−"),
                "deltaRaw": 0.0 if delta is None else delta,
                "isNew": before is None,
                "support": int(support) if support is not None else 0,
                "degraded": class_id in flagged,
            }
        )
    if not rows:
        return None
    worse = sorted((r for r in rows if r["degraded"]), key=lambda r: r["deltaRaw"])
    new = [r for r in rows if r["isNew"] and not r["degraded"]]
    better = sorted(
        (r for r in rows if not r["isNew"] and not r["degraded"] and r["deltaRaw"] > 0),
        key=lambda r: -r["deltaRaw"],
    )
    confusions: list[dict[str, Any]] = []
    raw_confusions = raw.get("confusions")
    for c in raw_confusions if isinstance(raw_confusions, list) else []:
        if not isinstance(c, dict):
            continue
        share, count = _num(c.get("share")), _num(c.get("count"))
        true = _class_name(c.get("true_part_number"), c.get("true_description"))
        pred = _class_name(c.get("pred_part_number"), c.get("pred_description"))
        text = f"{true} → {pred}"
        confusions.append(
            {
                "text": text,
                "share": _pct(share) if share is not None else "",
                "count": int(count) if count is not None else 0,
            }
        )
    sets = raw.get("sets")
    return {
        "baseBundle": str(raw.get("base_bundle") or ""),
        "sets": ", ".join(str(x) for x in sets) if isinstance(sets, list) else str(sets or ""),
        "worse": worse,
        "better": new + better,
        "confusions": confusions,
        "degradedCount": len(worse),
        "degradedNames": [r["name"] for r in worse],
    }


def bundle_to_dict(
    b: Any, active_id: str | None, factory_id: str | None, previous_id: str | None = None
) -> dict[str, Any]:
    m = b.manifest
    raw_metrics = b.metrics or {}
    metrics = {
        k: v for k, v in raw_metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    }
    report = parse_class_report(raw_metrics.get("class_report"))
    generation = getattr(b, "generation", None)
    created = m.created_at[:16].replace("T", " ") if m else ""
    return {
        "id": b.bundle_id,
        "status": b.status,
        "statusText": {
            "active": "Active",
            "candidate": "Candidate",
            "retired": "Previously active",
            "invalid": "Invalid",
        }.get(b.status, b.status),
        "active": b.bundle_id == active_id,
        # Active before the current one (`ModelsOut.previous_id`): the way back.
        "previous": previous_id is not None and b.bundle_id == previous_id and b.bundle_id != active_id,
        "factory": b.factory or b.bundle_id == factory_id,
        "label": (m.label if m else "") or b.bundle_id,
        "generation": generation if generation is not None else -1,
        "number": f"No. {generation}" if generation is not None else "",
        "createdAt": created,
        "newClasses": list(m.new_classes) if m else [],
        "base": (m.base_bundle or "") if m else "",
        "metrics": metric_rows(metrics),
        "error": b.error or "",
        "hasReport": report is not None,
        "report": report or {},
        "degradedCount": report["degradedCount"] if report else 0,
        "degradedNames": report["degradedNames"] if report else [],
        # Warnings of the post-training checks (production-training); they never block.
        "warnings": [str(w) for w in raw_metrics.get("warnings") or [] if isinstance(w, str)],
    }


def newest_candidate(bundles: list[Any]) -> Any | None:
    """The candidate installed last: highest ``generation`` (install order, independent
    of the clock); servers without generations fall back to list order."""
    candidates = [(i, b) for i, b in enumerate(bundles) if b.status == "candidate"]
    if not candidates:
        return None

    return max(candidates, key=lambda item: (_generation_key(item[1]), item[0]))[1]


def _generation_key(bundle: Any) -> float:
    generation = getattr(bundle, "generation", None)
    return float("-inf") if generation is None else float(generation)


class ModelsController(QObject):
    """Settings, Models tab. Activation is locked during training but stays possible while
    inference is in error, since choosing another model is the only way back.
    """

    changed = Signal()

    def __init__(self, station: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._station = station
        self._models: ModelsOut | None = station.state.snapshot.models
        self._snapshot_models = self._models
        self._refresh_request = 0
        self._refresh_error = ""
        self._message = ""
        self._error = False
        self._busy = False
        self._state_key = self._key()
        station.state.snapshotChanged.connect(self._on_snapshot)

    def _key(self) -> tuple[object, ...]:
        state = self._station.state
        auto = state.snapshot.health.auto_activation if state.snapshot.health is not None else None
        job = state.snapshot.job(auto.job_id) if auto is not None else None
        return (
            state.active_bundle_id,
            state.snapshot.connection,
            state.training_blocked,
            self._inference_error(),
            auto,
            tuple(job.warnings) if job is not None else None,
        )

    def _on_snapshot(self) -> None:
        key = self._key()
        snap = self._station.state.snapshot
        models_changed = snap.models != self._snapshot_models
        if models_changed:
            self._snapshot_models = snap.models
            if snap.models is not None and snap.models.active_id == snap.active_bundle_id:
                self._refresh_request += 1  # An older in-flight response must not replace this snapshot.
                self._models = snap.models
                if snap.connection == "online":
                    self._refresh_error = ""
        if key != self._state_key or models_changed:
            self._state_key = key
            if snap.connection == "online" and (
                self._models is None
                or self._models.active_id != snap.active_bundle_id
                or bool(self._refresh_error)
                or (
                    snap.health is not None
                    and snap.health.auto_activation is not None
                    and snap.health.auto_activation != self._models.auto_activation
                )
            ):
                self.refresh()
            self.changed.emit()

    def _inference_error(self) -> str:
        snap = self._station.state.snapshot
        health = snap.health
        if snap.connection != "online" or health is None or health.status != "error":
            return ""
        return health.detail or "Inference error"

    @Property(bool, notify=changed)  # type: ignore[arg-type]
    def trainingBlocked(self) -> bool:
        return bool(self._station.state.training_blocked)

    @Property(str, notify=changed)  # type: ignore[arg-type]
    def lockText(self) -> str:
        return MODELS_LOCKED if self._station.state.training_blocked else ""

    @Property(dict, notify=changed)  # type: ignore[arg-type]
    def autoActivation(self) -> dict:
        """Result of the automatic activation after the latest training, with the job's
        warnings; ``{}`` without a result. ``stillActive``: the automatically activated
        model is still active."""
        info = auto_activation_info(self._station.state.snapshot, self._models)
        if info:
            active = (
                self._models.active_id if self._models is not None else self._station.state.active_bundle_id
            )
            info["stillActive"] = info["activated"] and active == info["bundleId"]
        return info

    @Property(str, notify=changed)  # type: ignore[arg-type]
    def inferenceError(self) -> str:
        """Inference detail in state ``error`` (``""`` otherwise); activation stays possible."""
        return self._inference_error()

    def _bundles(self) -> list[dict[str, Any]]:
        if self._models is None:
            return []
        m = self._models
        previous = getattr(m, "previous_id", None)
        # Newest first, by install order (`generation`, independent of the clock); without
        # generations the server's order counts (oldest first).
        order = sorted(
            enumerate(m.bundles),
            key=lambda item: (_generation_key(item[1]), item[0]),
            reverse=True,
        )
        return [bundle_to_dict(b, m.active_id, m.factory_id, previous) for _, b in order]

    def _active(self) -> dict[str, Any]:
        return next((b for b in self._bundles() if b["active"]), {})

    def _candidate(self) -> dict[str, Any]:
        if self._models is None:
            return {}
        m = self._models
        cand = newest_candidate(m.bundles)
        return bundle_to_dict(cand, m.active_id, m.factory_id) if cand is not None else {}

    @Property(list, notify=changed)
    def bundles(self) -> list:
        return self._bundles()

    @Property(dict, notify=changed)
    def active(self) -> dict:
        return self._active()

    @Property(dict, notify=changed)
    def candidate(self) -> dict:
        """The newest candidate (highest generation), ``{}`` if there is none."""
        return self._candidate()

    @Property(list, notify=changed)
    def comparison(self) -> list:
        """Metric rows candidate vs active (newest candidate)."""
        cand = self._candidate() or None
        act = self._active()
        if cand is None or not act:
            return []
        a = {m["key"]: m for m in act["metrics"]}
        return [
            {
                "key": m["key"],
                "label": m["label"],
                "candidate": m["value"],
                "active": a[m["key"]]["value"] if m["key"] in a else "-",
            }
            for m in cand["metrics"]
        ]

    @Property(str, notify=changed)
    def message(self) -> str:
        return self._refresh_error or self._message

    @Property(bool, notify=changed)
    def messageIsError(self) -> bool:
        return bool(self._refresh_error) or self._error

    @Property(bool, notify=changed)
    def busy(self) -> bool:
        return self._busy

    @Slot()
    def refresh(self) -> None:
        self._refresh_request += 1
        request = self._refresh_request

        def done(models: ModelsOut) -> None:
            if request != self._refresh_request:
                return
            self._models = models
            self._refresh_error = ""
            self.changed.emit()

        def failed(exc: BaseException) -> None:
            if request != self._refresh_request:
                return
            self._refresh_error = describe_error(exc)
            self.changed.emit()

        run_task(self._station.client.models, done, failed)

    def _act(self, work: Any, ok: str) -> None:
        if self._busy:
            return
        self._refresh_request += 1
        self._refresh_error = ""
        self._busy, self._message, self._error = True, "", False
        self.changed.emit()

        def done(result: Any) -> None:
            self._busy, self._message, self._error = False, ok, False
            if isinstance(result, ModelsOut):
                self._refresh_request += 1
                self._models = result
            self._station.monitor.refresh()
            self.changed.emit()
            self.refresh()

        def failed(exc: BaseException) -> None:
            self._busy, self._error = False, True
            if is_training_running(exc):
                self._message = MODELS_LOCKED
            elif isinstance(exc, ApiError) and exc.error_code == "smoke_test_failed":
                self._message = f"Smoke test failed – the model was not activated. ({exc.detail})"
            elif isinstance(exc, ApiError):
                self._message = f"Rejected: {exc.detail}"
            else:
                self._message = describe_error(exc)
            self.changed.emit()
            self.refresh()

        run_task(work, done, failed)

    def _locked(self) -> bool:
        if not self._station.state.training_blocked:
            return False
        self._message, self._error = MODELS_LOCKED, True
        self.changed.emit()
        return True

    @Slot(str)
    def activate(self, bundle_id: str) -> None:
        if self._locked():
            return
        self._act(
            lambda: self._station.client.activate_model(bundle_id, "GUI: confirmed by operator"),
            "Model activated.",
        )


TRIGGER_STATES = {
    "empty": "Empty",
    "unclear": "Plate bright, edges not found (clean the plate)",
    "waiting": "Bag detected",
    "hand": "Waiting: hand in the picture",
    "motion": "Waiting: motion",
    "ready": "Bag lies still",
    "inspecting": "Inspecting",
    "stale": "No camera image",
    "uncalibrated": "Not calibrated",
}


def _live(value: float, digits: int) -> str:
    """Number for the live display; ``–`` while unknown."""
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value:.{digits}f}"


def _short(value: float) -> str:
    """Threshold for the input fields: ``0.5``, ``50``."""
    return f"{value:g}"


def _parse_pct(text: str) -> float:
    """``0,5`` / ``0.5`` / ``0,5 %`` → 0.5; NaN when unreadable."""
    try:
        return float(text.replace("%", "").replace(",", ".").strip())
    except ValueError:
        return math.nan


class SystemController(QObject):
    """Settings, System tab: hardware tests and the presence trigger.

    Live trigger values update only while the tab is visible; thresholds are saved at once
    to trigger.json.
    """

    changed = Signal()
    triggerChanged = Signal()

    def __init__(self, station: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._station = station
        self._message = ""
        self._error = False
        self._trigger_message = ""
        self._trigger_error = False
        self._calibrating = False
        station.state.triggerReading.connect(self.triggerChanged)

    @Property(str, notify=changed)
    def message(self) -> str:
        return self._message

    @Property(bool, notify=changed)
    def messageIsError(self) -> bool:
        return self._error

    @Slot()
    def testTrafficLight(self) -> None:
        self._station.hardware.lights.light.request_test()
        self._message, self._error = "Traffic light test running.", False
        self.changed.emit()

    @Slot(result=bool)
    def testShaker(self) -> bool:
        ok = self._station.hardware.test_shaker()
        self._message, self._error = ("Shaker test running." if ok else "Hardware busy."), not ok
        self.changed.emit()
        return ok

    def _trigger(self) -> Any:
        return self._station.hardware.trigger

    def _reading(self) -> Any:
        return self._station.state.trigger_reading if self._trigger() is not None else None

    @Property(bool, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerAvailable(self) -> bool:
        return self._trigger() is not None

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerState(self) -> str:
        if self._trigger() is None:
            return "No trigger (dummy camera)"
        r = self._reading()
        return TRIGGER_STATES.get(r.state, r.state) if r is not None else "–"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerDark(self) -> str:
        r = self._reading()
        return _live(r.dark_pct, 2) if r is not None else "–"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerHand(self) -> str:
        r = self._reading()
        return _live(r.hand_pct, 1) if r is not None else "–"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerDelta(self) -> str:
        r = self._reading()
        return _live(r.delta_pct, 2) if r is not None else "–"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerPlate(self) -> str:
        """Plate tracking: edges found with tilt, or disturbed."""
        r = self._reading()
        if r is None or r.plate_found is None:
            return "–"
        if not r.plate_found:
            return "edges covered (bag or hand) – coarse position"
        return f"found, tilt {_live(r.tilt_deg, 1)}°"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerLevel(self) -> str:
        r = self._reading()
        if r is not None and math.isfinite(r.level):
            return _live(r.level, 0)
        cal = self._trigger().calibration if self._trigger() is not None else None
        return _live(cal.level, 0) if cal is not None else "–"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerCalibratedAt(self) -> str:
        cal = self._trigger().calibration if self._trigger() is not None else None
        return cal.at.replace("T", " ") if cal is not None and cal.at else "–"

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def bagThreshold(self) -> str:
        return _short(self._station.hardware.trigger_thresholds.bag_pct)

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def handThreshold(self) -> str:
        return _short(self._station.hardware.trigger_thresholds.hand_pct)

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def bagDefault(self) -> str:
        return _short(self._station.hardware.trigger_defaults.bag_pct)

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def handDefault(self) -> str:
        return _short(self._station.hardware.trigger_defaults.hand_pct)

    @Property(str, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerMessage(self) -> str:
        return self._trigger_message

    @Property(bool, notify=triggerChanged)  # type: ignore[arg-type]
    def triggerMessageIsError(self) -> bool:
        return self._trigger_error

    @Property(bool, notify=triggerChanged)  # type: ignore[arg-type]
    def calibrating(self) -> bool:
        return self._calibrating

    def _say(self, text: str, error: bool) -> None:
        self._trigger_message, self._trigger_error = text, error
        self.triggerChanged.emit()

    @Slot(bool)
    def setTriggerLive(self, live: bool) -> None:
        self._station.hardware.set_trigger_live(live)
        if not live and (self._trigger_message or self._trigger_error):
            self._say("", False)

    @Slot(str, str)
    def saveTriggerThresholds(self, bag: str, hand: str) -> None:
        thresholds = Thresholds(_parse_pct(bag), _parse_pct(hand))
        error = thresholds.error() or self._station.hardware.set_trigger_thresholds(thresholds)
        self._say(error or "Thresholds saved.", bool(error))

    @Slot()
    def calibrateTrigger(self) -> None:
        if self._calibrating:
            return
        self._calibrating = True
        self._say("Calibrating …", False)

        def done(cal: Calibration | None, error: str) -> None:
            def show() -> None:
                self._calibrating = False
                if cal is None:
                    self._say(f"Calibration failed: {error}", True)
                elif error:
                    self._say(
                        f"Calibrated (brightness {cal.level:.0f}), but not saved. Please calibrate again.",
                        True,
                    )
                else:
                    self._say(f"Calibrated: brightness {cal.level:.0f}.", False)

            post(show)

        self._station.hardware.calibrate_trigger(done)
