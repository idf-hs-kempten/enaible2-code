"""Start notices shown in one dialog: version mismatch, missing touch guard, automatic
model activation and inference warnings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..core.cache import atomic_write_text
from ..qt.meta import Property, Slot

log = logging.getLogger(__name__)

SEEN_FILE = "seen_notices.json"
WORKSTATION_VERSION = re.compile(r"enaible2-inference (\S+?)(?::|\s|$)")
"""The release of the inference service is in the ``detail`` of its health answer."""

ROLLBACK_HINT = (
    "Training warnings are for information only. Whether to switch back to the previous model "
    "is up to the supervisor under Settings → Models."
)


def auto_activation_info(snap: Any, models: Any = None) -> dict[str, Any]:
    """The result of the automatic activation for display, `{}` without one."""
    auto = getattr(models, "auto_activation", None) if models is not None else None
    if auto is None and snap.health is not None:
        auto = snap.health.auto_activation
    if auto is None:
        return {}
    job = snap.job(auto.job_id)
    warnings: list[str] = list(job.warnings) if job is not None else []
    if not warnings:
        listed = models if models is not None else snap.models
        bundle = next((b for b in getattr(listed, "bundles", []) if b.bundle_id == auto.bundle_id), None)
        raw = (bundle.metrics or {}).get("warnings") if bundle is not None else None
        warnings = [str(w) for w in raw or [] if isinstance(w, str)]
    activated = auto.outcome == "activated"
    return {
        "jobId": auto.job_id,
        "bundleId": auto.bundle_id,
        "outcome": auto.outcome,
        "activated": activated,
        "title": "New model active" if activated else "New model not activated",
        "detail": auto.detail
        or (
            f"New model from training {auto.job_id} activated automatically"
            if activated
            else f"New model from training {auto.job_id} not activated"
        ),
        "warnings": warnings,
    }


class NoticeController(QObject):
    changed = Signal()

    def __init__(
        self,
        station: Any,
        state_dir: Path,
        parent: QObject | None = None,
        *,
        jetson_version: str = "",
        touch_guard: str = "",
    ) -> None:
        super().__init__(parent)
        self._station = station
        self._jetson_version = jetson_version
        self._touch_guard_missing = touch_guard == "missing"
        self._hidden_version = ""
        self._seen_path = Path(state_dir) / SEEN_FILE
        self._seen_job = self._load_seen()
        self._hidden_warnings = ""
        self._items: list[dict[str, Any]] = []
        self._key: tuple[object, ...] = ()
        station.state.snapshotChanged.connect(self._rebuild)
        self._rebuild()

    def _load_seen(self) -> str:
        try:
            data = json.loads(self._seen_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ""
        value = data.get("auto_activation_job") if isinstance(data, dict) else None
        return str(value) if value else ""

    def _save_seen(self, job_id: str) -> None:
        try:
            atomic_write_text(self._seen_path, json.dumps({"auto_activation_job": job_id}) + "\n")
        except OSError as exc:
            log.warning("Could not save seen notices: %s", exc)

    @staticmethod
    def _warnings_key(warnings: list[str]) -> str:
        return "warnings:" + hashlib.sha1("\n".join(warnings).encode("utf-8")).hexdigest()[:12]

    def _build(self) -> list[dict[str, Any]]:
        snap = self._station.state.snapshot
        items: list[dict[str, Any]] = []
        version = self._version_item(snap)
        if version and version["key"] != self._hidden_version:
            items.append(version)
        if self._touch_guard_missing:
            items.append(
                {
                    "key": "touchguard",
                    "tone": "warn",
                    "title": "Touch guard not active",
                    "text": "Swiping at the screen edge can leave the inspection software. "
                    "Inspection continues. Please inform the technician.",
                    "lines": [],
                }
            )
        auto = auto_activation_info(snap)
        if auto and auto["jobId"] != self._seen_job:
            items.append(
                {
                    "key": "auto:" + auto["jobId"],
                    "tone": "ok" if auto["activated"] and not auto["warnings"] else "warn",
                    "title": auto["title"],
                    "text": auto["detail"] + ("\n" + ROLLBACK_HINT if auto["activated"] else ""),
                    "lines": auto["warnings"],
                }
            )
        health = snap.health if snap.connection == "online" else None
        warnings = [w for w in (health.warnings if health is not None else []) if w]
        if warnings and self._warnings_key(warnings) != self._hidden_warnings:
            items.append(
                {
                    "key": self._warnings_key(warnings),
                    "tone": "warn",
                    "title": "Inference notice",
                    "text": "Inspection continues. Please inform the technician.",
                    "lines": warnings,
                }
            )
        return items

    def _version_item(self, snap: Any) -> dict[str, Any]:
        health = snap.health if snap.connection == "online" else None
        found = WORKSTATION_VERSION.search(health.detail) if health is not None else None
        workstation = found.group(1) if found else ""
        differs = bool(workstation and self._jetson_version and workstation != self._jetson_version)
        if not (snap.incompatible or differs):
            return {}
        text = f"Workstation {workstation or 'unknown'}, Jetson {self._jetson_version or 'unknown'}. "
        text += (
            "Inspection is blocked until both devices run the same release."
            if snap.incompatible
            else "Both devices should run the same release."
        )
        return {
            "key": f"version:{workstation}:{self._jetson_version}:{bool(snap.incompatible)}",
            "tone": "warn",
            "title": "Software versions do not match",
            "text": text + " Please inform the technician.",
            "lines": [],
        }

    @Slot()
    def _rebuild(self) -> None:
        items = self._build()
        key = tuple((i["key"], i["text"], tuple(i["lines"])) for i in items)
        if key != self._key:
            self._key = key
            self._items = items
            self.changed.emit()

    @Property(list, notify=changed)  # type: ignore[arg-type]
    def items(self) -> list:
        return list(self._items)

    @Slot(str)
    def dismiss(self, key: str) -> None:
        if key.startswith("auto:"):
            self._seen_job = key.removeprefix("auto:")
            self._save_seen(self._seen_job)
        elif key.startswith("warnings:"):
            self._hidden_warnings = key
        elif key.startswith("version:"):
            self._hidden_version = key
        elif key == "touchguard":
            self._touch_guard_missing = False
        self._rebuild()
