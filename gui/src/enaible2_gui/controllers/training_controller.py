"""Settings, Training tab: start, follow, cancel and resume a training job.

Jobs are polled on the thread pool, faster while the tab is visible. A job covers all
parts with captures on the workstation.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from enaible2_core.bundle.manifest import ClassEntry
from enaible2_core.station.api import JobCreate, JobsOut, JobState
from PySide6.QtCore import QObject, QTimer, Signal

from ..client.api import ApiError, StationError, TransportError, describe_error
from ..qt.dispatch import run_task
from ..qt.meta import Property, Slot
from . import serialize
from .settings_controllers import parse_class_report

log = logging.getLogger(__name__)

STATUS_TEXT = {
    "queued": "Queued",
    "running": "Running",
    "succeeded": "Finished",
    "failed": "Failed",
    "cancelled": "Canceled",
    "interrupted": "Interrupted",
    "pending": "Pending",
    "done": "Done",
    "skipped": "Skipped",
}


def eta_text(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def job_to_dict(job: JobState) -> dict[str, Any]:
    running = next((s for s in job.stages if s.status == "running"), None)
    return {
        "detail": job.detail or "",
        "stageDetail": (running.detail or "") if running is not None else "",
        "stageTitle": running.title if running is not None else "",
        "id": job.job_id,
        "status": job.status,
        "statusText": STATUS_TEXT.get(job.status, job.status),
        "progress": job.progress,
        "eta": eta_text(job.eta_s),
        "stage": job.stage or "",
        "error": job.error or "",
        "candidate": job.candidate_bundle_id or "",
        "warnings": list(job.warnings),
        "createdAt": job.created_at,
        "classes": [
            f"{c.part_number} {c.description}".strip() or f"Class {c.class_id}" for c in job.new_classes
        ],
        "stages": [
            {
                "name": s.name,
                "title": s.title,
                "status": s.status,
                "statusText": STATUS_TEXT.get(s.status, s.status),
                "seconds": s.seconds or 0,
                "detail": s.detail or "",
            }
            for s in job.stages
        ],
        # Cancelling is final (production-training cannot resume a `cancelled` job).
        "resumable": job.status in ("interrupted", "failed"),
        "cancellable": job.status in ("queued", "running"),
    }


class TrainingController(QObject):
    changed = Signal()

    def __init__(
        self,
        station: Any,
        repository: Any,
        parent: QObject | None = None,
        fast_s: float = 3.0,
        slow_s: float = 30.0,
    ) -> None:
        super().__init__(parent)
        self._station = station
        self._repo = repository
        self._jobs: JobsOut | None = None
        self._reports: dict[str, dict[str, Any]] = {}
        """Class report per candidate bundle id (fetched once from ``GET /models``)."""
        self._online = True
        self._offline_text = ""
        self._message = ""
        self._busy = False
        self._polling = False
        self._fast = int(fast_s * 1000)
        self._slow = int(slow_s * 1000)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.poll)
        self._timer.start(self._slow)
        self._snap_key: tuple[object, ...] = ()
        station.state.snapshotChanged.connect(self._on_snapshot)

    def _on_snapshot(self) -> None:
        """The snapshot is republished every second; the parts lists read SQLite. Rebuild
        them only when what they show changed (classes, captures, models, teach plan)."""
        state = self._station.state
        snap = state.snapshot
        key = (
            state.trained_classes,
            state.active_bundle_id,
            tuple((c.class_id, c.n_images, c.n_with_detections, c.fingerprint) for c in snap.captures.sets)
            if snap.captures is not None
            else None,
            tuple((b.bundle_id, b.status) for b in snap.models.bundles) if snap.models is not None else None,
            state.station_config.teach.images_total,
            self.capturesPending,
        )
        if key != self._snap_key:
            self._snap_key = key
            self.changed.emit()

    def _candidates(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ready, short, _kept, _untaught = self._sorted_parts()
        return ready, short

    def _sorted_parts(
        self,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        """Group parts for the training tab.

        `ready`/`short`: new and re-taught parts; `kept`: other parts with complete captures;
        `untaught`: catalog parts without any capture, only counted.
        """
        state = self._station.state
        trained = state.trained_classes
        needed = state.station_config.teach.images_total
        ready: list[dict[str, Any]] = []
        short: list[dict[str, Any]] = []
        kept: list[dict[str, Any]] = []
        untaught: list[dict[str, Any]] = []
        for part in self._repo.list_parts():
            found = state.capture_set(part.class_number)
            images = found.n_images if found is not None else part.images
            complete = images >= needed and (found is None or found.n_with_detections >= 1)
            new = serialize.trained_of(part, trained) is False
            retaught = state.retrain_pending(part)
            item = {
                "kind": "new" if new else "images changed" if retaught else "kept",
                "id": part.class_number,
                "part_number": part.part_number,
                "description": part.description,
                "images": images,
                "needed": needed,
                "noDetections": found is not None and found.n_images > 0 and found.n_with_detections == 0,
            }
            if new and not retaught and images == 0:
                untaught.append(item)
            elif new or retaught:
                (ready if complete else short).append(item)
            elif found is not None and complete:
                kept.append(item)
        return ready, short, kept, untaught

    def _current(self) -> JobState | None:
        if self._jobs is None:
            return None
        if self._jobs.current is not None:
            return self._jobs.current
        return self._jobs.recent[0] if self._jobs.recent else None

    @Property(bool, notify=changed)
    def online(self) -> bool:
        return self._online

    @Property(str, notify=changed)
    def offlineText(self) -> str:
        return self._offline_text

    @Property(list, notify=changed)
    def partsReady(self) -> list:
        return self._candidates()[0]

    @Property(list, notify=changed)
    def partsShort(self) -> list:
        return self._candidates()[1]

    @Property(list, notify=changed)
    def partsKept(self) -> list:
        """Taught earlier, trained again with every job (their captures stay the input)."""
        return self._sorted_parts()[2]

    @Property(int, notify=changed)
    def untaughtCount(self) -> int:
        """New parts without a single capture: excluded from training without a warning."""
        return len(self._sorted_parts()[3])

    @Property(bool, notify=changed)
    def running(self) -> bool:
        job = self._jobs.current if self._jobs else None
        return job is not None and job.status in ("queued", "running")

    @Property(bool, notify=changed)
    def canStart(self) -> bool:
        return (
            self._online
            and not self.running
            and not self._busy
            and not self.capturesPending
            and bool(self._candidates()[0])
        )

    @Property(bool, notify=changed)
    def capturesPending(self) -> bool:
        return self._repo.has_pending_captures(self._station.client.base_url)

    @Property(dict, notify=changed)
    def job(self) -> dict:
        job = self._current()
        if job is None:
            return {}
        out = job_to_dict(job)
        report = self._reports.get(job.candidate_bundle_id or "", {})
        out["degradedCount"] = report.get("degradedCount", 0)
        out["degradedNames"] = report.get("degradedNames", [])
        if out["degradedCount"]:
            # Shown once, as badge and names; production-training words these warnings
            # "… recognized worse: …" (`class_report.warnings`).
            out["warnings"] = [w for w in out["warnings"] if "recognized worse" not in w]
        out["candidateOpen"] = self._candidate_open(job.candidate_bundle_id)
        return out

    def _candidate_open(self, bundle_id: str | None) -> bool:
        """Still a candidate: not activated or retired since. A bundle the cached model list
        does not show yet (just built) counts as open."""
        if not bundle_id:
            return False
        models = self._station.state.snapshot.models
        found = next((b for b in models.bundles if b.bundle_id == bundle_id), None) if models else None
        return found is None or found.status == "candidate"

    @Property(list, notify=changed)
    def recent(self) -> list:
        return [job_to_dict(j) for j in (self._jobs.recent if self._jobs else [])[:10]]

    @Property(str, notify=changed)
    def message(self) -> str:
        return self._message

    @Property(bool, notify=changed)
    def busy(self) -> bool:
        return self._busy

    # compatibility with the overview tab
    @Property(bool, notify=changed)
    def pending(self) -> bool:
        return bool(self._candidates()[0] or self._candidates()[1])

    @Slot(bool)
    def setActive(self, active: bool) -> None:
        self._timer.setInterval(self._fast if active else self._slow)
        if active:
            self.poll()

    @Slot()
    def poll(self) -> None:
        if self._polling:
            return
        self._polling = True
        client = self._station.client

        known = set(self._reports)

        def work() -> tuple[JobsOut, dict[str, dict[str, Any]]]:
            jobs = client.training_jobs()
            job = jobs.current or (jobs.recent[0] if jobs.recent else None)
            reports: dict[str, dict[str, Any]] = {}
            if job is not None:
                cand = job.candidate_bundle_id
                if job.status == "succeeded" and cand and cand not in known:
                    try:
                        bundle = next((b for b in client.models().bundles if b.bundle_id == cand), None)
                    except StationError:
                        bundle = None
                    if bundle is not None:
                        reports[cand] = parse_class_report((bundle.metrics or {}).get("class_report")) or {}
            return jobs, reports

        def done(result: tuple[JobsOut, dict[str, dict[str, Any]]]) -> None:
            self._polling = False
            self._jobs, reports = result
            self._reports.update(reports)
            self._online, self._offline_text = True, ""
            self.changed.emit()

        def failed(exc: BaseException) -> None:
            self._polling = False
            self._online = False
            # A complete sentence: the training tab and the overview show it as is.
            if isinstance(exc, ApiError) and exc.error_code == "training_unreachable":
                self._offline_text = "Training service offline"
            elif isinstance(exc, ApiError) and exc.error_code == "training_error":
                # Answers, but fails (5xx): the details belong in the log, not on the station.
                text = "Training service reports an error – please inform the supervisor."
                if self._offline_text != text:
                    log.warning("Training service: %s", describe_error(exc))
                self._offline_text = text
            else:
                self._offline_text = f"Training service offline: {describe_error(exc)}"
            self.changed.emit()

        run_task(work, done, failed)

    def _call(self, work: Any, ok_text: str, *, unsure_text: str = "") -> None:
        self._busy = True
        self._message = ""
        self.changed.emit()

        def done(_: Any) -> None:
            self._busy = False
            self._message = ok_text
            self.changed.emit()
            self.poll()

        def failed(exc: BaseException) -> None:
            self._busy = False
            if isinstance(exc, ApiError) and exc.error_code == "busy":
                self._message = "Rejected: another job is still running – cancel it or wait for it to finish."
            elif isinstance(exc, ApiError) and exc.error_code == "not_resumable":
                self._message = "Rejected: a canceled job cannot be resumed – start a new one."
            elif isinstance(exc, ApiError) and exc.status == 409:
                self._message = f"Rejected: {exc.detail}"
            elif unsure_text and _no_answer(exc):
                # The request may have arrived; the job list shows whether it did.
                self._message = unsure_text
                self.poll()
            else:
                self._message = describe_error(exc)
            self.changed.emit()

        run_task(work, done, failed)

    @Slot()
    def start(self) -> None:
        ready, _short, kept, _untaught = self._sorted_parts()
        if not ready or not self.canStart:
            return
        body = JobCreate(
            job_id=uuid.uuid4().hex,
            new_classes=[
                ClassEntry(class_id=p["id"], part_number=p["part_number"], description=p["description"])
                for p in (*ready, *kept)
            ],
            base_bundle=None,
        )
        log.info("Training for classes %s", [c.class_id for c in body.new_classes])
        self._call(
            lambda: self._station.client.create_job(body),
            "Training started.",
            unsure_text="The workstation did not respond. Training may have started. "
            "Check the job list before starting it again.",
        )

    @Slot()
    def cancel(self) -> None:
        job = self._current()
        if job is not None:
            # The answer comes within seconds, the stages may take a little longer to stop.
            self._call(lambda: self._station.client.cancel_job(job.job_id), "Cancellation requested.")

    @Slot()
    def resume(self) -> None:
        job = self._current()
        if job is not None:
            self._call(lambda: self._station.client.resume_job(job.job_id), "Training is resuming.")


def _no_answer(exc: BaseException) -> bool:
    """The request was sent but no answer came back (timeout on the GUI or the proxy side)."""
    if isinstance(exc, ApiError):
        return exc.error_code == "training_unreachable" and "did not answer in time" in exc.detail
    return isinstance(exc, TransportError)
