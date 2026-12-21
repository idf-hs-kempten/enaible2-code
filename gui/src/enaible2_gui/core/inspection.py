"""One inspection of one bag: create the session, capture, upload, decide.

Only a reject decision becomes NOK; everything else that goes wrong is a fault.
Retry and restart rules are described in docs/ARCHITECTURE.md (Inspection).
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from enaible2_core.station.api import BomLine, InspectionCreate, ShotResult
from enaible2_core.station.retry import Backoff, retry

from ..client.api import (
    RETRYABLE,
    ApiError,
    StationClient,
    StationError,
    describe_error,
)
from ..hardware.jpeg import encode_jpeg
from .sequencer import CameraFault, CaptureSequencer, SequencePlan
from .training_lock import is_training_running
from .worker import SerialWorker

log = logging.getLogger(__name__)

SHOT_BACKOFF = Backoff(initial_s=0.5, factor=2.0, max_s=5.0)


@dataclass
class Outcome:
    kind: str  # ok | nok | fault | blocked | cancelled | training
    result: ShotResult | None = None
    detail: str = ""
    unknown_classes: list[int] = field(default_factory=list)
    shots_used: int = 0
    max_shots: int = 0
    restarts: int = 0
    inspection_id: str = ""


@dataclass
class Progress:
    shots_taken: int
    max_shots: int
    phase: str
    restarts: int = 0


class _Restart(Exception):
    pass


class _Fault(Exception):
    pass


class _Training(Exception):
    """``409 training_running`` on a shot: the inspection ends without verdict and without fault."""


TRAINING_DETAIL = "Training in progress. Inspection is paused."


class _Shots:
    """The shots of one inspection and how they ended it.

    The capture thread calls ``on_frame``; a single sender thread uploads in order. Whatever
    ends the inspection stops the sequencer, and later frames are not sent any more.
    """

    def __init__(
        self,
        sequencer: CaptureSequencer,
        *,
        max_shots: int,
        restarts: int,
        send: Callable[[int, str, np.ndarray], ShotResult],
        on_progress: Callable[[Progress], None],
        on_result: Callable[[ShotResult], None],
    ) -> None:
        self._sequencer = sequencer
        self._max_shots = max_shots
        self._restarts = restarts
        self._upload = send
        self._on_progress = on_progress
        self._on_result = on_result
        self._lock = threading.Lock()
        self.taken = 0
        self.answered = 0
        self.last: ShotResult | None = None
        self.final: ShotResult | None = None
        self.restart = ""
        self.training = ""
        self.error = ""
        self.sender = SerialWorker(name="shot-sender")
        self.sender.start()

    def progress(self, phase: str) -> None:
        self._on_progress(Progress(self.taken, self._max_shots, phase, self._restarts))

    def on_frame(self, index: int, kind: str, rgb: np.ndarray) -> None:
        self.taken = index + 1
        self.progress(kind)
        self.sender.submit(lambda: self._send(index, kind, rgb))

    def _send(self, index: int, kind: str, rgb: np.ndarray) -> None:
        with self._lock:
            if self.final or self.restart or self.training or self.error:
                return
        try:
            result = self._upload(index, kind, rgb)
        except Exception as exc:
            with self._lock:
                self._note(exc, index)
            self._sequencer.stop()
            return
        decided = result.decision in ("accept", "reject")
        with self._lock:
            self.answered += 1
            self.last = result
            if decided:
                self.final = result
        self._on_result(result)
        if decided:
            self._sequencer.stop()  # early stop: no more shaking
        elif kind == "still":
            self._sequencer.proceed()
        self.progress("answer")

    def _note(self, exc: Exception, index: int) -> None:
        if isinstance(exc, _Restart):
            self.restart = str(exc)
        elif isinstance(exc, _Training):
            self.training = str(exc)
        elif isinstance(exc, _Fault):
            self.error = str(exc)
        elif isinstance(exc, StationError):
            self.error = describe_error(exc)
        else:
            log.error("Cannot send image %d", index, exc_info=exc)
            self.error = f"{type(exc).__name__}: {exc}"

    def outcome(self, camera_error: str, *, cancelled: bool) -> Outcome:
        """A verdict counts even if something failed or was cancelled after it."""
        if self.final is not None:
            return Outcome(
                "ok" if self.final.decision == "accept" else "nok",
                result=self.final,
                shots_used=self.final.shots_used,
                max_shots=self.final.max_shots,
            )
        ended = Outcome("fault", shots_used=self.answered, max_shots=self._max_shots)
        if cancelled:
            ended.kind = "cancelled"
        elif self.training:
            ended.kind = "training"
            ended.detail = TRAINING_DETAIL
        elif camera_error or self.error:
            ended.detail = camera_error or self.error
        else:
            ended.result = self.last
            ended.detail = f"No decision after {self.answered} of {self._max_shots} images"
        return ended


class InspectionRunner:
    def __init__(
        self,
        client: StationClient,
        sequencer_factory: Callable[[], CaptureSequencer],
        *,
        bag_id: str,
        bom: list[BomLine],
        plan: SequencePlan,
        jpeg_quality: int = 95,
        max_shots: int | None = None,
        max_restarts: int = 2,
        create_deadline_s: float = 20.0,
        shot_deadline_s: float = 20.0,
        shot_timeout_s: float = 10.0,
        on_progress: Callable[[Progress], None] | None = None,
        on_result: Callable[[ShotResult], None] | None = None,
        backoff: Backoff = SHOT_BACKOFF,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._client = client
        self._sequencer_factory = sequencer_factory
        self.bag_id = bag_id
        self.bom = bom
        self.plan = plan
        self._quality = jpeg_quality
        self._max_shots = max_shots
        self._max_restarts = max_restarts
        self._create_deadline = create_deadline_s
        self._shot_deadline = shot_deadline_s
        self._shot_timeout = shot_timeout_s
        self._on_progress = on_progress or (lambda p: None)
        self._on_result = on_result or (lambda r: None)
        self._backoff = backoff
        self._cancel = threading.Event()
        self._sleep: Callable[[float], object] = sleep or self._cancel.wait
        self._sequencer: CaptureSequencer | None = None
        self.inspection_id = ""

    def cancel(self) -> None:
        self._cancel.set()
        seq = self._sequencer
        if seq is not None:
            seq.cancel()

    def run(self) -> Outcome:
        restarts = 0
        while True:
            try:
                outcome = self._attempt(restarts)
            except _Restart as exc:
                restarts += 1
                if restarts > self._max_restarts:
                    return Outcome(
                        "fault",
                        detail=f"Inference service lost the inspection {restarts}× ({exc})",
                        restarts=restarts,
                        inspection_id=self.inspection_id,
                    )
                log.warning("Restarting inspection (%s), attempt %d", exc, restarts + 1)
                continue
            outcome.restarts = restarts
            if outcome.kind == "fault" and self.inspection_id:
                self._abort(f"fault: {outcome.detail}"[:200])
            elif outcome.kind == "cancelled" and self.inspection_id:
                self._abort("cancelled")
            elif outcome.kind == "training" and self.inspection_id:
                self._abort("training_running")
            return outcome

    def _abort(self, reason: str) -> None:
        try:
            self._client.abort_inspection(self.inspection_id, reason)
        except Exception as exc:  # best effort
            log.info("Abort notice not delivered: %s", exc)

    def _pause(self, seconds: float) -> None:
        self._sleep(seconds)

    def _retry(self, call: Callable[[], Any], deadline: float) -> Any:
        return retry(
            call,
            retry_on=RETRYABLE,
            deadline_s=deadline,
            backoff=self._backoff,
            should_stop=self._cancel.is_set,
            sleep=self._pause,
            on_retry=lambda n, e, d: log.info("Retry %d in %.1f s: %s", n, d, e),
        )

    def _attempt(self, restarts: int) -> Outcome:
        self.inspection_id = iid = uuid.uuid4().hex
        body = InspectionCreate(
            inspection_id=iid, bag_id=self.bag_id, bom=self.bom, max_shots=self._max_shots
        )
        try:
            created = self._retry(lambda: self._client.create_inspection(body), self._create_deadline)
        except StationError as exc:
            if self._cancel.is_set():
                return Outcome("cancelled")
            self.inspection_id = ""
            if is_training_running(exc):
                return Outcome("training", detail=TRAINING_DETAIL)
            return Outcome("fault", detail=describe_error(exc))
        if created.unknown_classes:
            self.inspection_id = ""
            return Outcome(
                "blocked",
                unknown_classes=list(created.unknown_classes),
                detail="The current model cannot inspect this bag",
                max_shots=created.max_shots,
            )
        plan = replace(self.plan, max_shots=created.max_shots)
        sequencer = self._sequencer_factory()
        shots = _Shots(
            sequencer,
            max_shots=plan.total_shots,
            restarts=restarts,
            send=lambda index, kind, rgb: self._send_shot(iid, index, kind, encode_jpeg(rgb, self._quality)),
            on_progress=self._on_progress,
            on_result=self._on_result,
        )
        self._sequencer = sequencer
        if self._cancel.is_set():
            sequencer.cancel()
        camera_error = self._capture(sequencer, plan, shots)
        if shots.restart:
            raise _Restart(shots.restart)
        outcome = shots.outcome(camera_error, cancelled=self._cancel.is_set())
        outcome.inspection_id = iid
        return outcome

    def _capture(self, sequencer: CaptureSequencer, plan: SequencePlan, shots: _Shots) -> str:
        """Take and upload the shots. Returns what went wrong with the camera, or ``""``."""
        camera_error = ""
        try:
            sequencer.run(
                plan,
                shots.on_frame,
                on_phase=shots.progress,
                await_answer_s=self._shot_deadline + self._shot_timeout,
            )
        except CameraFault as exc:
            camera_error = f"Camera: {exc}"
        except Exception as exc:
            log.exception("Capture sequence failed")
            camera_error = f"Capture: {type(exc).__name__}: {exc}"
        finally:
            self._sequencer = None
        if not camera_error or shots.taken:
            # Wait for the answers of every frame already taken.
            shots.sender.drain(self._shot_deadline * max(1, shots.taken) + 5)
        shots.sender.stop()
        return camera_error

    def _send_shot(self, iid: str, index: int, kind: str, jpeg: bytes) -> ShotResult:
        try:
            result: ShotResult = self._retry(
                lambda: self._client.put_shot(iid, index, kind, jpeg, read_timeout_s=self._shot_timeout),
                self._shot_deadline,
            )
            return result
        except ApiError as exc:
            if exc.error_code in ("unknown_inspection", "out_of_order", "bundle_changed") or (
                exc.status == 404 and exc.error_code.startswith("http_")
            ):
                raise _Restart(exc.error_code) from exc
            if is_training_running(exc):
                raise _Training(exc.detail) from exc
            if exc.error_code == "decided":
                decided = self._fetch_decision(iid)
                if decided is not None:
                    return decided
                raise _Fault(
                    "Inference service reports 'already decided' but the result is unavailable"
                ) from exc
            raise

    def _fetch_decision(self, iid: str) -> ShotResult | None:
        try:
            doc = self._retry(lambda: self._client.get_inspection(iid), 10.0)
        except StationError:
            return None
        result = doc.get("result")
        if isinstance(result, dict):
            try:
                return ShotResult.model_validate(result)
            except Exception:
                log.warning("Decision in the inspection record unreadable", exc_info=True)
        shots = doc.get("shots") or []
        for raw in reversed(shots):
            try:
                shot = ShotResult.model_validate(raw)
            except Exception:
                continue
            if shot.decision in ("accept", "reject"):
                return shot
        return None


def bom_for(parts: list[tuple[int, int]]) -> list[BomLine]:
    """Merge (class_id, qty) pairs into one BOM line per class."""
    merged: dict[int, int] = {}
    for class_id, qty in parts:
        if qty > 0:
            merged[class_id] = merged.get(class_id, 0) + qty
    return [BomLine(class_id=c, qty=q) for c, q in sorted(merged.items())]
