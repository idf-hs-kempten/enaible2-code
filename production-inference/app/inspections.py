"""Inspections: open sessions, their shots, and reading the data log."""

from __future__ import annotations

import functools
import logging
import sqlite3
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
from typing import Any

from PIL import Image

from app.errors import TRAINING_DETAIL, ApiError, short_error
from app.model_host import ModelHost, take_snapshot
from enaible2_core.bag.pool import OrderTooLargeError
from enaible2_core.station.api import (
    TRAINING_RUNNING,
    InspectionCreate,
    InspectionCreated,
    InspectionSummary,
    ShotKind,
    ShotResult,
)
from inference.datalog import DataLog, DataLogNotReady, summary_of
from inference.images import ImageDecodeError, decode_upload, jpeg_for_storage
from inference.session import InspectionSession
from inference.settings import ServiceSettings
from inference.station_config import ConfigStore
from inference.watchdog import Watchdog

logger = logging.getLogger("enaible.inspections")


class Inspections:
    def __init__(
        self,
        settings: ServiceSettings,
        config: ConfigStore,
        host: ModelHost,
        datalog: DataLog,
        watchdog: Watchdog,
    ) -> None:
        self.settings = settings
        self.config = config
        self.host = host
        self.datalog = datalog
        self.watchdog = watchdog
        self.sessions_lock = threading.Lock()
        self.sessions: dict[str, InspectionSession] = {}
        self.created: dict[str, InspectionCreated] = {}
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="shot")

    def close(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)

    def create(self, inspection_id: str, body: InspectionCreate) -> InspectionCreated:
        if body.inspection_id != inspection_id:
            raise ApiError(422, "id_mismatch", f"path id {inspection_id} != body id {body.inspection_id}")
        if not self.datalog.started.is_set():
            raise ApiError(503, "not_ready", "the data log is being checked at start", retryable=True)
        self.host.refuse_while_training(TRAINING_DETAIL)
        with self.sessions_lock:
            existing = self.sessions.get(inspection_id)
            if existing is not None:
                if existing.request.model_dump() == body.model_dump():
                    existing.touch()
                    return self.created[inspection_id]
                raise ApiError(
                    409, "inspection_conflict", f"inspection {inspection_id} exists with another body"
                )
        loaded = self.host.require()
        snapshot = take_snapshot(loaded.bundle, loaded.policy, self.config.current)
        max_shots = body.max_shots or self.config.current.inspection.max_shots
        session = InspectionSession(body, snapshot, max_shots=max_shots)
        if not session.unknown_classes:
            try:
                session.check_order()
            except OrderTooLargeError as error:
                raise ApiError(422, "order_too_large", str(error)) from error
        created = InspectionCreated(
            inspection_id=inspection_id,
            bundle_id=snapshot.bundle_id,
            max_shots=max_shots,
            unknown_classes=session.unknown_classes,
        )
        with self.sessions_lock:
            raced = self.sessions.get(inspection_id)
            if raced is not None:
                if raced.request.model_dump() == body.model_dump():
                    return self.created[inspection_id]
                raise ApiError(
                    409, "inspection_conflict", f"inspection {inspection_id} exists with another body"
                )
            outcome = self.datalog.start(session)
            if outcome == "closed":
                raise ApiError(
                    409, "inspection_closed", f"inspection {inspection_id} was already decided; use a new id"
                )
            self.sessions[inspection_id] = session
            self.created[inspection_id] = created
            older = [s for key, s in self.sessions.items() if key != inspection_id and not s.closed]
        self._supersede(older, inspection_id)
        if session.unknown_classes:
            logger.warning(
                "inspection %s names classes %s the model %s does not know",
                inspection_id,
                session.unknown_classes,
                snapshot.bundle_id,
            )
        return created

    def _supersede(self, older: list[InspectionSession], newer: str) -> None:
        """Close every older open inspection as `aborted`/`superseded`.

        The GUI inspects one bag at a time, so an older open inspection is never continued. The
        session stays known until it expires, so a late shot gets `409 decided` instead of `404`.
        """
        for session in older:
            if self._abort_open(session, "superseded"):
                logger.warning("inspection %s aborted: superseded by %s", session.inspection_id, newer)

    def _session(self, inspection_id: str) -> InspectionSession:
        with self.sessions_lock:
            session = self.sessions.get(inspection_id)
        if session is None:
            raise ApiError(
                404,
                "unknown_inspection",
                f"inspection {inspection_id} is not known to this process (restarted?); start it again",
            )
        session.touch()
        return session

    def put_shot(
        self, inspection_id: str, shot_index: int, kind: ShotKind, data: bytes, *, detections: bool
    ) -> ShotResult:
        session = self._session(inspection_id)
        deadline = time.monotonic() + self.settings.shot_deadline_s
        with session.lock:
            if shot_index < len(session.results):
                return _strip(session.results[shot_index], detections)
            if session.closed and session.final_reason == "training":
                # The GUI shows "training running" for this code, not a fault.
                raise ApiError(409, TRAINING_RUNNING, "inspection aborted: training took the GPU")
            if session.closed:
                what = "aborted" if session.final_state in ("aborted", "fault") else "decided"
                raise ApiError(409, "decided", f"inspection is {what} ({session.final_state}); no more shots")
            if shot_index != session.next_index:
                raise ApiError(
                    409, "out_of_order", f"expected shot_index {session.next_index}, got {shot_index}"
                )
            if session.unknown_classes:
                raise ApiError(
                    409, "unknown_classes", f"the model does not know classes {session.unknown_classes}"
                )
            future = session.pending.get(shot_index)
            if future is None:
                try:
                    image = decode_upload(data)
                except ImageDecodeError as error:
                    raise ApiError(400, "invalid_image", str(error)) from error
                future = self.executor.submit(
                    self._process_shot, session, shot_index, kind, image, data, deadline
                )
                session.pending[shot_index] = future
                future.add_done_callback(functools.partial(_drop_pending, session, shot_index))
        remaining = max(0.1, deadline - time.monotonic())
        try:
            result = future.result(timeout=remaining)
        except FutureTimeout as error:
            raise ApiError(
                503,
                "timeout",
                f"shot {shot_index} not finished within the deadline; repeat the request",
                retryable=True,
            ) from error
        return _strip(result, detections)

    def _process_shot(
        self,
        session: InspectionSession,
        index: int,
        kind: ShotKind,
        image: Image.Image,
        data: bytes,
        deadline: float,
    ) -> ShotResult:
        try:
            if not self.host.gpu_lock.acquire(timeout=max(0.1, deadline - time.monotonic())):
                raise ApiError(503, "timeout", "the GPU is busy; repeat the request", retryable=True)
            try:
                loaded = self.host.loaded
                if loaded is None:
                    self.host.refuse_while_training(TRAINING_DETAIL)
                    raise ApiError(503, "not_ready", "no model loaded", retryable=True)
                if loaded.bundle.bundle_id != session.snapshot.bundle_id:
                    raise ApiError(
                        409,
                        "bundle_changed",
                        f"the model changed to {loaded.bundle.bundle_id} during the inspection; start it again",
                    )
                with self.watchdog.busy("shot", self.settings.stall_shot_s):
                    analysis = loaded.pipeline.analyse(image, temperature=session.snapshot.policy.temperature)
            finally:
                self.host.gpu_lock.release()
            jpeg = jpeg_for_storage(data, image, 95)
            with session.lock:
                if session.closed:
                    raise ApiError(409, "decided", f"inspection is {session.final_state}; no more shots")
                result, record = session.add_shot(index, kind, analysis)
                session.images[index] = jpeg
            self.datalog.shot(record)
            if session.closed:
                stored = self.datalog.finish(session, self.config.current.log)
                if stored:
                    result = result.model_copy(update={"image_stored": True})
                    with session.lock:
                        session.results[index] = result
            logger.info(
                "inspection %s shot %d (%s): n=%d count_ok=%s Q=%s → %s%s [%s]",
                session.inspection_id,
                index,
                kind,
                result.n_detections,
                result.count_ok,
                "-" if result.confidence is None else f"{result.confidence:.4f}",
                result.decision,
                f" ({result.reason})" if result.reason else "",
                " ".join(f"{k}={v:.0f}" for k, v in result.timings_ms.items()),
            )
            return result
        except ApiError:
            raise
        except Exception as error:
            logger.exception("shot %d of %s failed", index, session.inspection_id)
            self.datalog.note_error(session.inspection_id, f"shot {index}: {short_error(error)}")
            raise ApiError(
                503, "pipeline_error", f"shot {index} failed: {short_error(error)}", retryable=True
            ) from error

    def abort(self, inspection_id: str, reason: str, fault: bool) -> dict[str, Any]:
        session = self._session(inspection_id)
        with session.lock:
            if session.closed:
                return {"inspection_id": inspection_id, "decision": session.final_state, "changed": False}
            session.final_state = "fault" if fault else "aborted"
            session.final_reason = reason or ("fault" if fault else "aborted")
        self.datalog.finish(session, self.config.current.log)
        logger.info("inspection %s %s: %s", inspection_id, session.final_state, reason)
        return {"inspection_id": inspection_id, "decision": session.final_state, "changed": True}

    def expire(self, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        expired: list[InspectionSession] = []
        with self.sessions_lock:
            for key, session in list(self.sessions.items()):
                if now - session.touched > self.settings.session_ttl_s:
                    expired.append(session)
                    del self.sessions[key]
                    self.created.pop(key, None)
        for session in expired:
            self._abort_open(session, "expired")
        return len(expired)

    def close_all(self, reason: str) -> int:
        with self.sessions_lock:
            open_sessions = [s for s in self.sessions.values() if not s.closed]
        closed = 0
        for session in open_sessions:
            if self._abort_open(session, reason):
                logger.warning("inspection %s aborted: %s", session.inspection_id, reason)
                closed += 1
        return closed

    def _abort_open(self, session: InspectionSession, reason: str) -> bool:
        """Close the session as `aborted` and log it; `False` if it was closed already."""
        with session.lock:
            if session.closed:
                return False
            session.final_state = "aborted"
            session.final_reason = reason
        self.datalog.finish(session, self.config.current.log)
        return True

    # ------------------------------------------------------------------ reading the data log

    def summaries(self, limit: int, offset: int, decision: str | None) -> list[InspectionSummary]:
        with self._log_read():
            rows = self.datalog.list_rows(limit=limit, offset=offset, decision=decision)
        return [InspectionSummary.model_validate(summary_of(r)) for r in rows]

    def detail(self, inspection_id: str) -> dict[str, Any]:
        with self._log_read():
            detail = self.datalog.detail(inspection_id)
        if detail is None:
            raise ApiError(404, "unknown_inspection", f"inspection {inspection_id} is not in the log")
        # While the session is alive, the deciding ShotResult is attached verbatim: a client
        # that lost the answer to its deciding shot (409 "decided" on the next index) reads
        # the verdict from here instead of turning a decided bag into a fault.
        with self.sessions_lock:
            session = self.sessions.get(inspection_id)
        if session is not None and session.results:
            final = session.results[-1]
            if final.decision != "need_more":
                detail["result"] = final.model_dump(mode="json")
        return detail

    def export_log(
        self, *, since: str | None, until: str | None, since_seq: int | None, images: bool
    ) -> Iterator[bytes]:
        with self._log_read():
            return self.datalog.export_zip(since=since, until=until, since_seq=since_seq, images=images)

    @contextmanager
    def _log_read(self) -> Iterator[None]:
        """Turn data-log read errors into `503 log_unavailable`."""
        try:
            yield
        except DataLogNotReady as error:
            raise ApiError(
                503, "not_ready", "the data log is being checked at start", retryable=True
            ) from error
        except (sqlite3.Error, OSError) as error:
            raise ApiError(
                503, "log_unavailable", f"data log not readable: {short_error(error)}", retryable=True
            ) from error


def _strip(result: ShotResult, detections: bool) -> ShotResult:
    return result if detections else result.model_copy(update={"detections": None})


def _drop_pending(session: InspectionSession, index: int, _future: object = None) -> None:
    with session.lock:
        session.pending.pop(index, None)
