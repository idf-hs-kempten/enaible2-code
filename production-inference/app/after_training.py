"""Try to activate the candidate after training, then shut down if requested."""

from __future__ import annotations

import logging
import time

from app import power
from app.errors import ApiError, short_error
from app.model_host import ModelHost
from app.training_proxy import TrainingProxy, all_jobs
from enaible2_core.station.api import (
    AUTO_ACTIVATION_REASON,
    TRAINING_RUNNING,
    AutoActivationOut,
    JobState,
)
from inference.settings import ServiceSettings

logger = logging.getLogger("enaible.after_training")

FOLLOW_UP_RETRY_S = 10.0
"""Interval between attempts to ask training after a load (`follow_up`)."""


class AfterTraining:
    def __init__(self, settings: ServiceSettings, host: ModelHost, training: TrainingProxy) -> None:
        self.settings = settings
        self.host = host
        self.training = training
        self.pending = False
        self._follow_up_at = 0.0
        self.auto_activation = self._auto_from_history()
        """Outcome of the automatic activation after the latest training job."""

    def schedule(self) -> None:
        """Ask training once the model is loaded; called before every load attempt."""
        self.pending = True
        self._follow_up_at = 0.0

    def follow_up(self) -> None:
        """After a load: activate the newest candidate, then power off if that was requested.

        Retried every `FOLLOW_UP_RETRY_S` while training does not answer.
        """
        if not self.pending or time.monotonic() < self._follow_up_at:
            return
        self._follow_up_at = time.monotonic() + FOLLOW_UP_RETRY_S
        jobs = all_jobs(self.training)
        if jobs is None:
            return
        succeeded = [j for j in jobs if j.status == "succeeded"]
        latest_ok = max(succeeded, key=_seq) if succeeded else None
        if latest_ok is not None and not self._auto_activate(latest_ok):
            return  # busy right now (activation, training): next pass
        if self.host.loaded is not None:
            self._power_after_training(max(jobs, key=_seq) if jobs else None)
        self.pending = False

    def _auto_activate(self, job: JobState) -> bool:
        """Activate the latest successful job's candidate if it has never been active.

        Works like a manual activation (deep check, smoke test, rollback on failure). A failed
        smoke test is logged as an activation too, so a candidate is tried automatically only once.
        Returns `False` to try again later.
        """
        bundle_id = job.candidate_bundle_id
        if not bundle_id:
            return True
        try:
            if bundle_id not in self.host.registry.ids() or self.host.registry.was_active(bundle_id):
                return True
        except OSError as error:
            logger.warning("registry unreadable, automatic activation later: %s", error)
            return False
        logger.warning("training %s: activating candidate %s automatically", job.job_id, bundle_id)
        try:
            self.host.activate(bundle_id, AUTO_ACTIVATION_REASON + job.job_id)
        except ApiError as error:
            if error.error_code in ("busy", TRAINING_RUNNING):
                return False
            self.auto_activation = AutoActivationOut(
                job_id=job.job_id,
                bundle_id=bundle_id,
                outcome="failed",
                detail=_auto_failed(job.job_id, error.detail, kept=self._model_kept()),
            )
            logger.error("automatic activation of %s failed: %s", bundle_id, error.detail)
            return True
        except Exception as error:  # e.g. a read error; the next start tries it again
            self.auto_activation = AutoActivationOut(
                job_id=job.job_id,
                bundle_id=bundle_id,
                outcome="failed",
                detail=_auto_failed(job.job_id, short_error(error), kept=self._model_kept()),
            )
            logger.exception("automatic activation of %s failed", bundle_id)
            return True
        self.auto_activation = self._auto_from_history() or AutoActivationOut(
            job_id=job.job_id, bundle_id=bundle_id, outcome="activated", detail=_auto_done(job.job_id)
        )
        return True

    def _model_kept(self) -> bool:
        """Whether a model is still active after a failed activation."""
        try:
            return self.host.registry.active_id() is not None
        except OSError:
            return False

    def _auto_from_history(self) -> AutoActivationOut | None:
        """The latest automatic activation from `activations.jsonl`."""
        try:
            rows = self.host.registry.history()
        except OSError:
            return None
        for index in range(len(rows) - 1, -1, -1):
            reason = str(rows[index].get("reason") or "")
            request = str(rows[index].get("request") or "")
            if rows[index].get("rejected") and request.startswith(AUTO_ACTIVATION_REASON):
                job_id = request[len(AUTO_ACTIVATION_REASON) :]
                cause = reason.removeprefix("rejected: ")
                detail = _auto_failed(job_id, cause, kept=self._model_kept())
                return AutoActivationOut(
                    job_id=job_id, bundle_id=str(rows[index]["rejected"]), outcome="failed", detail=detail
                )
            if not reason.startswith(AUTO_ACTIVATION_REASON):
                continue
            job_id = reason[len(AUTO_ACTIVATION_REASON) :]
            bundle_id = str(rows[index].get("activated") or "")
            after = rows[index + 1] if index + 1 < len(rows) else {}
            undone = str(after.get("reason") or "")
            if after.get("previous") == bundle_id and undone.startswith("rollback: smoke test failed"):
                cause = undone.removeprefix("rollback: ")
                detail = _auto_failed(job_id, cause, kept=bool(after.get("activated")))
                return AutoActivationOut(job_id=job_id, bundle_id=bundle_id, outcome="failed", detail=detail)
            return AutoActivationOut(
                job_id=job_id, bundle_id=bundle_id, outcome="activated", detail=_auto_done(job_id)
            )
        return None

    def _power_after_training(self, latest: JobState | None) -> None:
        """Power off after training if the GUI host went off meanwhile.

        Only when the job succeeded and its candidate now serves; otherwise the workstation stays on
        and the GUI wakes it on its next start.
        """
        power_dir = self.settings.power_dir
        if not power.jetson_off_pending(power_dir):
            return
        auto = self.auto_activation
        loaded = self.host.loaded
        candidate = latest.candidate_bundle_id if latest is not None else None
        ok = (
            latest is not None
            and latest.status == "succeeded"
            and candidate is not None
            and auto is not None
            and auto.job_id == latest.job_id
            and auto.outcome == "activated"
            and loaded is not None
            and loaded.bundle.bundle_id == candidate
            and self.host.registry.active_id() == candidate
        )
        if not ok:
            logger.warning(
                "the GUI host is off, but job %s ended %s (automatic activation: %s); "
                "the workstation stays on",
                latest.job_id if latest else "-",
                latest.status if latest else "-",
                f"{auto.outcome} ({auto.job_id})" if auto else "none",
            )
            return
        assert latest is not None
        try:
            power.poweroff_after_training(power_dir, latest.job_id)
        except power.PowerUnavailable as error:
            logger.error("powering off after training is not possible: %s", error)


def _seq(job: JobState) -> int:
    return job.seq if job.seq is not None else -1


def _auto_done(job_id: str) -> str:
    return f"New model from training {job_id} activated automatically (smoke test passed)"


def _auto_failed(job_id: str, cause: str, *, kept: bool) -> str:
    after = "the previous model keeps inspecting" if kept else "no model is active yet"
    return f"New model from training {job_id} not activated: {cause}, {after}"
