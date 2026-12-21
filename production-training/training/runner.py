"""Runs one job at a time, stage by stage, and resumes interrupted jobs.

See docs/ARCHITECTURE.md for the job lifecycle, GPU locking and the remaining-time estimate.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from enaible2_core.bundle import Bundle, BundleError, ClassEntry, Registry
from enaible2_core.bundle.io import atomic_write_text
from enaible2_core.bundle.manifest import CLASSES
from enaible2_core.station import gpu as gpu_locks
from enaible2_core.station.api import JobCreate
from enaible2_core.station.clock import BootCounter, Stamp
from training import captures, cleanup, commands, events, gpu, procs, stages
from training.models import JobStateOut, StageStateOut
from training.settings import Settings, TrainingConfig, load_station_config
from training.spec import (
    SCHEMA_VERSION,
    STAGE_ORDER,
    SUPERCLASSES,
    BaseBundleRef,
    CorpusParams,
    JobSpec,
    Layout,
    PoolTargets,
    Sam3Spec,
    read_json,
    seed_for,
)
from training.store import BusyError, JobStore, now

logger = logging.getLogger(__name__)

STALL_AUTO_RESUMES = 1
LIVE_S = 60.0
LIVE_CHECK_S = 15.0
LIVE_EXIT_CHECKS = 2
"""Consecutive failed liveness checks after which the service exits (code 70), so the
`restart: always` policy restarts it; Docker alone does not restart an unhealthy container."""
TERMINAL = frozenset({"succeeded", "failed", "cancelled"})
ACTIVE = frozenset({"queued", "running"})
GPU_WAIT_DETAIL = "waiting for the inspection to release the GPU"
GPU_POLL_S = 0.5

RECENT_MEASUREMENTS = 5  # per part; the slowest plausible one counts
OVERRUN_SHARE = 0.1  # remaining time of an overrunning stage, as a share of the elapsed time
EARLIER_STEP_S = 15 * 60.0  # the shown end moves earlier only in steps of at least this


def overrun(estimate: float, elapsed: float) -> float:
    """Remaining time of a stage. Past 90 % of the estimate it grows with the elapsed time."""
    return max(estimate - elapsed, OVERRUN_SHARE * max(elapsed, estimate))


def _hours(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min"


# Stages whose directory survives a restart: training continues from checkpoints/last.ckpt.
UNIT_RESUMABLE = frozenset({"train"})


class JobError(Exception):
    """A rejected request, with the API error code."""

    def __init__(self, code: str, detail: str, *, status: int = 409, retryable: bool = False) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.status = status
        self.retryable = retryable


class _Interrupt(Exception):
    def __init__(self, status: str, message: str, *, stalled: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.stalled = stalled


class _GpuLease:
    """File descriptors of training.lock and inference.lock held for a job."""

    def __init__(self) -> None:
        self.training: int | None = None
        self.inference: int | None = None

    @property
    def held(self) -> bool:
        return self.training is not None and self.inference is not None

    @property
    def fds(self) -> tuple[int, ...]:
        return tuple(fd for fd in (self.training, self.inference) if fd is not None)

    def release(self) -> None:
        # The lock ends with the last stage process that inherited the descriptor.
        gpu_locks.release(self.inference)
        gpu_locks.release(self.training)
        self.inference = self.training = None


def superclass_point(bundle: Bundle) -> dict[str, dict[str, float]]:
    return {
        name: {"conf": point.conf, "nms": point.nms} for name, point in bundle.sam3.operating_point.items()
    }


class Runner:
    def __init__(
        self,
        settings: Settings,
        store: JobStore,
        *,
        clock: Callable[[], float] = time.monotonic,
        gpu_name: Callable[[], str | None] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.clock = clock
        self._gpu_name = gpu_name or (lambda: next((g.name for g in gpu.query(settings.cuda_devices)), None))
        self._reference: bool | None = None  # cached: runs on the GPU the defaults come from
        self._shown_end: dict[str, float] = {}
        self._started_estimate: tuple[str, float, float] | None = None  # (job, seconds, clock)
        self.registry = Registry(settings.models_dir)
        self._wake = threading.Event()
        self._cancel = threading.Event()
        self._stopping = threading.Event()
        self._state_lock = threading.RLock()
        self._create_lock = threading.Lock()  # create() and removal of orphaned job dirs
        self._thread: threading.Thread | None = None
        self._lock_handle: IO[str] | None = None
        self.lock_error: str | None = None
        self._current: str | None = None
        self._stage_started: float | None = None
        self._lease = _GpuLease()
        self._beat_at = time.monotonic()
        self.boot = BootCounter(settings.work_dir / "boot.json")

    # -- life cycle -------------------------------------------------------------------

    def start(self) -> None:
        self.settings.state_dir.mkdir(parents=True, exist_ok=True)
        # Target of the outputs link in the stage root (see Dockerfile).
        self.settings.stage_outputs_dir.mkdir(parents=True, exist_ok=True)
        handle = self.settings.runner_lock.open("a+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            self.lock_error = f"{self.settings.runner_lock} is held by another process"
            logger.error("%s; this service runs no jobs", self.lock_error)
            return
        self._lock_handle = handle
        self.recover()
        self._tidy_work_dir()
        self._thread = threading.Thread(target=self._loop, name="ptrain-runner", daemon=True)
        self._thread.start()
        self._wake.set()

    def stop(self, timeout: float = 60.0) -> None:
        self._stopping.set()
        self._cancel.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._lease.release()
        if self._lock_handle is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
            self._lock_handle.close()
            self._lock_handle = None

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def beat(self) -> None:
        # Always the real monotonic clock, not the injected one.
        self._beat_at = time.monotonic()

    def heartbeat_age(self) -> float:
        return time.monotonic() - self._beat_at

    def live_problem(self) -> str | None:
        """Why the runner is not alive, or None. Used by /health/live."""
        if self.lock_error:
            return self.lock_error
        if not self.alive:
            return "runner thread is not running"
        age = self.heartbeat_age()
        if age > LIVE_S:
            return f"runner without heartbeat for {age:.0f} s"
        return None

    def start_liveness_watch(
        self, *, interval_s: float = LIVE_CHECK_S, exit: Callable[[int], Any] = os._exit
    ) -> None:
        """Exit the process when the runner stays dead or silent (see `LIVE_EXIT_CHECKS`).

        A held runner lock is not a reason: a restart would not change it.
        """

        def watch() -> None:
            failures = 0
            while not self._stopping.wait(interval_s):
                problem = None if self.lock_error else self.live_problem()
                failures = failures + 1 if problem else 0
                if failures >= LIVE_EXIT_CHECKS:
                    logger.critical("%s; exiting so the service is restarted", problem)
                    for handler in logging.getLogger().handlers:
                        handler.flush()
                    exit(70)
                    return

        threading.Thread(target=watch, name="ptrain-liveness", daemon=True).start()

    def recover(self) -> None:
        """After a restart: mark the active job interrupted and kill orphaned processes."""
        for job_id, pgid in self.store.orphans():
            if procs.group_alive(pgid):
                logger.warning("killing orphaned process group %s of %s", pgid, job_id)
                procs.kill_group(pgid, grace_s=self.settings.kill_grace_s)
            self.store.set_pgid(job_id, None)
        active = self.store.active()
        if active is not None:
            for stage in active.stages:
                if stage.status == "running":
                    stage.status = "pending"
                    stage.detail = "interrupted; partial results are discarded on resume"
            active.status = "interrupted"
            active.detail = "service restarted while the job was running; resumable"
            self.store.save(active)
            logger.warning("job %s was active at restart: interrupted", active.job_id)

    def _tidy_work_dir(self) -> None:
        """Remove job directories the store does not know and that never ran."""
        try:
            with self._create_lock:
                known = set(self.store.ids_by_age())
                jobs = self.settings.jobs_dir
                for job_dir in sorted(jobs.iterdir()) if jobs.is_dir() else []:
                    if job_dir.name not in known and cleanup.is_orphan(job_dir):
                        logger.warning("removing orphaned job directory %s", job_dir.name)
                        shutil.rmtree(job_dir, ignore_errors=True)
        except OSError as error:
            logger.warning("tidying at start incomplete: %s", error)

    # -- requests ---------------------------------------------------------------------

    def layout(self, job_id: str) -> Layout:
        return Layout(self.settings.jobs_dir / job_id, self.settings.corpus_dir)

    def create(self, request: JobCreate) -> tuple[JobStateOut, bool]:
        with self._create_lock:
            return self._create(request)

    def _open_base(self, request: JobCreate) -> Bundle | None:
        """The requested bundle, else the active one, else None (first model)."""
        base_id = request.base_bundle or self.registry.active_id()
        if not base_id:
            return None
        try:
            return self.registry.open(base_id)
        except BundleError as error:
            raise JobError("no_base_bundle", str(error)) from error

    def _sam3(self, base: Bundle | None, config: TrainingConfig) -> Sam3Spec | None:
        if base is not None:
            return Sam3Spec(
                checkpoint=str(base.sam3_path),
                sha256=base.sam3.sha256,
                tag=base.sam3.tag,
                operating_point=superclass_point(base),
                resolution=base.sam3.resolution,
                registry_path=base.sam3.checkpoint,
            )
        configured = config.sam3.get("checkpoint") or self.settings.sam3_checkpoint
        if not configured:
            if self.settings.fake_stages:
                return None
            raise JobError(
                "no_sam3_checkpoint",
                "no active bundle and no SAM3 checkpoint configured "
                "(training.toml [sam3] checkpoint or PTRAIN_SAM3_CHECKPOINT)",
            )
        return Sam3Spec(
            checkpoint=str(configured),
            operating_point=operating_point(config.sam3.get("operating_point")),
            resolution=int(config.sam3.get("resolution", 1008)),
        )

    def _optional_dir(self, directory: Path, marker: str) -> str | None:
        return str(directory) if (directory / marker).exists() else None

    def _create(self, request: JobCreate) -> tuple[JobStateOut, bool]:
        existing = self.store.get(request.job_id)
        if existing is not None:
            return self.snapshot(existing), False
        if self.lock_error:
            raise JobError("unavailable", self.lock_error, status=503, retryable=True)
        active = self.store.active()
        if active is not None:
            raise JobError("busy", f"job {active.job_id} is already running", retryable=True)
        ids = [entry.class_id for entry in request.new_classes]
        if len(set(ids)) != len(ids):
            raise JobError("invalid", "a class appears twice in new_classes", status=422)

        config, config_error = load_station_config(self.settings.config_file)
        if config_error:
            logger.warning(config_error)
        station = config.station
        base = self._open_base(request)
        sam3 = self._sam3(base, config)
        # Every job trains all classes on the whole corpus, so classes taught earlier
        # come along whenever they have captures.
        requested = set(ids)
        extra = self._kept_classes(requested, base)
        new_classes = (*request.new_classes, *extra)
        ids = [entry.class_id for entry in new_classes]
        known = set(base.classes.class_ids) if base is not None else set()
        modes = {str(c): ("reteach" if c in known else "new") for c in ids}
        images_total = station.teach.images_total
        # Copy first, then check, so the check sees exactly what will be trained on.
        layout = self.layout(request.job_id)
        layout.job_dir.mkdir(parents=True, exist_ok=True)
        try:
            captures.snapshot(self.settings.captures_dir, layout.captures_dir, ids)
        except OSError as error:
            shutil.rmtree(layout.job_dir, ignore_errors=True)
            raise JobError(
                "unavailable", f"captures not copied: {error}", status=503, retryable=True
            ) from error
        problems = []
        for class_id in ids:
            # Carried-along classes were trained before; one usable capture is enough.
            needed = images_total if class_id in requested else 1
            problem = captures.load_class(layout.captures_dir, class_id).problem(needed)
            if problem:
                problems.append(problem)
        if problems:
            shutil.rmtree(layout.job_dir, ignore_errors=True)
            raise JobError("captures_missing", "; ".join(problems))
        superclasses = {
            str(c): name
            for c in ids
            if (name := captures.majority_superclass(layout.captures_dir, c)) is not None
        }

        factory = self._optional_dir(self.settings.factory_sprites_dir, "records.json")
        dropped = self._columns_without_images(base, set(ids), factory)
        anchor = self._anchor()
        order = (
            *(c for c in (base.classes.class_ids if base else ()) if c not in dropped),
            *sorted(c for c in ids if modes[str(c)] == "new"),
        )
        train_scenes = station.corpus.train_scenes(len(order), self._base_class_count(base, len(order)))
        cal_scenes = station.corpus.cal_scenes
        if self.settings.corpus_scenes_override:
            train_scenes, cal_scenes = self.settings.corpus_scenes_override
        corpus_params = CorpusParams(
            train_scenes=train_scenes,
            cal_scenes=cal_scenes,
            half_life=station.corpus.recency_half_life,
            floor=station.corpus.recency_floor,
            margin=station.corpus.plan_margin,
            budget=station.corpus.sam3_budget_scenes,
            rerun_gap=station.corpus.rerun_min_deficit,
            rerun_min=station.corpus.rerun_min_scenes,
            rebuild_share=station.corpus.rebuild_share,
        )
        spec = JobSpec(
            job_id=request.job_id,
            created_at=now(),
            new_classes=tuple(new_classes),
            base=bundle_ref(base) if base is not None else None,
            seed=seed_for(request.job_id),
            corpus=corpus_params,
            epochs=station.training.anchor_epochs if anchor is not None else station.training.epochs,
            anchor=bundle_ref(anchor) if anchor is not None else None,
            ema_decay=station.training.ema_decay,
            sam3=sam3,
            dropped_columns=dropped,
            images_total=images_total,
            warn_class_drop=station.training.warn_class_drop,
            keep_bundles=station.training.keep_bundles,
            sam3_per_device=self.settings.sam3_parallel,
            class_modes=modes,
            superclasses=superclasses,
            pool=PoolTargets(
                w_out=station.pool.w_out,
                accept_target=station.pool.accept_target,
                final_target=station.pool.final_target,
                accept_at=station.pool.accept_at,
                final_at=station.pool.final_at,
            ),
            factory_sprites=factory,
            eval_bags=self._optional_dir(self.settings.eval_bags_dir, "units.jsonl"),
            fake=self.settings.fake_stages,
            code_commit=self.settings.code_commit,
            ptrain_commit=self.settings.ptrain_commit,
            core_commit=self.settings.core_commit,
        )
        spec.save(layout.job_dir)
        write_job_files(spec, layout)
        state = JobStateOut(
            job_id=request.job_id,
            status="queued",
            new_classes=list(new_classes),
            base_bundle=base.bundle_id if base is not None else None,
            stages=[
                StageStateOut(name=name, title=stages.STAGES[name].title, status="pending")
                for name in STAGE_ORDER
            ],
            created_at=spec.created_at,
            metrics={f"reteach/{c}": 1.0 if mode == "reteach" else 0.0 for c, mode in modes.items()},
            detail="; ".join(
                part
                for part in (
                    describe_modes(modes),
                    describe_kept(extra),
                    "no base bundle, first model" if base is None else "",
                    f"columns without images are dropped: {list(dropped)}" if dropped else "",
                    describe_anchor(anchor),
                    config_error,
                )
                if part
            ),
        )
        try:
            state, created = self.store.create(request, state, stamp=self._stamp())
        except BusyError as error:
            shutil.rmtree(layout.job_dir, ignore_errors=True)
            raise JobError("busy", str(error), retryable=True) from error
        self._wake.set()
        return self.snapshot(state), created

    def _columns_without_images(
        self, base: Bundle | None, with_captures: set[int], factory: str | None
    ) -> tuple[int, ...]:
        """Base bundle columns with neither factory sprites nor captures."""
        if base is None or (factory is None and self.settings.fake_stages):
            return ()
        shipped: set[int] = set()
        if factory:
            with contextlib.suppress(OSError, ValueError):
                listed = json.loads((Path(factory) / "records.json").read_text(encoding="utf-8"))
                shipped = {int(r.get("class_id", -1)) for r in listed if isinstance(r, dict)}
        dropped = tuple(c for c in base.classes.class_ids if c not in shipped and c not in with_captures)
        if dropped:
            logger.warning("columns without images are dropped from the candidate: %s", list(dropped))
        return dropped

    def _anchor(self) -> Bundle | None:
        factory = self.registry.factory_id()
        if not factory:
            return None
        try:
            return self.registry.open(factory)
        except (BundleError, OSError) as error:
            logger.warning("factory bundle %s unreadable (%s): training from ImageNet", factory, error)
            return None

    def _base_class_count(self, base: Bundle | None, columns: int) -> int:
        """Class count the corpus size is scaled from: factory bundle, base bundle or job."""
        factory = self.registry.factory_id()
        if factory:
            with contextlib.suppress(BundleError, OSError):
                return len(self.registry.open(factory).classes.class_ids)
        return len(base.classes.class_ids) if base is not None else columns

    def _kept_classes(self, requested: set[int], base: Bundle | None) -> list[ClassEntry]:
        """Classes with captures that the request does not name but a registry bundle knows."""
        root = self.settings.captures_dir
        found = sorted(
            int(p.name) for p in (root.iterdir() if root.is_dir() else []) if p.is_dir() and p.name.isdigit()
        )
        names = {entry.class_id: entry for entry in (base.classes.classes if base is not None else ())}
        for bundle_id in reversed(self.registry.ids()):
            listed = read_json(self.registry.bundles / bundle_id / CLASSES).get("classes")
            for raw in listed if isinstance(listed, list) else []:
                with contextlib.suppress(ValueError, TypeError):
                    entry = ClassEntry.model_validate(raw)
                    names.setdefault(entry.class_id, entry)
        kept = []
        for class_id in found:
            if class_id in requested or captures.load_class(root, class_id).n_with_detections == 0:
                continue
            if class_id in names:
                kept.append(names[class_id])
        if kept:
            logger.info("carried along (captures present): %s", [e.class_id for e in kept])
        return kept

    def _stamp(self) -> Stamp | None:
        try:
            return self.boot.stamp()
        except OSError as error:
            logger.warning("boot counter %s unreadable: %s", self.boot.path, error)
            return None

    def get(self, job_id: str) -> JobStateOut | None:
        state = self.store.get(job_id)
        return self.snapshot(state) if state else None

    def cancel(self, job_id: str) -> JobStateOut:
        with self._state_lock:
            state = self.store.get(job_id)
            if state is None:
                raise JobError("unknown_job", f"no job {job_id}", status=404)
            if state.status in {"succeeded", "failed", "cancelled"}:
                return self.snapshot(state)
            if self._current == job_id:
                self._cancel.set()
            else:
                # The runner only starts jobs from "queued", so this cannot be overwritten.
                stopped = self.store.transition(job_id, ACTIVE | {"interrupted"}, _cancelled)
                self._wake.set()
                return self.snapshot(stopped or self.store.get(job_id) or state)
        # Wait briefly; the GUI sees the rest of the stop on its next poll.
        deadline = time.monotonic() + self.settings.cancel_wait_s
        while time.monotonic() < deadline:
            state = self.store.get(job_id)
            if state is not None and state.status != "running":
                return self.snapshot(state)
            time.sleep(0.05)
        state = self.store.get(job_id)
        assert state is not None
        return self.snapshot(state)

    def resume(self, job_id: str) -> JobStateOut:
        state = self.store.get(job_id)
        if state is None:
            raise JobError("unknown_job", f"no job {job_id}", status=404)
        if state.status in {"queued", "running"}:
            return self.snapshot(state)
        if state.status not in {"interrupted", "failed"}:
            raise JobError("not_resumable", f"job {job_id} is {state.status}")
        if self.lock_error:
            raise JobError("unavailable", self.lock_error, status=503, retryable=True)
        problem = self._resume_problem(job_id)
        if problem:
            raise JobError("preflight", problem)

        def requeue(found: JobStateOut) -> None:
            found.status = "queued"
            found.error = None
            found.finished_at = None
            found.detail = "resumed"

        try:
            resumed = self.store.transition(job_id, {"interrupted", "failed"}, requeue)
        except BusyError as error:
            raise JobError("busy", str(error), retryable=True) from error
        if resumed is None:  # cancelled or resumed meanwhile
            current = self.store.get(job_id)
            return self.snapshot(current or state)
        self.store.reset_stall_resumes(job_id)
        self._wake.set()
        return self.snapshot(resumed)

    def _resume_problem(self, job_id: str) -> str | None:
        try:
            spec = JobSpec.load(self.layout(job_id).job_dir)
        except (OSError, ValueError) as error:
            return f"job unreadable: {error}"
        if spec.schema_version < SCHEMA_VERSION:
            before = "different stages" if spec.schema_version < 3 else "a different training pipeline"
            return f"job from an older version ({before}), not resumable; start a new job"
        return None

    def log_text(self, job_id: str, tail: int | None) -> str:
        layout = self.layout(job_id)
        parts = []
        for stage in STAGE_ORDER:
            path = layout.log_file(stage)
            if path.is_file():
                parts.append(path.read_text(encoding="utf-8", errors="replace"))
        text = "".join(parts)
        if tail:
            text = "\n".join(text.splitlines()[-tail:]) + "\n"
        return text

    # -- progress ---------------------------------------------------------------------

    def estimate(self, stage: str, spec: JobSpec | None, job_id: str | None = None) -> float:
        return self._estimate(stage, spec, job_id)[0]

    def _part_estimate(self, part: stages.Part, spec: JobSpec, job_id: str | None) -> tuple[float, bool]:
        """(seconds, measured): the default, or the slowest recent plausible measurement if
        slower. The job's own measurements are left out."""
        units = part.units(spec)
        found = [
            seconds / measured_units
            for seconds, measured_units in self.store.durations(
                part.key, last=RECENT_MEASUREMENTS, exclude_job=job_id
            )
            if part.plausible(seconds, measured_units)
        ]
        default = part.default_s(spec)
        return (max(default, max(found) * units) if found else default), bool(found)

    def _estimate(self, stage: str, spec: JobSpec | None, job_id: str | None = None) -> tuple[float, bool]:
        definition = stages.STAGES.get(stage)
        if definition is None:
            return 0.0, False
        if spec is None:
            return sum(part.fixed_s for part in definition.parts), False
        found = [self._part_estimate(part, spec, job_id) for part in definition.parts]
        return sum(seconds for seconds, _ in found), any(measured for _, measured in found)

    def reference_hardware(self) -> bool:
        if self._reference is None:
            try:
                name = self._gpu_name() or ""
            except Exception:  # no GPU visible
                name = ""
            self._reference = self.settings.reference_gpu.lower() in name.lower() if name else False
        return self._reference

    def estimates(self, state: JobStateOut, spec: JobSpec | None) -> dict[str, float]:
        """Seconds per stage. On an unknown GPU without measurements, the defaults are
        scaled up to job_budget_s."""
        found = {s.name: self._estimate(s.name, spec, state.job_id) for s in state.stages}
        out = {name: seconds for name, (seconds, _) in found.items()}
        total = sum(out.values())
        measured = any(m for _, m in found.values())
        if spec is not None and total > 0 and not measured and not self.reference_hardware():
            scale = max(1.0, self.settings.job_budget_s / total)
            out = {name: seconds * scale for name, seconds in out.items()}
        return out

    def _train_remaining(self, spec: JobSpec, layout: Layout) -> float | None:
        """Remaining training time from its progress file, or None without one."""
        progress = stages.train_progress(layout)
        if progress is None:
            return None
        epoch_part, rest_part = stages.STAGES["train"].parts
        rest, _ = self._part_estimate(rest_part, spec, spec.job_id)
        try:
            if progress.get("fit_done"):
                # The training process writes time.monotonic(), which is system-wide on Linux.
                return overrun(rest, time.monotonic() - float(progress["fit_done_monotonic"]))
            done = [float(s) for s in progress.get("epoch_seconds") or []]
            epochs = int(progress.get("epochs") or spec.epochs)
            per_epoch = (
                sum(done) / len(done)
                if done
                else self._part_estimate(epoch_part, spec, spec.job_id)[0] / max(1, spec.epochs)
            )
            steps = int(progress.get("steps") or 0)
            current = float(progress.get("step") or 0) / steps if steps else 0.0
            open_epochs = max(0.0, epochs - int(progress.get("done_epochs") or 0) - min(current, 1.0))
        except (TypeError, ValueError, KeyError):
            return None
        return open_epochs * per_epoch + rest

    def snapshot(self, state: JobStateOut) -> JobStateOut:
        """The state with progress and remaining time filled in."""
        layout = self.layout(state.job_id)
        try:
            spec: JobSpec | None = JobSpec.load(layout.job_dir)
        except (OSError, ValueError):
            spec = None
        estimates = self.estimates(state, spec)
        done = remaining = 0.0
        live = False
        for stage in state.stages:
            estimate = estimates[stage.name]
            if stage.status in {"done", "skipped"}:
                done += stage.seconds if stage.seconds is not None else estimate
            elif stage.status == "running" and self._current == state.job_id and self._stage_started:
                live = True
                elapsed = self.clock() - self._stage_started
                rest = self._train_remaining(spec, layout) if stage.name == "train" and spec else None
                done += elapsed
                remaining += overrun(estimate, elapsed) if rest is None else rest
            else:
                remaining += estimate
        out = state.model_copy(deep=True)
        if state.status == "succeeded":
            out.progress, out.eta_s = 1.0, 0.0
            return out
        if live:
            remaining = self._steady(state.job_id, remaining)
        out.progress = round(min(1.0, done / (done + remaining)) if done + remaining > 0 else 0.0, 4)
        out.eta_s = round(remaining, 1) if state.status in {"queued", "running"} else None
        return out

    def _steady(self, job_id: str, remaining: float) -> float:
        """Keep the shown end from jumping earlier with every progress line."""
        now_ = self.clock()
        end = now_ + remaining
        with self._state_lock:
            shown = self._shown_end.get(job_id)
            if shown is not None and shown > now_ and end < shown and shown - end < EARLIER_STEP_S:
                end = shown
            self._shown_end = {job_id: end}
        return end - now_

    # -- the loop ---------------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stopping.is_set():
            self.beat()
            self._wake.wait(timeout=5.0)
            self._wake.clear()
            self.beat()
            if self._stopping.is_set():
                break
            active = self.store.active()
            if active is None or active.status != "queued":
                self._release_gpu()
                continue
            try:
                self._execute(active.job_id)
            except Exception:  # keep the runner thread alive
                logger.exception("job %s: unexpected error in the runner", active.job_id)

                def failed(state: JobStateOut) -> None:
                    state.status = "failed"
                    state.error = "internal error in the runner (see the service log)"
                    state.finished_at = now()

                self.store.transition(active.job_id, ACTIVE, failed)
            finally:
                with self._state_lock:
                    self._current = None
                    self._stage_started = None
                if not self._stopping.is_set():
                    self._cancel.clear()
                again = self.store.active()
                if self._stopping.is_set() or again is None or again.status != "queued":
                    self._release_gpu()
        self._release_gpu()

    def _release_gpu(self) -> None:
        if self._lease.fds:
            self._lease.release()
            logger.info("GPU locks released, inspection loads again")

    def _stage(self, state: JobStateOut, name: str) -> StageStateOut:
        return next(s for s in state.stages if s.name == name)

    def _save(self, state: JobStateOut) -> None:
        self.store.save(state)

    def _execute(self, job_id: str) -> None:
        state = self.store.get(job_id)
        if state is None:
            return
        layout = self.layout(job_id)
        spec = JobSpec.load(layout.job_dir)
        if not layout.classes_file.is_file():
            write_job_files(spec, layout)
        with self._state_lock:
            self._current = job_id
            self._cancel.clear()

        def start(found: JobStateOut) -> None:
            found.status = "running"
            found.started_at = found.started_at or now()
            found.error = None
            found.detail = None

        # Only from "queued", in one transaction, so a cancel in between wins.
        claimed = self.store.transition(job_id, {"queued"}, start)
        if claimed is None:
            logger.info("job %s is no longer queued, not started", job_id)
            return
        state = claimed
        logger.info("job %s running (classes %s)", job_id, list(spec.new_class_ids))

        first = next(
            (i for i, name in enumerate(STAGE_ORDER) if not stages.is_done(name, spec, layout)),
            len(STAGE_ORDER),
        )
        for i, name in enumerate(STAGE_ORDER):
            stage = self._stage(state, name)
            if i < first:
                marker = read_json(layout.marker(name))
                stage.status = "done"
                stage.seconds = stage.seconds or _float(marker.get("seconds"))
                stage.finished_at = stage.finished_at or _str(marker.get("finished_at"))
                continue
            if i > first or name not in UNIT_RESUMABLE:
                shutil.rmtree(layout.stage_dir(name), ignore_errors=True)
            layout.marker(name).unlink(missing_ok=True)
            stage.status = "pending"
            stage.started_at = stage.finished_at = stage.seconds = None
            stage.detail = None
        self._absorb_outputs(state, layout)
        self._save(state)
        self._event(
            job_id,
            f"job running (classes {list(spec.new_class_ids)}), "
            + (
                f"anchor {spec.anchor.bundle_id}, {spec.epochs} epochs, "
                if spec.anchor is not None
                else f"training from ImageNet, {spec.epochs} epochs, "
            )
            + (f"resumed at stage {STAGE_ORDER[first]}" if first else "from the start")
            + (f"; done: {', '.join(STAGE_ORDER[:first])}" if first else ""),
        )

        open_stages = {s.name for s in state.stages if s.status != "done"}
        planned = sum(v for k, v in self.estimates(state, spec).items() if k in open_stages)
        self._started_estimate = (job_id, planned, self.clock())

        try:
            self._claim_gpu(state, spec, first)
            for name in STAGE_ORDER[first:]:
                self._run_stage(state, spec, layout, name)
        except _Interrupt as stop:
            self._finish_interrupted(state, layout, stop)
            return
        state.status = "succeeded"
        state.finished_at = now()
        state.stage = None
        state.detail = f"candidate {state.candidate_bundle_id} is in the registry"
        self._save(state)
        logger.info("job %s done: candidate %s", job_id, state.candidate_bundle_id)
        self._event(job_id, f"job done: candidate {state.candidate_bundle_id}")
        if self._started_estimate and self._started_estimate[0] == job_id:
            _, planned, since = self._started_estimate
            self._event(
                job_id,
                f"duration {_hours(self.clock() - since)}, estimated at the start of this run {_hours(planned)}",
            )
        self._after_success(spec)

    def _run_stage(self, state: JobStateOut, spec: JobSpec, layout: Layout, name: str) -> None:
        stage = self._stage(state, name)
        directory = layout.stage_dir(name)
        # A resumed stage measures only part of its work, so its duration is not recorded.
        continued = directory.is_dir() and any(directory.iterdir())
        if name == "train":
            layout.train_progress.unlink(missing_ok=True)
        directory.mkdir(parents=True, exist_ok=True)
        stage.status = "running"
        stage.started_at = now()
        stage.detail = None
        state.stage = name
        with self._state_lock:
            self._stage_started = self.clock()
        self._save(state)
        self._event(state.job_id, f"stage {name} starts · {events.machine_state()}")
        self._disk_guard(spec)

        started = self.clock()
        stage_commands = commands.commands_for(name, spec, layout, self.settings)
        self._run_commands(state, spec, layout, stage, stage_commands)

        problem = stages.output_problem(name, spec, layout)
        if problem is not None:
            raise _Interrupt("failed", f"stage {name}: outputs incomplete: {problem}")
        seconds = self.clock() - started
        finished = now()
        self._sync()
        atomic_write_text(
            layout.marker(name),
            json.dumps({"stage": name, "seconds": round(seconds, 1), "finished_at": finished}) + "\n",
        )
        self._event(state.job_id, f"stage {name} done in {seconds / 60:.1f} min")
        self._measure(state.job_id, name, spec, layout, seconds, continued)
        stage.status = "done"
        stage.finished_at = finished
        stage.seconds = round(seconds, 1)
        stage.detail = None
        self._absorb_outputs(state, layout)
        self._save(state)

    def _measure(
        self, job_id: str, name: str, spec: JobSpec, layout: Layout, seconds: float, continued: bool
    ) -> None:
        """Record a stage's duration per part if it ran in one go and looks plausible."""
        if continued:
            self._event(job_id, f"stage {name} was resumed; its duration does not count for estimates")
            return
        found = stages.measurements(name, spec, layout, seconds)
        if not found and len(stages.STAGES[name].parts) > 1:
            self._event(job_id, f"stage {name}: no complete progress file, nothing measured")
        for part, part_seconds, units in found:
            if part.plausible(part_seconds, units):
                self.store.record_duration(job_id, part.key, part_seconds, units)
            else:
                self._event(
                    job_id,
                    f"measurement {part.key} discarded: {part_seconds / 60:.1f} min, default "
                    f"{part.default_for(units) / 60:.1f} min (more than factor {stages.PLAUSIBLE_FACTOR:g})",
                )

    def _stop_reason(self) -> _Interrupt:
        if self._stopping.is_set():
            return _Interrupt("interrupted", "service shut down")
        return _Interrupt("cancelled", "cancelled")

    def _run_commands(
        self,
        state: JobStateOut,
        spec: JobSpec,
        layout: Layout,
        stage: StageStateOut,
        stage_commands: list[commands.Command],
    ) -> None:
        name = stage.name
        log_file = layout.log_file(name)
        for position, command in enumerate(stage_commands):
            if len(stage_commands) > 1:
                stage.detail = command.label or f"{position + 1}/{len(stage_commands)}"
                self._save(state)
            outcome = procs.run(
                command,
                log_file,
                env=self._environment(command, name),
                timeout_s=self.settings.timeout_for(name),
                cancel=self._cancel,
                grace_s=self.settings.kill_grace_s,
                on_start=lambda pgid: self.store.set_pgid(state.job_id, pgid),
                stall_s=self.settings.stall_for(name),
                progress_paths=lambda: self._progress_paths(name, layout),
                watch=lambda: self._disk_problem(spec),
                watch_every_s=self.settings.disk_check_s,
                beat=self.beat,
                pass_fds=self._lease.fds,
            )
            self.store.set_pgid(state.job_id, None)
            if outcome.cancelled:
                raise self._stop_reason()
            if outcome.stopped:
                raise _Interrupt("interrupted", outcome.stopped)
            report = layout.pool_dir / "pool_fit_report.json" if name == "pool_fit" else None
            if not outcome.ok and command.optional:
                # Optional commands only warn; the reason is in the log.
                first_line = procs.explain(
                    name, outcome, log_file, label=command.label, report=report
                ).splitlines()[0]
                logger.warning(
                    "job %s: %s failed, continuing without (%s)", state.job_id, command.label, first_line
                )
                continue
            if not outcome.ok:
                if name == "evaluate":
                    self._absorb_outputs(state, layout)
                raise _Interrupt(
                    "failed",
                    procs.explain(name, outcome, log_file, label=command.label, report=report),
                    stalled=outcome.stalled,
                )

    def _sync(self) -> None:
        """os.sync() before writing a marker, in a thread so the heartbeat keeps going."""
        finished = threading.Event()

        def flush() -> None:
            try:
                os.sync()
            finally:
                finished.set()

        threading.Thread(target=flush, name="ptrain-sync", daemon=True).start()
        while not finished.wait(1.0):
            self.beat()

    def _absorb_outputs(self, state: JobStateOut, layout: Layout) -> None:
        gates = read_json(layout.gates_file)
        if gates:
            raw_gates = gates.get("gates")
            state.gates = (
                {str(k): bool(v) for k, v in raw_gates.items()} if isinstance(raw_gates, dict) else {}
            )
            raw = gates.get("metrics")
            if isinstance(raw, dict):
                state.metrics |= {str(k): float(v) for k, v in raw.items() if isinstance(v, int | float)}
            raw_warnings = gates.get("warnings")
            state.warnings = [str(w) for w in raw_warnings] if isinstance(raw_warnings, list) else []
        result = read_json(layout.bundle_result)
        if result.get("bundle_id") and layout.marker("bundle").is_file():
            state.candidate_bundle_id = str(result["bundle_id"])

    def _finish_interrupted(self, state: JobStateOut, layout: Layout, stop: _Interrupt) -> None:
        self._event(
            state.job_id,
            f"stage {state.stage or '-'} ended: {stop.status} · {events.machine_state()}\n{stop}",
        )
        if stop.stalled and self._auto_resume(state, stop):
            return
        name = state.stage
        if name is not None:
            stage = self._stage(state, name)
            if stage.status == "running":
                stage.status = "failed" if stop.status == "failed" else "pending"
                stage.finished_at = now() if stop.status == "failed" else None
                stage.detail = str(stop) if stop.status == "failed" else None
            if stop.status == "cancelled" and name not in UNIT_RESUMABLE:
                shutil.rmtree(layout.stage_dir(name), ignore_errors=True)
        state.status = stop.status  # type: ignore[assignment]
        state.finished_at = now() if stop.status != "interrupted" else None
        if stop.status == "failed":
            state.error = str(stop)
            state.detail = None
        else:
            state.detail = str(stop)
        self._save(state)
        logger.warning("job %s: %s (%s)", state.job_id, stop.status, str(stop).splitlines()[0])

    def _auto_resume(self, state: JobStateOut, stop: _Interrupt) -> bool:
        """Requeue a stalled job once. The counter is persisted, so restarts don't reset it."""
        if self._stopping.is_set() or self.store.stall_resumes(state.job_id) >= STALL_AUTO_RESUMES:
            return False
        count = self.store.count_stall_resume(state.job_id)
        name = state.stage
        if name is not None:
            stage = self._stage(state, name)
            stage.status = "pending"
            stage.finished_at = None
            stage.detail = f"{procs.STALLED}, resumed automatically ({count}/{STALL_AUTO_RESUMES})"
        state.status = "queued"
        state.error = None
        state.finished_at = None
        state.detail = f"{procs.STALLED} ({name}), resumed automatically"
        self._save(state)
        logger.warning("job %s: %s, resumed automatically", state.job_id, str(stop).splitlines()[0])
        self._event(state.job_id, f"resumed automatically ({count}/{STALL_AUTO_RESUMES})")
        self._wake.set()
        return True

    # -- environment, GPU, disk -------------------------------------------------------

    def _environment(self, command: commands.Command, stage: str) -> dict[str, str]:
        env = dict(os.environ)
        env |= commands.offline_environment(self.settings)
        env[Settings.ENV_KEY] = self.settings.to_json()
        if command.gpu or stage in commands.GPU_STAGES or stage in {"preflight", "bundle", "pool_fit"}:
            env |= gpu.stage_environment(self.settings.cuda_devices)
        for key, value in command.env.items():
            if key == "PYTHONPATH" and env.get("PYTHONPATH"):
                env[key] = value + os.pathsep + env["PYTHONPATH"]
            else:
                env[key] = value
        return env

    def _event(self, job_id: str, text: str) -> None:
        events.append(self.layout(job_id).logs, text)

    def _progress_paths(self, stage: str, layout: Layout) -> list[Path]:
        """Directories whose changes count as progress (besides the log)."""
        found = [layout.stage_dir(stage)]
        if stage == "corpus":
            found += sorted(self.settings.corpus_dir.glob(".work-*"))
            found += sorted(self.settings.corpus_dir.glob(".staging-*"))
        return found

    def _claim_gpu(self, state: JobStateOut, spec: JobSpec, first: int) -> None:
        """Take training.lock, then inference.lock, waiting at most gpu_lock_wait_s."""
        if self._lease.held:
            return
        directory = self.settings.gpu_lock_dir
        problem = gpu_locks.lock_dir_problem(directory)
        if problem is not None:
            if spec.fake:
                logger.info("fake mode without GPU locks: %s", problem)
                return
            raise _Interrupt("failed", problem)
        stage = self._stage(state, STAGE_ORDER[first]) if first < len(STAGE_ORDER) else None
        started = time.monotonic()
        shown = False
        while True:
            self.beat()
            try:
                if self._lease.training is None:
                    self._lease.training = gpu_locks.try_lock(directory / gpu_locks.TRAINING_LOCK)
                if self._lease.training is not None and self._lease.inference is None:
                    self._lease.inference = gpu_locks.try_lock(directory / gpu_locks.INFERENCE_LOCK)
            except OSError as error:
                raise _Interrupt("failed", f"GPU locks in {directory} unusable: {error}") from error
            if self._lease.held:
                break
            waited = time.monotonic() - started
            if waited >= self.settings.gpu_lock_wait_s:
                if self._lease.training is None:
                    message = (
                        f"{gpu_locks.TRAINING_LOCK} is still held after {waited / 60:.0f} min "
                        "(process of an earlier job?); restart the workstation, then resume"
                    )
                else:
                    message = (
                        f"the inspection did not release the GPU after {waited / 60:.0f} min "
                        "(inference hanging?); resume the job, and if that does not help, restart the workstation"
                    )
                raise _Interrupt("failed", message)
            if not shown:
                shown = True
                state.detail = GPU_WAIT_DETAIL
                if stage is not None:
                    stage.detail = GPU_WAIT_DETAIL
                self._save(state)
                logger.info("job %s: %s", state.job_id, GPU_WAIT_DETAIL)
                self._event(state.job_id, GPU_WAIT_DETAIL)
            if self._cancel.wait(GPU_POLL_S):
                raise self._stop_reason()
        logger.info("job %s: GPU locks held after %.1f s", state.job_id, time.monotonic() - started)
        self._event(state.job_id, f"GPU locks held after {time.monotonic() - started:.1f} s")
        if shown:
            state.detail = None
            if stage is not None and stage.detail == GPU_WAIT_DETAIL:
                stage.detail = None
            self._save(state)

    def _disk_guard(self, spec: JobSpec) -> None:
        problem = self._disk_problem(spec)
        if problem is not None:
            raise _Interrupt("interrupted", problem)

    def _disk_problem(self, spec: JobSpec) -> str | None:
        """Free space by stripping finished jobs; return why to pause if that is not enough."""
        needed = self.settings.stage_min_free_disk_gb
        free = cleanup.free_gb(self.settings.work_dir)
        if free >= needed:
            return None
        logger.warning("only %.1f GB free (%g required), stripping finished jobs", free, needed)
        candidates = [
            job for job, status in self.store.statuses() if job != spec.job_id and status in TERMINAL
        ]

        def measure() -> float:
            self.beat()
            return cleanup.free_gb(self.settings.work_dir)

        free, _stripped = cleanup.make_room(
            self.settings.jobs_dir, candidates, needed_gb=needed, free=measure
        )
        if free >= needed:
            return None
        return (
            f"disk full: {free:.1f} GB free under {self.settings.work_dir}, {needed:g} GB required; "
            "paused, resumable once there is space"
        )

    def _after_success(self, spec: JobSpec) -> None:
        """Prune the registry, intermediate job data, old job directories and corpus versions."""
        self.beat()
        try:
            removed = self.registry.prune(spec.keep_bundles, keep_candidates=self.settings.keep_candidates)
            if removed:
                logger.info("registry: %d retired bundles removed", len(removed))
        except Exception:
            logger.exception("Registry.prune failed")
        try:
            active = self.store.active()
            busy = {active.job_id} if active else set()
            ordered = self.store.statuses()  # oldest first
            position = next((i for i, (job, _) in enumerate(ordered) if job == spec.job_id), len(ordered))
            for job_id, status in [*ordered[:position], (spec.job_id, "succeeded")]:
                if job_id in busy or status not in TERMINAL | {"interrupted"}:
                    continue
                self.beat()
                freed = cleanup.drop_intermediates(self.settings.jobs_dir / job_id)
                if freed:
                    logger.info("job %s: intermediate data removed (%.1f GB)", job_id, freed / 1e9)
            pending = {job for job, status in ordered[position + 1 :] if status in {"failed", "interrupted"}}
            cleanup.prune_job_dirs(
                self.settings.jobs_dir,
                self.store.ids_by_age(),
                keep=self.settings.keep_job_dirs,
                protect={spec.job_id} | busy | pending,
            )
            cleanup.clear_directory(self.settings.stage_outputs_dir)
            pinned = set()
            for job_id in pending | busy:
                with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                    pinned.add(self.layout(job_id).corpus_version())
            removed_versions = cleanup.prune_corpus(
                self.settings.corpus_dir, keep=self.settings.corpus_keep_versions, protect=pinned
            )
            if removed_versions:
                logger.info("corpus: old versions %s removed", removed_versions)
        except Exception:
            logger.exception("tidying job directories failed")


def _cancelled(state: JobStateOut) -> None:
    state.status = "cancelled"
    state.finished_at = now()
    state.detail = "cancelled"


def write_job_files(spec: JobSpec, layout: Layout) -> None:
    atomic_write_text(layout.classes_file, spec.class_table().model_dump_json(indent=2) + "\n")
    if spec.sam3 is not None and not layout.sam3_file.is_file():
        atomic_write_text(layout.sam3_file, spec.sam3.model_dump_json(indent=2) + "\n")


def describe_modes(modes: dict[str, str]) -> str:
    return ", ".join(f"class {c} {'retaught' if mode == 'reteach' else 'new'}" for c, mode in modes.items())


def _float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _str(value: object) -> str | None:
    return str(value) if value else None


def describe_kept(kept: list[ClassEntry]) -> str:
    if not kept:
        return ""
    return "carried along (taught earlier): " + ", ".join(str(e.class_id) for e in kept)


def bundle_ref(bundle: Bundle) -> BaseBundleRef:
    return BaseBundleRef(
        bundle_id=bundle.bundle_id,
        classifier=str(bundle.classifier_path),
        class_ids=bundle.classes.class_ids,
        classes=bundle.classes.classes,
        arch=bundle.manifest.arch,
    )


def describe_anchor(anchor: Bundle | None) -> str:
    if anchor is None:
        return "no factory bundle: training from ImageNet"
    return f"continuing from the factory bundle {anchor.bundle_id}"


def operating_point(given: Any) -> dict[str, dict[str, float]]:
    """SAM3 operating point per superclass from training.toml; empty means the core default."""
    if not given:
        return {}
    if not isinstance(given, dict):
        raise JobError("invalid", "[sam3] operating_point must be a table per superclass", status=422)
    unknown = sorted(set(given) - set(SUPERCLASSES))
    missing = sorted(set(SUPERCLASSES) - set(given))
    if unknown or missing:
        raise JobError("invalid", f"[sam3] operating_point: unknown {unknown}, missing {missing}", status=422)
    return {
        name: {"conf": float(given[name]["conf"]), "nms": float(given[name]["nms"])} for name in SUPERCLASSES
    }
