"""HTTP API of production-training (port 8100). Endpoints are listed in docs/ARCHITECTURE.md."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from enaible2_core.bundle import BundleError, Registry
from enaible2_core.station import gpu as gpu_locks
from enaible2_core.station.api import ErrorOut, HealthOut, JobCreate, JobsOut
from training import cleanup, gpu
from training.models import JobStateOut
from training.runner import JobError, Runner
from training.settings import Settings, load_station_config
from training.store import JobStore

logging.basicConfig(
    level=os.environ.get("PTRAIN_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("enaible.training")

HEALTH_CACHE_S = 30.0


class JobsOutExt(JobsOut):
    current: JobStateOut | None  # type: ignore[assignment]
    recent: list[JobStateOut] = Field(default_factory=list)  # type: ignore[assignment]


@dataclass
class _State:
    settings: Settings | None = None
    store: JobStore | None = None
    runner: Runner | None = None
    startup_error: str | None = None
    peers_cache: tuple[float, dict[str, bool], list[str]] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


state = _State()


def _error(status: int, code: str, detail: str, *, retryable: bool = False) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content=ErrorOut(error_code=code, detail=detail, retryable=retryable).model_dump(),
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    state.startup_error = None
    state.peers_cache = None
    state.runner = None
    try:
        settings = Settings.from_env()
        state.settings = settings
        state.store = JobStore(settings.db_path)
        state.runner = Runner(settings, state.store)
        state.runner.start()
        state.runner.start_liveness_watch()
        logger.info(
            "production-training ready (station %s%s)",
            settings.station_root,
            ", fake stages" if settings.fake_stages else "",
        )
    except Exception as error:  # stay up and report it in /health
        logger.exception("start failed")
        state.startup_error = f"{type(error).__name__}: {error}"
    yield
    if state.runner is not None:
        state.runner.stop()
    if state.store is not None:
        state.store.close()


app = FastAPI(title="enaible2 production-training", version="1.0.0", lifespan=lifespan)


@app.exception_handler(JobError)
async def _job_error(_request: Request, error: JobError) -> JSONResponse:
    return _error(error.status, error.code, error.detail, retryable=error.retryable)


@app.exception_handler(RequestValidationError)
async def _invalid(_request: Request, error: RequestValidationError) -> JSONResponse:
    return _error(422, "invalid", str(error.errors())[:2000])


@app.exception_handler(StarletteHTTPException)
async def _http(_request: Request, error: StarletteHTTPException) -> JSONResponse:
    return _error(error.status_code, "http_error", str(error.detail))


def _runner() -> Runner:
    if state.runner is None:
        raise JobError(
            "starting", state.startup_error or "the service is still starting", status=503, retryable=True
        )
    return state.runner


# ------------------------------------------------------------------------- health


def _peers(settings: Settings) -> tuple[dict[str, bool], list[str]]:
    with state.lock:
        cached = state.peers_cache
        if cached and time.monotonic() - cached[0] < HEALTH_CACHE_S:
            return cached[1], cached[2]
    notes: list[str] = []
    registry = Registry(settings.models_dir)
    registry_ok = True
    try:
        if registry.active() is None:
            notes.append("no active bundle, the first job trains from ImageNet")
    except BundleError as error:
        registry_ok = False
        notes.append(f"active bundle invalid: {error}")
    datasets_ok = bool(settings.background_files())
    if not datasets_ok:
        notes.append(f"no background images in {settings.backgrounds_dir}")
    if settings.fake_stages:
        gpu_ok = True
    else:
        gpu_ok = bool(gpu.query(settings.cuda_devices, timeout_s=5.0))
        if not gpu_ok:
            notes.append("no GPU visible")
        # Without the GPU lock directory every job fails.
        lock_problem = gpu_locks.lock_dir_problem(settings.gpu_lock_dir)
        if lock_problem is not None:
            gpu_ok = False
            notes.append(lock_problem)
    peers = {"registry": registry_ok, "datasets": datasets_ok, "gpu": gpu_ok}
    with state.lock:
        state.peers_cache = (time.monotonic(), peers, notes)
    return peers, notes


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    settings = state.settings
    if state.startup_error is not None or settings is None:
        return HealthOut(
            service="training",
            status="error" if state.startup_error else "starting",
            ready=False,
            detail=state.startup_error or "starting",
        )
    runner = state.runner
    peers, notes = _peers(settings)
    _config, config_error = load_station_config(settings.config_file)
    if runner is not None and runner.lock_error:
        status, notes = "error", [runner.lock_error, *notes]
    elif runner is None or not runner.alive:
        status, notes = "error", ["runner thread is not running", *notes]
    elif all(peers.values()):
        status = "ready"
    else:
        status = "degraded"
    active = state.store.active() if state.store else None
    if active is not None:
        notes.insert(0, f"job {active.job_id} {active.status}, stage {active.stage or '-'}")
    try:
        bundle_id = Registry(settings.models_dir).active_id()
    except OSError:
        bundle_id = None
    return HealthOut(
        service="training",
        status=status,  # type: ignore[arg-type]
        ready=status == "ready",
        detail="; ".join(notes),
        bundle_id=bundle_id,
        device=f"cuda:{settings.cuda_devices}" if settings.cuda_devices else "cuda:0",
        config_error=config_error,
        disk_free_gb=round(cleanup.free_gb(settings.work_dir), 1),
        peers=peers,
    )


@app.get("/health/live")
def health_live() -> JSONResponse:
    """Docker health check: 503 when the runner thread is dead or hung.

    /health always answers 200 because the GUI reads the state there.
    """
    runner = state.runner
    if runner is None:
        detail = state.startup_error or "the runner has not started"
        return JSONResponse(status_code=503, content={"ok": False, "detail": detail})
    problem = runner.live_problem()
    if problem is not None:
        return JSONResponse(status_code=503, content={"ok": False, "detail": problem})
    return JSONResponse(content={"ok": True, "heartbeat_s": round(runner.heartbeat_age(), 1)})


# --------------------------------------------------------------------------- jobs


@app.get("/jobs", response_model=JobsOutExt)
def list_jobs(limit: int = Query(20, ge=1, le=200)) -> JobsOutExt:
    runner = _runner()
    recent = [runner.snapshot(s) for s in runner.store.recent(limit)]
    current = next((s for s in recent if s.status in {"queued", "running"}), None)
    if current is None and recent and recent[0].status == "interrupted":
        current = recent[0]
    return JobsOutExt(current=current, recent=recent)


@app.put("/jobs/{job_id}", response_model=JobStateOut)
def put_job(job_id: str, body: JobCreate) -> JobStateOut:
    if body.job_id != job_id:
        raise JobError(
            "invalid", f"job_id in the path ({job_id}) and in the body ({body.job_id}) differ", status=422
        )
    job, _created = _runner().create(body)
    return job


@app.get("/jobs/{job_id}", response_model=JobStateOut)
def get_job(job_id: str) -> JobStateOut:
    job = _runner().get(job_id)
    if job is None:
        raise JobError("unknown_job", f"no job {job_id}", status=404)
    return job


@app.post("/jobs/{job_id}/cancel", response_model=JobStateOut)
def cancel_job(job_id: str) -> JobStateOut:
    return _runner().cancel(job_id)


@app.post("/jobs/{job_id}/resume", response_model=JobStateOut)
def resume_job(job_id: str) -> JobStateOut:
    return _runner().resume(job_id)


@app.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
def job_log(job_id: str, tail: int | None = Query(None, ge=1, le=100_000)) -> PlainTextResponse:
    runner = _runner()
    if runner.store.get(job_id) is None:
        raise JobError("unknown_job", f"no job {job_id}", status=404)
    return PlainTextResponse(runner.log_text(job_id, tail))


POLLED = ("/health", "/health/live", "/jobs")


class QuietPolling(logging.Filter):
    """Keep successful polls out of the access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) >= 5:
            method, path, status = args[1], str(args[2]).split("?")[0], args[4]
            if method == "GET" and path in POLLED and isinstance(status, int) and status < 400:
                return False
        return True


def main() -> None:
    import uvicorn

    settings = Settings.from_env()
    logging.getLogger("uvicorn.access").addFilter(QuietPolling())
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")


if __name__ == "__main__":
    main()
