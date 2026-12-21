"""FastAPI adapter over `StationService`; routes and models are in `enaible2_core.station.api`.

Every non-2xx answer is an `ErrorOut`. Handlers are plain `def`, so blocking work runs in
FastAPI's thread pool, not on the event loop.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.errors import ApiError
from app.service import StationService
from app.training_proxy import TrainingUnavailable
from enaible2_core.bag.policy import PoolSettings
from enaible2_core.station.api import (
    CATALOG_MIRROR_MAX_BYTES,
    ActivateIn,
    CaptureOut,
    CaptureSetOut,
    CaptureSetsOut,
    CapturesExportInfo,
    CatalogMirrorOut,
    CatalogOut,
    ConfigOut,
    ErrorOut,
    FactorySpritesOut,
    HealthOut,
    InspectionCreate,
    InspectionCreated,
    InspectionSummary,
    JobCreate,
    ModelsOut,
    PolicyPreviewOut,
    PowerOffIn,
    PowerOffOut,
    ShotResult,
)
from enaible2_core.station.config import StationConfig
from inference.settings import ServiceSettings

logger = logging.getLogger("enaible.server")


class AbortIn(BaseModel):
    reason: str = ""
    fault: bool = False
    """True: a hardware or transport fault ended the inspection (logged as `fault`)."""


def _error(status: int, code: str, detail: str, retryable: bool = False) -> JSONResponse:
    body = ErrorOut(error_code=code, detail=detail, retryable=retryable).model_dump()
    return JSONResponse(status_code=status, content=body)


def _read_upload(upload: UploadFile, limit: int) -> bytes:
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise ApiError(413, "too_large", f"upload larger than {limit // (1024 * 1024)} MB")
    return data


def create_app(
    service_factory: Callable[[], StationService] | None = None,
    *,
    settings: ServiceSettings | None = None,
) -> FastAPI:
    settings = settings or ServiceSettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = service_factory() if service_factory else StationService(settings)
        app.state.service = service
        service.start()
        try:
            yield
        finally:
            service.stop()

    app = FastAPI(title="enaible2 inference", version="2.0.0", lifespan=lifespan)
    limit = settings.max_upload_bytes

    def svc(request: Request) -> StationService:
        service: StationService = request.app.state.service
        return service

    # -------------------------------------------------------------- errors

    @app.exception_handler(ApiError)
    async def _api_error(_request: Request, error: ApiError) -> JSONResponse:
        return _error(error.status, error.error_code, error.detail, error.retryable)

    @app.exception_handler(TrainingUnavailable)
    async def _training_error(_request: Request, error: TrainingUnavailable) -> JSONResponse:
        return _error(error.status, error.error_code, error.detail, True)

    @app.exception_handler(RequestValidationError)
    async def _validation(_request: Request, error: RequestValidationError) -> JSONResponse:
        parts = [f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in error.errors()]
        return _error(422, "validation", "; ".join(parts)[:2000])

    @app.exception_handler(StarletteHTTPException)
    async def _http(_request: Request, error: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(error.status_code, "http_error")
        return _error(error.status_code, code, str(error.detail))

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, error: Exception) -> JSONResponse:
        logger.exception("unhandled error")
        return _error(500, "internal", f"{type(error).__name__}: {error}"[:500], True)

    @app.middleware("http")
    async def _size_limit(request: Request, call_next: Any) -> Response:
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > limit + 1024 * 1024:
            return _error(413, "too_large", f"request larger than {limit // (1024 * 1024)} MB")
        response: Response = await call_next(request)
        return response

    # -------------------------------------------------------------- health, catalog, config

    @app.get("/health/live")
    def live(request: Request) -> JSONResponse:
        """Docker healthcheck: 503 once the watchdog has decided to end the process."""
        reason = svc(request).liveness()
        if reason is not None:
            return _error(503, "not_live", reason, retryable=True)
        return JSONResponse({"ok": True})

    @app.get("/health", response_model=HealthOut)
    def health(request: Request) -> HealthOut:
        """Polled by the GUI every second; each request also marks the GUI host as running."""
        service = svc(request)
        service.jetson_seen()
        return service.health()

    @app.get("/catalog", response_model=CatalogOut)
    def catalog(request: Request) -> CatalogOut:
        return svc(request).catalog()

    @app.put("/catalog/mirror", response_model=CatalogMirrorOut)
    async def put_catalog_mirror(
        request: Request, client_seq: int | None = Query(None, ge=0)
    ) -> CatalogMirrorOut:
        """Store a copy of the GUI catalog; the body is the SQLite file."""
        chunks: list[bytes] = []
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > CATALOG_MIRROR_MAX_BYTES:
                raise ApiError(413, "too_large", f"catalog larger than {CATALOG_MIRROR_MAX_BYTES} bytes")
            chunks.append(chunk)
        if size == 0:
            raise ApiError(422, "invalid_catalog", "empty body")
        result: CatalogMirrorOut = await run_in_threadpool(
            svc(request).store_catalog_mirror, b"".join(chunks), client_seq
        )
        return result

    @app.get("/catalog/mirror/info", response_model=CatalogMirrorOut)
    def catalog_mirror_info(request: Request) -> CatalogMirrorOut:
        return svc(request).newest_catalog_mirror().meta

    @app.get("/catalog/mirror")
    def catalog_mirror(request: Request) -> Response:
        """The newest complete copy, for restoring."""
        from inference.catalog_mirror import describe

        copy = svc(request).newest_catalog_mirror()
        try:
            data = copy.path.read_bytes()
        except OSError as error:
            raise ApiError(
                503, "storage_error", f"catalog mirror not readable: {error}", retryable=True
            ) from error
        return Response(content=data, media_type="application/octet-stream", headers=describe(copy))

    @app.get("/config", response_model=ConfigOut)
    def get_config(request: Request) -> ConfigOut:
        return svc(request).config_out()

    @app.put("/config", response_model=ConfigOut)
    def put_config(request: Request, body: StationConfig) -> ConfigOut:
        return svc(request).put_config(body)

    @app.post("/config/preview", response_model=PolicyPreviewOut)
    def preview(request: Request, body: PoolSettings) -> PolicyPreviewOut:
        return svc(request).preview(body)

    # -------------------------------------------------------------- power

    @app.post("/station/poweroff", response_model=PowerOffOut, status_code=202)
    def poweroff(request: Request, body: PowerOffIn | None = None) -> PowerOffOut:
        """Power off both machines, or only the GUI host while a training job is queued or running."""
        return svc(request).poweroff((body or PowerOffIn()).reason)

    # -------------------------------------------------------------- inspections

    @app.put("/inspections/{inspection_id}", response_model=InspectionCreated)
    def put_inspection(request: Request, inspection_id: str, body: InspectionCreate) -> InspectionCreated:
        return svc(request).inspections.create(inspection_id, body)

    @app.put("/inspections/{inspection_id}/shots/{shot_index}", response_model=ShotResult)
    def put_shot(
        request: Request,
        inspection_id: str,
        shot_index: int,
        image: UploadFile = File(...),
        kind: Literal["still", "shake"] = Form(...),
        detections: bool = Query(False),
    ) -> ShotResult:
        if shot_index < 0:
            raise ApiError(422, "validation", "shot_index must be >= 0")
        data = _read_upload(image, limit)
        return svc(request).inspections.put_shot(inspection_id, shot_index, kind, data, detections=detections)

    @app.post("/inspections/{inspection_id}/abort")
    def abort(request: Request, inspection_id: str, body: AbortIn) -> dict[str, Any]:
        return svc(request).inspections.abort(inspection_id, body.reason, body.fault)

    @app.get("/inspections", response_model=list[InspectionSummary])
    def list_inspections(
        request: Request,
        limit: int = Query(50, ge=1, le=1000),
        offset: int = Query(0, ge=0),
        decision: Literal["accept", "reject", "need_more", "aborted", "fault"] | None = Query(None),
    ) -> list[InspectionSummary]:
        return svc(request).inspections.summaries(limit, offset, decision)

    @app.get("/inspections/{inspection_id}")
    def inspection_detail(request: Request, inspection_id: str) -> dict[str, Any]:
        return svc(request).inspections.detail(inspection_id)

    @app.get("/log/export.zip")
    def export(
        request: Request,
        since: str | None = Query(None, description="wall clock filter (ISO), information only"),
        until: str | None = Query(None, description="wall clock filter (ISO), information only"),
        since_seq: int | None = Query(None, ge=0, description="inspections after this seq"),
        images: bool = Query(True),
    ) -> StreamingResponse:
        stream = svc(request).inspections.export_log(
            since=since, until=until, since_seq=since_seq, images=images
        )
        return StreamingResponse(
            stream,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="enaible2-log.zip"'},
        )

    # -------------------------------------------------------------- captures

    @app.get("/captures/export/info", response_model=CapturesExportInfo)
    def captures_export_info(request: Request) -> CapturesExportInfo:
        return svc(request).teach_in.export_info()

    @app.get("/captures/export.zip")
    def captures_export(request: Request) -> StreamingResponse:
        """All teach-in captures with a sha256 manifest."""
        return StreamingResponse(
            svc(request).teach_in.export(),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="enaible2-captures.zip"'},
        )

    @app.put("/captures/{capture_id}", response_model=CaptureOut)
    def put_capture(
        request: Request,
        capture_id: str,
        image: UploadFile = File(...),
        class_id: int = Form(..., ge=0),
        exemplar: int = Form(..., ge=0),
        placement: int = Form(..., ge=0),
        index: int = Form(..., ge=0),
        kind: Literal["still", "shake"] = Form(...),
    ) -> CaptureOut:
        data = _read_upload(image, limit)
        return svc(request).teach_in.put(
            capture_id,
            data,
            class_id=class_id,
            exemplar=exemplar,
            placement=placement,
            index=index,
            kind=kind,
        )

    @app.delete("/captures/{capture_id}", status_code=204)
    def delete_capture(request: Request, capture_id: str) -> Response:
        svc(request).teach_in.delete(capture_id)
        return Response(status_code=204)

    @app.delete("/captures", response_model=CaptureSetOut)
    def delete_class_captures(request: Request, class_id: int = Query(..., ge=0)) -> CaptureSetOut:
        return svc(request).teach_in.delete_class(class_id)

    @app.get("/captures", response_model=CaptureSetOut)
    def captures(request: Request, class_id: int = Query(..., ge=0)) -> CaptureSetOut:
        return svc(request).teach_in.capture_set(class_id)

    @app.get("/captures/sets", response_model=CaptureSetsOut)
    def capture_sets(request: Request) -> CaptureSetsOut:
        return svc(request).teach_in.capture_sets()

    @app.get("/captures/{capture_id}/preview.jpg")
    def capture_preview(request: Request, capture_id: str) -> FileResponse:
        return FileResponse(svc(request).teach_in.preview(capture_id), media_type="image/jpeg")

    @app.get("/captures/{capture_id}/thumb.jpg")
    def capture_thumb(request: Request, capture_id: str) -> FileResponse:
        return FileResponse(svc(request).teach_in.thumb(capture_id), media_type="image/jpeg")

    @app.get("/sprites", response_model=FactorySpritesOut)
    def factory_sprites(request: Request, class_id: int = Query(..., ge=0)) -> FactorySpritesOut:
        return svc(request).teach_in.factory_list(class_id)

    @app.get("/sprites/{class_id}/{sprite_id}/{kind}.jpg")
    def factory_sprite_image(request: Request, class_id: int, sprite_id: str, kind: str) -> FileResponse:
        return FileResponse(
            svc(request).teach_in.factory_image(class_id, sprite_id, kind), media_type="image/jpeg"
        )

    # -------------------------------------------------------------- models

    @app.get("/models", response_model=ModelsOut)
    def models(request: Request) -> ModelsOut:
        return svc(request).models()

    @app.post("/models/rollback", response_model=ModelsOut)
    def rollback(request: Request, body: ActivateIn | None = None) -> ModelsOut:
        return svc(request).rollback((body or ActivateIn()).reason)

    @app.post("/models/{bundle_id}/activate", response_model=ModelsOut)
    def activate(request: Request, bundle_id: str, body: ActivateIn | None = None) -> ModelsOut:
        return svc(request).activate(bundle_id, (body or ActivateIn()).reason)

    # -------------------------------------------------------------- training proxy

    def _forward(request: Request, method: str, path: str, **kwargs: Any) -> Response:
        answer = svc(request).training.request(method, path, **kwargs)
        return Response(content=answer.content, status_code=answer.status, media_type=answer.media_type)

    @app.get("/training/health")
    def training_health(request: Request) -> Response:
        return _forward(request, "GET", "/health")

    @app.get("/training/jobs")
    def training_jobs(request: Request) -> Response:
        return _forward(request, "GET", "/jobs")

    @app.put("/training/jobs/{job_id}")
    def training_put_job(request: Request, job_id: str, body: JobCreate) -> Response:
        if body.job_id != job_id:
            raise ApiError(422, "id_mismatch", f"path id {job_id} != body id {body.job_id}")
        svc(request).teach_in.check_job(body)
        return _forward(request, "PUT", f"/jobs/{job_id}", json_body=body.model_dump(mode="json"), slow=True)

    @app.get("/training/jobs/{job_id}")
    def training_job(request: Request, job_id: str) -> Response:
        return _forward(request, "GET", f"/jobs/{job_id}")

    @app.post("/training/jobs/{job_id}/cancel")
    def training_cancel(request: Request, job_id: str) -> Response:
        return _forward(request, "POST", f"/jobs/{job_id}/cancel", slow=True)

    @app.post("/training/jobs/{job_id}/resume")
    def training_resume(request: Request, job_id: str) -> Response:
        return _forward(request, "POST", f"/jobs/{job_id}/resume")

    @app.get("/training/jobs/{job_id}/log")
    def training_log(request: Request, job_id: str, tail: int = Query(200, ge=1, le=100_000)) -> Response:
        return _forward(request, "GET", f"/jobs/{job_id}/log", params={"tail": tail}, slow=True)

    return app


def _configure_logging() -> None:
    level = os.environ.get("PROD_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=level if level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL") else "INFO",
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def app_factory() -> FastAPI:
    """`uvicorn --factory app.server:app_factory`."""
    _configure_logging()
    return create_app()
