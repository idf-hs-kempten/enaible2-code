"""HTTP client for production-inference and, through it, production-training.

Errors are split into `TransportError` and `RetryableApiError` (retry) and `ApiError`
(do not). Nothing here retries on its own. All calls block and run on worker threads;
one thread-safe `httpx.Client` is shared.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, TypeVar

import httpx
from enaible2_core.bag.policy import PoolSettings
from enaible2_core.station.api import (
    ActivateIn,
    CaptureOut,
    CaptureSetOut,
    CaptureSetsOut,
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
    JobsOut,
    JobState,
    ModelsOut,
    PolicyPreviewOut,
    PowerOffIn,
    PowerOffOut,
    ShotResult,
)
from enaible2_core.station.config import StationConfig
from pydantic import BaseModel, TypeAdapter, ValidationError

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)


class StationError(Exception):
    """Base of everything this client raises."""


class TransportError(StationError):
    """The request did not produce an HTTP answer (network, timeout)."""


class ClientClosedError(StationError):
    """Shutdown has started; new requests are no longer accepted (not retryable)."""


class IncompatibleError(StationError):
    """The workstation answered, but its body does not fit this GUI's contracts: the two
    devices run different releases. Not retryable; an update fixes it."""


class ApiError(StationError):
    def __init__(self, status: int, error_code: str, detail: str, retryable: bool = False) -> None:
        super().__init__(f"HTTP {status} {error_code}: {detail}")
        self.status = status
        self.error_code = error_code
        self.detail = detail
        self.retryable = retryable


class RetryableApiError(ApiError):
    """A 5xx or an explicitly retryable error: the same request may be repeated."""


RETRYABLE: tuple[type[BaseException], ...] = (TransportError, RetryableApiError)


INCOMPATIBLE_TEXT = "Jetson and workstation software do not match – update needed"


def _parse(model: type[M], data: Any) -> M:
    """``model.model_validate`` for answers of the workstation; a mismatch is a version skew."""
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise IncompatibleError(_fields(model.__name__, exc)) from exc


def _fields(name: str, exc: ValidationError) -> str:
    fields = sorted({".".join(str(part) for part in e["loc"]) for e in exc.errors()})
    return f"{name}: {', '.join(fields[:3])}"


def describe_error(exc: BaseException) -> str:
    """A short technical line for the fault screen."""
    if isinstance(exc, TransportError):
        return f"No connection to the inference service ({exc})"

    if isinstance(exc, IncompatibleError):
        return INCOMPATIBLE_TEXT
    if isinstance(exc, ApiError):
        return f"Inference service reports {exc.status} {exc.error_code}: {exc.detail}"[:300]
    return f"{type(exc).__name__}: {exc}"[:300]


_SUMMARIES = TypeAdapter(list[InspectionSummary])

POOL_MAX_CONNECTIONS = 16
"""Upper bound of concurrent connections of the shared client.

The GUI never needs more than a handful at once (health monitor, running inspection, teach-in,
previews, settings, export); the bound keeps a bug from growing open sockets without limit.
A request that gets no free connection waits (pool timeout = read timeout) and then raises
``TransportError`` like any other timeout."""

POOL_MAX_KEEPALIVE = 8
"""Idle connections kept open (saves the connection setup per request)."""

POOL_KEEPALIVE_EXPIRY_S = 15.0
"""Idle connections close after this time; the 1 s health poll keeps its connection warm."""

SLOW_TRAINING_TIMEOUT_S = 40.0
"""Creating and canceling a job: above the inference proxy's 30 s
(`PROD_TRAINING_SLOW_TIMEOUT_S`), so the proxy answers first."""


class StationClient:
    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout_s: float = 3.0,
        read_timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._connect = connect_timeout_s
        self._read = read_timeout_s
        self._transport = transport
        self._http: httpx.Client | None = None
        self._lock = threading.RLock()
        self._closed = False
        self._requests = 0

    def _new_http(self) -> httpx.Client:
        # Defaults only; every request passes its own timeout (``_timeout``).
        return httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(self._read, connect=self._connect),
            limits=httpx.Limits(
                max_connections=POOL_MAX_CONNECTIONS,
                max_keepalive_connections=POOL_MAX_KEEPALIVE,
                keepalive_expiry=POOL_KEEPALIVE_EXPIRY_S,
            ),
            transport=self._transport,
        )

    @contextmanager
    def _lease(self) -> Iterator[httpx.Client]:
        """The shared client for one request. `close()` waits for running requests, so shutdown
        never cuts off a response the server has already acted on.
        """
        with self._lock:
            if self._closed:
                raise ClientClosedError("Connection is closing for shutdown.")
            if self._http is None:
                self._http = self._new_http()
            client = self._http
            self._requests += 1
        try:
            yield client
        finally:
            with self._lock:
                self._requests -= 1
                done = self._take_closed_client()
            self._close_client(done)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            done = self._take_closed_client()
        self._close_client(done)

    def _take_closed_client(self) -> httpx.Client | None:
        if not self._closed or self._requests:
            return None
        client, self._http = self._http, None
        return client

    @staticmethod
    def _close_client(client: httpx.Client | None) -> None:
        if client is None:
            return
        with suppress(Exception):
            client.close()

    def _timeout(self, read_s: float | None) -> httpx.Timeout:
        return httpx.Timeout(read_s or self._read, connect=self._connect)

    @staticmethod
    def _raise_for(response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        code, detail, retryable = f"http_{response.status_code}", response.reason_phrase, False
        try:
            body = response.json()
            err = ErrorOut.model_validate(body)
            code, detail, retryable = err.error_code, err.detail, err.retryable
        except Exception:
            try:
                raw = response.json()
                if isinstance(raw, dict) and "detail" in raw:
                    detail = json.dumps(raw["detail"], ensure_ascii=False)[:300]
                    if isinstance(raw["detail"], dict) and "error_code" in raw["detail"]:
                        code = str(raw["detail"]["error_code"])
                        detail = str(raw["detail"].get("detail", detail))
            except Exception:
                detail = (response.text or detail)[:300]
        cls = RetryableApiError if (retryable or response.status_code >= 500) else ApiError
        raise cls(response.status_code, code, detail, retryable or response.status_code >= 500)

    def request(
        self, method: str, path: str, *, read_timeout_s: float | None = None, **kwargs: Any
    ) -> httpx.Response:
        with self._lease() as client:
            try:
                response = client.request(method, path, timeout=self._timeout(read_timeout_s), **kwargs)
            except httpx.TimeoutException as exc:
                raise TransportError(f"Timeout: {type(exc).__name__}") from exc
            except httpx.TransportError as exc:
                raise TransportError(f"{type(exc).__name__}: {exc}") from exc
        self._raise_for(response)
        return response

    def _get(self, path: str, model: type[M], **kw: Any) -> M:
        return _parse(model, self.request("GET", path, **kw).json())

    def health(self) -> HealthOut:
        # /health answers 200 in every state; the body says whether we may inspect.
        return self._get("/health", HealthOut)

    def health_live(self) -> bool:
        self.request("GET", "/health/live")
        return True

    def catalog(self) -> CatalogOut:
        return self._get("/catalog", CatalogOut)

    def put_catalog_mirror(self, data: bytes, client_seq: int | None = None) -> CatalogMirrorOut:
        """Store a closed SQLite copy of ``catalog.db`` on the workstation.
        ``422 invalid_catalog`` and ``413 too_large`` are ``ApiError``; ``503 storage_error``
        is retryable."""
        params = {"client_seq": client_seq} if client_seq is not None else None
        r = self.request(
            "PUT",
            "/catalog/mirror",
            content=data,
            params=params,
            headers={"Content-Type": "application/octet-stream"},
            read_timeout_s=60.0,
        )
        return _parse(CatalogMirrorOut, r.json())

    def catalog_mirror_info(self) -> CatalogMirrorOut:
        """The newest copy; ``ApiError`` 404 ``no_mirror`` if there is none."""
        return self._get("/catalog/mirror/info", CatalogMirrorOut)

    def get_catalog_mirror(self) -> tuple[bytes, int, str]:
        """Bytes, ``seq`` and sha256 (``X-Mirror-Seq``/``X-Mirror-Sha256``) of the newest copy;
        ``ApiError`` 404 ``no_mirror``. A missing header gives ``seq = -1`` or an empty checksum."""
        r = self.request("GET", "/catalog/mirror", read_timeout_s=60.0)
        try:
            seq = int(r.headers.get("X-Mirror-Seq", ""))
        except ValueError:
            seq = -1
        return r.content, seq, r.headers.get("X-Mirror-Sha256", "").strip().lower()

    def get_config(self) -> ConfigOut:
        return self._get("/config", ConfigOut)

    def put_config(self, config: StationConfig) -> ConfigOut:
        r = self.request("PUT", "/config", json=config.model_dump(mode="json"), read_timeout_s=60.0)
        return _parse(ConfigOut, r.json())

    def preview_policy(self, pool: PoolSettings) -> PolicyPreviewOut:
        r = self.request("POST", "/config/preview", json=pool.model_dump(mode="json"), read_timeout_s=60.0)
        return _parse(PolicyPreviewOut, r.json())

    def poweroff_station(self, reason: str = "", read_timeout_s: float = 3.0) -> PowerOffOut:
        """Ask the workstation to power off (GUI "Shut down"). 202 means the host has the
        request; ``503 poweroff_unavailable`` means it has no host side. ``workstation`` says
        whether it goes off (``off``) or stays on for a running training (``stays_on``)."""
        body = PowerOffIn(reason=reason).model_dump()
        r = self.request("POST", "/station/poweroff", json=body, read_timeout_s=read_timeout_s)
        return _parse(PowerOffOut, r.json())

    def create_inspection(self, body: InspectionCreate) -> InspectionCreated:
        r = self.request("PUT", f"/inspections/{body.inspection_id}", json=body.model_dump(mode="json"))
        return _parse(InspectionCreated, r.json())

    def put_shot(
        self, inspection_id: str, shot_index: int, kind: str, jpeg: bytes, read_timeout_s: float | None = None
    ) -> ShotResult:
        r = self.request(
            "PUT",
            f"/inspections/{inspection_id}/shots/{shot_index}",
            files={"image": (f"shot-{shot_index}.jpg", jpeg, "image/jpeg")},
            data={"kind": kind},
            read_timeout_s=read_timeout_s,
        )
        return _parse(ShotResult, r.json())

    def abort_inspection(self, inspection_id: str, reason: str) -> None:
        self.request("POST", f"/inspections/{inspection_id}/abort", json={"reason": reason})

    # Not used by the GUI (it shows no inspection log); kept for the API contract tests.
    def list_inspections(
        self, limit: int = 50, offset: int = 0, decision: str | None = None
    ) -> list[InspectionSummary]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if decision:
            params["decision"] = decision
        raw = self.request("GET", "/inspections", params=params).json()
        if isinstance(raw, dict):  # tolerate {"items": [...]}
            raw = raw.get("items", raw.get("inspections", []))
        try:
            return _SUMMARIES.validate_python(raw)
        except ValidationError as exc:
            raise IncompatibleError(_fields("InspectionSummary", exc)) from exc

    def get_inspection(self, inspection_id: str) -> dict[str, Any]:
        result: dict[str, Any] = self.request("GET", f"/inspections/{inspection_id}").json()
        return result

    def export_log(
        self,
        target: Path,
        *,
        since: str | None = None,
        until: str | None = None,
        since_seq: int | None = None,
        images: bool = True,
        on_progress: Callable[[int], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> int:
        """Stream `/log/export.zip` into `target` via a `.part` file. `since_seq` selects by log
        counter; older servers ignore it.
        """
        params: dict[str, Any] = {"images": "true" if images else "false"}
        if since_seq is not None:
            params["since_seq"] = since_seq
        if since:
            params["since"] = since
        if until:
            params["until"] = until
        part = target.with_name(target.name + ".part")
        written = 0
        try:
            with (
                self._lease() as client,
                client.stream(
                    "GET", "/log/export.zip", params=params, timeout=self._timeout(120.0)
                ) as response,
            ):
                if response.status_code >= 400:
                    response.read()
                    self._raise_for(response)
                with part.open("wb") as fh:
                    for chunk in response.iter_bytes(1 << 20):
                        if should_stop is not None and should_stop():
                            raise StationError("Export canceled")
                        fh.write(chunk)
                        written += len(chunk)
                        if on_progress is not None:
                            on_progress(written)
                    fh.flush()

                    os.fsync(fh.fileno())
            part.replace(target)
        except httpx.TimeoutException as exc:
            part.unlink(missing_ok=True)
            raise TransportError(f"Timeout during export: {exc}") from exc
        except httpx.TransportError as exc:
            part.unlink(missing_ok=True)
            raise TransportError(f"Connection lost during export: {exc}") from exc
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        return written

    def put_capture(
        self,
        capture_id: str,
        jpeg: bytes,
        *,
        class_id: int,
        exemplar: int,
        placement: int,
        index: int,
        kind: str,
        read_timeout_s: float | None = None,
    ) -> CaptureOut:
        r = self.request(
            "PUT",
            f"/captures/{capture_id}",
            files={"image": (f"{capture_id}.jpg", jpeg, "image/jpeg")},
            data={
                "class_id": str(class_id),
                "exemplar": str(exemplar),
                "placement": str(placement),
                "index": str(index),
                "kind": kind,
            },
            read_timeout_s=read_timeout_s,
        )
        return _parse(CaptureOut, r.json())

    def get_bytes(self, url: str) -> bytes:
        """GET a server-relative URL (e.g. ``CaptureOut.preview_url``)."""
        url = url.removeprefix(self.base_url)
        return self.request("GET", url, read_timeout_s=30.0).content

    def delete_capture(self, capture_id: str, *, read_timeout_s: float | None = None) -> None:
        try:
            self.request("DELETE", f"/captures/{capture_id}", read_timeout_s=read_timeout_s)
        except ApiError as exc:
            if exc.status != 404:  # already gone is fine
                raise

    def delete_class_captures(self, class_id: int) -> CaptureSetOut:
        """Re-teach: delete every capture of one class (409 ``training_running`` while a
        job uses them). Returns the (now empty) set."""
        r = self.request("DELETE", "/captures", params={"class_id": class_id}, read_timeout_s=60.0)
        return _parse(CaptureSetOut, r.json())

    def list_captures(self, class_id: int) -> CaptureSetOut:
        """How many images the server holds for a class, by exemplar."""
        return self._get("/captures", CaptureSetOut, params={"class_id": class_id})

    def capture_sets(self) -> CaptureSetsOut:
        """Every class with captures on the workstation: counts and fingerprint
        (compared with ``manifest.capture_sets`` of the active bundle)."""
        return self._get("/captures/sets", CaptureSetsOut)

    def factory_sprites(self, class_id: int) -> FactorySpritesOut:
        """The factory library's sprites of a class (pictures of parts without captures);
        a server without ``/sprites`` (404) yields none."""
        try:
            return self._get("/sprites", FactorySpritesOut, params={"class_id": class_id})
        except ApiError as exc:
            if exc.status == 404:
                return FactorySpritesOut(class_id=class_id)
            raise

    def models(self) -> ModelsOut:
        return self._get("/models", ModelsOut)

    def activate_model(self, bundle_id: str, reason: str = "") -> ModelsOut:
        r = self.request(
            "POST",
            f"/models/{bundle_id}/activate",
            json=ActivateIn(reason=reason).model_dump(),
            read_timeout_s=180.0,
        )
        return _parse(ModelsOut, r.json())

    def rollback_model(self) -> ModelsOut:
        r = self.request("POST", "/models/rollback", read_timeout_s=180.0)
        return _parse(ModelsOut, r.json())

    def training_health(self) -> HealthOut:
        return self._get("/training/health", HealthOut)

    def training_jobs(self) -> JobsOut:
        return self._get("/training/jobs", JobsOut)

    def create_job(self, body: JobCreate) -> JobState:
        r = self.request(
            "PUT",
            f"/training/jobs/{body.job_id}",
            json=body.model_dump(mode="json"),
            read_timeout_s=SLOW_TRAINING_TIMEOUT_S,
        )
        return _parse(JobState, r.json())

    def get_job(self, job_id: str) -> JobState:
        return self._get(f"/training/jobs/{job_id}", JobState)

    def cancel_job(self, job_id: str) -> JobState:
        """Answers within seconds; the job may still be ``running`` while it stops."""
        r = self.request("POST", f"/training/jobs/{job_id}/cancel", read_timeout_s=SLOW_TRAINING_TIMEOUT_S)
        return _parse(JobState, r.json())

    def resume_job(self, job_id: str) -> JobState:
        return _parse(JobState, self.request("POST", f"/training/jobs/{job_id}/resume").json())
