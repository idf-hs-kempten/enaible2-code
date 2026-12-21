"""Forward `/training/*` to production-training; the GUI only talks to this service.

An unreachable training service is `503 training_unreachable`, an upstream 5xx becomes
`502 training_error`, an upstream 4xx is passed through.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from enaible2_core.station.api import JobsOut, JobState

logger = logging.getLogger("enaible.training_proxy")


class ProxyResponse:
    def __init__(self, status: int, content: bytes, media_type: str) -> None:
        self.status = status
        self.content = content
        self.media_type = media_type


class TrainingUnavailable(Exception):
    def __init__(self, status: int, error_code: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.error_code = error_code
        self.detail = detail


class TrainingProxy:
    def __init__(
        self,
        base_url: str | None,
        *,
        timeout_s: float = 5.0,
        slow_timeout_s: float = 30.0,
        transport: Any = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        timeout = httpx.Timeout(timeout_s, connect=min(2.0, timeout_s))
        # Creating a job hashes the base bundle (cold cache after a restart), a long log tail
        # is buffered, a cancel waits for the stage to stop: these get the longer timeout.
        self.slow_timeout = httpx.Timeout(slow_timeout_s, connect=min(2.0, timeout_s))
        self._client = httpx.Client(timeout=timeout, transport=transport) if self.base_url else None

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: dict[str, Any] | None = None,
        slow: bool = False,
    ) -> ProxyResponse:
        if self._client is None or self.base_url is None:
            raise TrainingUnavailable(503, "training_disabled", "PROD_TRAINING_URL is not set")
        url = f"{self.base_url}{path}"
        try:
            response = self._client.request(
                method,
                url,
                json=json_body,
                params=params,
                timeout=self.slow_timeout if slow else httpx.USE_CLIENT_DEFAULT,
            )
        except httpx.TimeoutException as error:
            raise TrainingUnavailable(
                503, "training_unreachable", f"training did not answer in time ({error})"
            ) from error
        except httpx.InvalidURL as error:  # not an HTTPError
            raise TrainingUnavailable(
                503, "training_unreachable", f"PROD_TRAINING_URL {self.base_url!r} is invalid: {error}"
            ) from error
        except httpx.HTTPError as error:
            raise TrainingUnavailable(
                503, "training_unreachable", f"training unreachable: {error}"
            ) from error
        media = response.headers.get("content-type", "application/json").split(";")[0]
        if response.status_code >= 500:
            text = response.text[:500]
            raise TrainingUnavailable(
                502, "training_error", f"training answered {response.status_code}: {text}"
            )
        return ProxyResponse(response.status_code, response.content, media)

    def reachable(self) -> bool:
        """Whether training answers `/health` with anything but a 5xx."""
        if self._client is None:
            return False
        try:
            return self.request("GET", "/health").status < 500
        except TrainingUnavailable:
            return False


def all_jobs(training: TrainingProxy) -> list[JobState] | None:
    """All jobs from training's `GET /jobs`; empty without training, `None` if it does not answer."""
    try:
        response = training.request("GET", "/jobs")
        if response.status != 200:
            return None
        body = JobsOut.model_validate_json(response.content)
    except TrainingUnavailable as error:
        return [] if error.error_code == "training_disabled" else None
    except ValueError:
        return None
    found = {job.job_id: job for job in body.recent}
    if body.current is not None:
        found[body.current.job_id] = body.current
    return list(found.values())


def active_job_classes(training: TrainingProxy) -> set[int] | None:
    """Classes of the running or queued job; `None` when training cannot tell."""
    try:
        response = training.request("GET", "/jobs")
        body = json.loads(response.content) if response.status == 200 else None
    except TrainingUnavailable as error:
        return set() if error.error_code == "training_disabled" else None
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    job = body.get("current") or {}
    if job.get("status") not in ("queued", "running"):
        return set()
    return {int(c["class_id"]) for c in job.get("new_classes", []) if "class_id" in c}
