"""The HTTP interface through FastAPI's TestClient, with fake stages."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import NEW_CLASS
from fastapi.testclient import TestClient

from enaible2_core.station.api import ErrorOut, HealthOut, JobsOut, JobState

BODY = {
    "job_id": "job-00000001",
    "new_classes": [
        {"class_id": NEW_CLASS, "part_number": "100-003", "description": "M3x6 cylinder head screw"}
    ],
}


@pytest.fixture
def client(station: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    for key, value in {
        "PTRAIN_STATION_ROOT": str(station),
        "PTRAIN_FAKE_STAGES": "1",
        "PTRAIN_FAKE_STAGE_SECONDS": "0.02",
        "PTRAIN_MIN_FREE_GB": "0",
        "PTRAIN_STAGE_MIN_FREE_GB": "0",
    }.items():
        monkeypatch.setenv(key, value)
    from app.server import app

    with TestClient(app) as test_client:
        yield test_client


def _wait(client: TestClient, job_id: str, statuses: set[str]) -> dict:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        body = client.get(f"/jobs/{job_id}").json()
        if body["status"] in statuses:
            return body
        time.sleep(0.05)
    raise AssertionError(body)


def test_health_answers_and_names_what_is_missing(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    health = HealthOut.model_validate(response.json())
    assert health.service == "training"
    assert health.status == "degraded"  # no background images in the temporary station
    assert health.peers == {"registry": True, "datasets": False, "gpu": True}
    assert "no background images" in health.detail


def test_health_without_a_station_still_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PTRAIN_STATION_ROOT", str(tmp_path / "empty"))
    monkeypatch.setenv("PTRAIN_FAKE_STAGES", "0")
    from app.server import app

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = HealthOut.model_validate(response.json())
        assert body.status in {"degraded", "error"} and "no active bundle" in body.detail
        missing = client.put("/jobs/job-00000001", json=BODY)
        assert missing.status_code == 409
        assert ErrorOut.model_validate(missing.json()).error_code == "no_sam3_checkpoint"


def test_put_runs_a_job_to_a_candidate(client: TestClient) -> None:
    response = client.put("/jobs/job-00000001", json=BODY)
    assert response.status_code == 200
    first = JobState.model_validate(response.json())
    assert first.status in {"queued", "running"}
    again = client.put("/jobs/job-00000001", json=BODY)
    assert again.status_code == 200 and again.json()["job_id"] == "job-00000001"
    busy = client.put("/jobs/job-00000002", json=BODY | {"job_id": "job-00000002"})
    if busy.status_code == 409:
        assert busy.json()["error_code"] == "busy"
    final = _wait(client, "job-00000001", {"succeeded", "failed"})
    assert final["status"] == "succeeded", final["error"]
    assert final["candidate_bundle_id"] and all(final["gates"].values())
    jobs = JobsOut.model_validate(client.get("/jobs").json())
    assert jobs.current is None and jobs.recent[0].job_id == "job-00000001"
    log = client.get("/jobs/job-00000001/log", params={"tail": 5})
    assert log.status_code == 200 and log.headers["content-type"].startswith("text/plain")
    assert len(log.text.strip().splitlines()) <= 5
    assert "fake" in client.get("/jobs/job-00000001/log").text


def test_contract_errors(client: TestClient) -> None:
    # The base bundle knows class 1: reteaching is allowed, only the captures are missing.
    exists = client.put(
        "/jobs/job-00000003", json=BODY | {"job_id": "job-00000003", "new_classes": [{"class_id": 1}]}
    )
    assert exists.status_code == 409 and exists.json()["error_code"] == "captures_missing"
    missing = client.put(
        "/jobs/job-00000004", json=BODY | {"job_id": "job-00000004", "new_classes": [{"class_id": 90}]}
    )
    assert missing.status_code == 409 and missing.json()["error_code"] == "captures_missing"
    unknown = client.get("/jobs/nope-nope-nope")
    assert unknown.status_code == 404 and unknown.json()["error_code"] == "unknown_job"
    invalid = client.put("/jobs/job-00000005", json={"job_id": "job-00000005"})
    assert invalid.status_code == 422 and invalid.json()["error_code"] == "invalid"


def test_failed_job_resumes_over_http(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PTRAIN_FAKE_FAIL", "pool_fit")
    client.put("/jobs/job-00000001", json=BODY)
    failed = _wait(client, "job-00000001", {"failed", "succeeded"})
    assert failed["status"] == "failed" and "pool_fit" in failed["error"]
    assert client.post("/jobs/job-00000001/cancel").json()["status"] == "failed"
    monkeypatch.delenv("PTRAIN_FAKE_FAIL")
    assert client.post("/jobs/job-00000001/resume").status_code == 200
    assert _wait(client, "job-00000001", {"failed", "succeeded"})["status"] == "succeeded"
    again = client.post("/jobs/job-00000001/resume")
    assert again.status_code == 409 and again.json()["error_code"] == "not_resumable"


def test_polling_stays_out_of_the_access_log_but_actions_and_errors_stay() -> None:
    import logging

    from app.server import QuietPolling

    def record(method: str, path: str, status: int) -> logging.LogRecord:
        return logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            "",
            0,
            '%s - "%s %s HTTP/%s" %d',
            ("1.2.3.4", method, path, "1.1", status),
            None,
        )

    quiet = QuietPolling()
    assert not quiet.filter(record("GET", "/health", 200))
    assert not quiet.filter(record("GET", "/jobs", 200))
    assert quiet.filter(record("GET", "/health", 503))
    assert quiet.filter(record("POST", "/jobs/x/resume", 200))
    assert quiet.filter(record("GET", "/jobs/x/log", 200))
