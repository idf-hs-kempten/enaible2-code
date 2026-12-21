"""A fresh station without a model: teach-in works, the first candidate is activated automatically."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest

import app.service as service_module
from app import after_training
from enaible2_core.bundle import Registry
from enaible2_core.station.api import (
    CaptureOut,
    CaptureSetOut,
    CaptureSetsOut,
    ErrorOut,
    HealthOut,
    ModelsOut,
)
from enaible2_core.station.config import StationConfig
from enaible2_core.station.gpu import INFERENCE_LOCK, is_held
from tests.conftest import encode_jpg, make_bundle
from tests.test_capture_sprites import _part_image
from tests.test_training_exclusive import FakeTraining, wait_for


@pytest.fixture(autouse=True)
def fast_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "LOADER_TICK_S", 0.05)
    monkeypatch.setattr(after_training, "FOLLOW_UP_RETRY_S", 0.1)


@pytest.fixture
def station(tmp_path: Path) -> Path:
    root = tmp_path / "station"
    (root / "models").mkdir(parents=True)
    return root


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    path = tmp_path / "sam3.pt"
    path.write_bytes(b"not really sam3")
    return path


def health(client: Any) -> HealthOut:
    return HealthOut.model_validate(client.get("/health").json())


def put(
    client: Any, capture_id: str, *, index: int = 0, kind: str = "still", image: bytes | None = None
) -> Any:
    return client.put(
        f"/captures/{capture_id}",
        files={"image": ("c.jpg", image or _part_image(), "image/jpeg")},
        data={"class_id": 90, "exemplar": 0, "placement": 0, "index": index, "kind": kind},
    )


def idle_training() -> httpx.MockTransport:
    return httpx.MockTransport(lambda _r: httpx.Response(200, json={"current": None, "recent": []}))


def test_without_a_model_health_says_what_to_do(make_client: Any) -> None:
    client = make_client(wait=False, training_url="off")
    service = client.app.state.service
    wait_for(lambda: service.host.no_model, what="no-model state")
    state = health(client)
    assert state.status == "error" and not state.ready
    assert "no model installed" in state.detail and "PROD_SAM3_CHECKPOINT" in state.detail
    assert client.get("/health/live").json() == {"ok": True}
    assert ModelsOut.model_validate(client.get("/models").json()).bundles == []


def test_captures_without_checkpoint_say_why(make_client: Any) -> None:
    client = make_client(wait=False, training_url="off")
    wait_for(lambda: client.app.state.service.host.no_model, what="no-model state")
    response = put(client, "cap-0001")
    assert response.status_code == 503
    assert "PROD_SAM3_CHECKPOINT" in ErrorOut.model_validate(response.json()).detail


def test_teach_in_works_with_sam3_only(
    make_client: Any, controller: Any, checkpoint: Path, station: Path
) -> None:
    client = make_client(wait=False, sam3_checkpoint=checkpoint, transport=idle_training())
    service = client.app.state.service
    wait_for(lambda: service.host.segmenter is not None, what="SAM3 segmenter")
    assert "segmented with SAM3 only" in health(client).detail
    controller.scenario = lambda _img: [2]
    controller.mask_rect = (83, 118, 98, 223)

    still = put(client, "cap-0001")
    assert still.status_code == 200, still.text
    out = CaptureOut.model_validate(still.json())
    assert out.n_detections == 1 and out.sprite_note == ""
    shake = CaptureOut.model_validate(put(client, "cap-0002", index=1, kind="shake").json())
    assert shake.kind == "shake" and shake.sprite_note == ""
    sidecar = (station / "data" / "captures" / "90" / "cap-0001.json").read_text()
    assert '"bundle_id": null' in sidecar and '"superclass": "screw"' in sidecar

    listed = CaptureSetOut.model_validate(client.get("/captures", params={"class_id": 90}).json())
    assert [c.capture_id for c in listed.captures] == ["cap-0001", "cap-0002"]
    sets = CaptureSetsOut.model_validate(client.get("/captures/sets").json()).sets
    assert [(s.class_id, s.n_images, s.n_with_detections) for s in sets] == [(90, 2, 2)]
    assert client.get(out.thumb_url).status_code == 200
    assert client.get(out.preview_url).status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(client.get("/captures/export.zip").content))
    assert "manifest.json" in archive.namelist()

    assert client.delete("/captures/cap-0002").status_code == 204
    assert client.delete("/captures", params={"class_id": 90}).json()["n_images"] == 0
    assert controller.loads == [], "no bundle was ever loaded"


def test_a_training_job_can_be_created_without_a_model(
    make_client: Any, controller: Any, checkpoint: Path
) -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"current": None, "recent": []})

    client = make_client(wait=False, sam3_checkpoint=checkpoint, transport=httpx.MockTransport(handler))
    wait_for(lambda: client.app.state.service.host.segmenter is not None, what="SAM3 segmenter")
    for n in range(StationConfig().teach.images_total):
        assert put(client, f"cap-{n:04d}", index=n, image=encode_jpg()).status_code == 200
    assert client.get("/training/health").status_code == 200
    job = {"job_id": "job-first-01", "new_classes": [{"class_id": 90, "part_number": "100-090"}]}
    response = client.put("/training/jobs/job-first-01", json=job)
    assert response.status_code == 200, response.text
    assert ("PUT", "/jobs/job-first-01") in seen


def test_a_broken_checkpoint_is_reported_and_retried(
    make_client: Any, controller: Any, checkpoint: Path
) -> None:
    controller.fail_segmenter = True
    client = make_client(wait=False, sam3_checkpoint=checkpoint, training_url="off")
    service = client.app.state.service
    wait_for(lambda: service.host.segmenter_error is not None, what="segmenter error")
    assert any("cannot be loaded" in w for w in health(client).warnings)
    assert put(client, "cap-0001").status_code == 503
    controller.fail_segmenter = False
    wait_for(lambda: service.host.segmenter is not None, timeout=15, what="segmenter after retry")
    assert put(client, "cap-0001").status_code == 200


def test_the_first_trained_candidate_is_activated_and_replaces_the_segmenter(
    make_client: Any, controller: Any, checkpoint: Path, station: Path, tmp_path: Path
) -> None:
    candidate = make_bundle(station / "models", tmp_path, seed=1, label="first model")
    training = FakeTraining(tmp_path)
    training.job("job-first-01", "succeeded", 1, candidate)
    client = make_client(
        wait=False, sam3_checkpoint=checkpoint, transport=httpx.MockTransport(training.handler)
    )
    service = client.app.state.service
    wait_for(lambda: service.host.loaded is not None, what="first model")
    assert Registry(station / "models").active_id() == candidate
    wait_for(lambda: service.host.segmenter is None, what="segmenter closed")
    assert controller.segmenters == [] or all(s.closed for s in controller.segmenters)
    wait_for(lambda: health(client).status == "ready", what="ready")
    auto = ModelsOut.model_validate(client.get("/models").json()).auto_activation
    assert auto is not None and auto.outcome == "activated" and auto.job_id == "job-first-01"


def test_a_bundle_activated_by_hand_replaces_the_segmenter(
    make_client: Any, controller: Any, checkpoint: Path, station: Path, tmp_path: Path
) -> None:
    client = make_client(wait=False, sam3_checkpoint=checkpoint, training_url="off")
    service = client.app.state.service
    wait_for(lambda: service.host.segmenter is not None, what="SAM3 segmenter")
    segmenter = service.host.segmenter
    bundle_id = make_bundle(station / "models", tmp_path, seed=2, label="by hand")
    response = client.post(f"/models/{bundle_id}/activate", json={"reason": "first model"})
    assert response.status_code == 200, response.text
    assert segmenter.closed and service.host.segmenter is None
    assert service.host.loaded is not None and service.host.loaded.bundle.bundle_id == bundle_id


def test_the_segmenter_gives_the_gpu_to_training(
    make_client: Any, controller: Any, checkpoint: Path, tmp_path: Path
) -> None:
    locks = tmp_path / "gpu-shared"
    locks.mkdir()
    training = FakeTraining(locks)
    client = make_client(
        wait=False,
        sam3_checkpoint=checkpoint,
        gpu_dir=locks,
        transport=httpx.MockTransport(training.handler),
    )
    service = client.app.state.service
    wait_for(lambda: service.host.segmenter is not None, what="SAM3 segmenter")
    assert is_held(locks / INFERENCE_LOCK)
    first = service.host.segmenter
    training.take()
    try:
        assert first.closed and service.host.segmenter is None
        assert put(client, "cap-0001").status_code == 409
        assert health(client).inspection_blocked == "training"
    finally:
        training.release()
    wait_for(lambda: service.host.segmenter is not None, timeout=15, what="segmenter after training")


def test_a_first_candidate_failing_its_smoke_test_leaves_the_station_without_a_model(
    make_client: Any, controller: Any, checkpoint: Path, station: Path, tmp_path: Path
) -> None:
    candidate = make_bundle(station / "models", tmp_path, seed=1, label="first model")
    training = FakeTraining(tmp_path)
    training.job("job-first-01", "succeeded", 1, candidate)
    controller.fail_smoke, controller.smoke_fails_after = True, 0
    client = make_client(
        wait=False, sam3_checkpoint=checkpoint, transport=httpx.MockTransport(training.handler)
    )
    service = client.app.state.service
    wait_for(lambda: service.after_training.auto_activation is not None, what="automatic activation")
    auto = service.after_training.auto_activation
    assert auto.outcome == "failed" and "no model is active yet" in auto.detail
    assert Registry(station / "models").active_id() is None
    time.sleep(0.5)  # a few loader passes: the failed model must not be loaded anyway
    assert service.host.loaded is None and service.host.no_model
    wait_for(lambda: service.host.segmenter is not None, timeout=15, what="SAM3 for captures again")
    assert put(client, "cap-0001").status_code == 200, "captures still work without a model"
    client.__exit__(None, None, None)

    again = make_client(
        wait=False, sam3_checkpoint=checkpoint, transport=httpx.MockTransport(training.handler)
    )
    service = again.app.state.service
    wait_for(lambda: service.host.no_model, what="no-model mode after restart")
    restored = service.after_training.auto_activation
    assert restored is not None and restored.outcome == "failed", "from activations.jsonl"
    assert "no model is active yet" in restored.detail
    assert Registry(station / "models").active_id() is None
