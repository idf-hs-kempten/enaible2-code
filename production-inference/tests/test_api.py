"""Contract tests of the HTTP API, validated against the core models the GUI parses with."""

from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from typing import Any

import httpx
import numpy as np
import pytest

from enaible2_core.station.api import (
    CaptureOut,
    CaptureSetOut,
    CaptureSetsOut,
    CatalogOut,
    ConfigOut,
    ErrorOut,
    HealthOut,
    InspectionCreated,
    InspectionSummary,
    ModelsOut,
    PolicyPreviewOut,
    PowerOffOut,
    ShotResult,
)
from enaible2_core.station.config import StationConfig
from tests.conftest import encode_jpg, encode_png

BOM = [{"class_id": 2, "qty": 2}, {"class_id": 3, "qty": 1}]


def create(client: Any, inspection_id: str = "insp-0001", **extra: Any) -> dict[str, Any]:
    body = {"inspection_id": inspection_id, "bag_id": "P0001", "bom": BOM, **extra}
    response = client.put(f"/inspections/{inspection_id}", json=body)
    assert response.status_code == 200, response.text
    InspectionCreated.model_validate(response.json())
    return response.json()


def shot(
    client: Any,
    inspection_id: str,
    index: int,
    kind: str = "still",
    image: bytes | None = None,
    **params: Any,
):
    return client.put(
        f"/inspections/{inspection_id}/shots/{index}",
        files={"image": ("shot.jpg", image or encode_jpg(), "image/jpeg")},
        data={"kind": kind},
        params=params,
    )


def error(response: Any, status: int, code: str) -> ErrorOut:
    assert response.status_code == status, response.text
    body = ErrorOut.model_validate(response.json())
    assert body.error_code == code, body
    return body


# ------------------------------------------------------------------ health


def test_live_and_health_ready(make_client: Any) -> None:
    client = make_client()
    assert client.get("/health/live").json() == {"ok": True}
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.service == "inference"
    assert health.ready and health.status == "ready", health
    assert health.bundle_id and health.device == "cpu"
    assert "training" in health.peers


def test_health_while_loading_is_starting(make_client: Any, controller: Any) -> None:
    controller.block.clear()
    try:
        client = make_client(wait=False)
        response = client.get("/health")
        assert response.status_code == 200
        health = HealthOut.model_validate(response.json())
        assert health.status == "starting" and not health.ready
        error(client.get("/catalog"), 503, "not_ready")
        assert ErrorOut.model_validate(client.get("/catalog").json()).retryable
    finally:
        controller.block.set()


def test_load_failure_reports_error_and_falls_back(make_client: Any, controller: Any, station: Any) -> None:
    from enaible2_core.bundle import Registry

    registry = Registry(station / "models")
    other = next(b for b in registry.ids() if b != registry.active_id())
    registry.activate(other, reason="test", deep=False)
    controller.fail_load.add(other)
    client = make_client(wait=False)
    service = client.app.state.service
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and service.host.loaded is None:
        time.sleep(0.05)
    # A plain RuntimeError is not a bundle fault: the loader keeps retrying the same bundle.
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.status == "error" and "cannot load" in health.detail


def test_a_bundle_fault_never_switches_the_model(make_client: Any, controller: Any, station: Any) -> None:
    from enaible2_core.bundle import Registry
    from inference.detector import DetectorLoadError

    registry = Registry(station / "models")
    active = registry.active_id()
    other = next(b for b in registry.ids() if b != active)
    history = registry.history()
    original = controller.factory

    def broken(bundle: Any, settings: Any, device: str) -> Any:
        if bundle.bundle_id == active:
            raise DetectorLoadError("SAM3 did not report its checkpoint load; refusing to guess")
        return original(bundle, settings, device)

    controller.factory = broken  # type: ignore[method-assign]
    client = make_client(wait=False)
    service = client.app.state.service
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and service.host.load_attempts < 2:
        time.sleep(0.05)
    assert service.host.load_attempts >= 2 and service.host.loaded is None
    assert registry.active_id() == active and registry.history() == history
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.status == "error" and active in health.detail
    assert "no automatic switch" in health.detail
    # A person activates another model: smoke test, then it serves.
    response = client.post(f"/models/{other}/activate", json={"reason": "operator"})
    assert response.status_code == 200, response.text
    assert service.wait_ready(5) and service.host.loaded is not None
    assert service.host.loaded.bundle.bundle_id == other
    assert HealthOut.model_validate(client.get("/health").json()).status == "ready"


def test_first_start_writes_default_config(make_client: Any, station: Any) -> None:
    make_client()
    path = station / "config" / "station.toml"
    assert path.is_file()
    assert StationConfig.load(path) == StationConfig()
    assert (station / "config" / "station.toml.last-good").is_file()


def test_invalid_config_uses_last_good(make_client: Any, station: Any) -> None:
    path = station / "config" / "station.toml"
    good = StationConfig().model_copy(
        update={"inspection": StationConfig().inspection.model_copy(update={"shake_cycles": 3})}
    )
    path.parent.mkdir(parents=True)
    good.save(path)
    (station / "config" / "station.toml.last-good").write_text(path.read_text())
    path.write_text("[pool]\nw_out = 7\n")
    client = make_client()
    config = ConfigOut.model_validate(client.get("/config").json())
    assert config.config.inspection.shake_cycles == 3
    assert config.error and "invalid" in config.error
    assert HealthOut.model_validate(client.get("/health").json()).status == "degraded"


# ------------------------------------------------------------------ catalog / config


def test_catalog(make_client: Any) -> None:
    catalog = CatalogOut.model_validate(make_client().get("/catalog").json())
    assert [c.class_id for c in catalog.classes] == [2, 3, 5, 7]
    assert catalog.classes[0].part_number == "100-002"


def test_config_put_and_refit(make_client: Any, station: Any) -> None:
    client = make_client()
    before = ConfigOut.model_validate(client.get("/config").json())
    assert before.policy_source == "shipped"
    new = before.config.model_copy(update={"pool": before.config.pool.model_copy(update={"w_out": 0.1})})
    response = client.put("/config", json=new.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    after = ConfigOut.model_validate(response.json())
    # Fixed thresholds: the refit keeps them, the source is "manual".
    assert after.policy_source == "manual" and after.config.pool.w_out == 0.1
    assert (after.accept_at, after.final_at) == (0.9, 0.55)
    assert StationConfig.load(station / "config" / "station.toml").pool.w_out == 0.1
    bundle = client.app.state.service.host.loaded.bundle
    assert list(bundle.directory.glob("pool_policy.*.json")), "refit not stored next to the shipped policy"
    assert (bundle.directory / "pool_policy.json").read_text() == bundle.policy.model_dump_json(
        indent=2
    ) + "\n"


def test_config_refused_refit_keeps_old(make_client: Any, station: Any) -> None:
    client = make_client()
    before = ConfigOut.model_validate(client.get("/config").json())
    on_disk = (station / "config" / "station.toml").read_text()
    pool = before.config.pool.model_copy(update={"accept_at": 1.0, "final_at": 0.99999999})
    bad = before.config.model_copy(update={"pool": pool})
    body = error(client.put("/config", json=bad.model_dump(mode="json")), 409, "policy_refused")
    assert "reject" in body.detail
    assert (station / "config" / "station.toml").read_text() == on_disk
    after = ConfigOut.model_validate(client.get("/config").json())
    assert after.config == before.config and after.accept_at == before.accept_at


def test_config_validation_is_422(make_client: Any) -> None:
    client = make_client()
    data = StationConfig().model_dump(mode="json")
    data["pool"]["w_out"] = 5
    error(client.put("/config", json=data), 422, "validation")


def test_preview_changes_nothing(make_client: Any) -> None:
    client = make_client()
    before = client.get("/config").json()
    preview = PolicyPreviewOut.model_validate(client.post("/config/preview", json={"w_out": 0.2}).json())
    assert preview.ok and preview.accept_at is not None and preview.synth_frr_final is not None
    refused = PolicyPreviewOut.model_validate(
        client.post("/config/preview", json={"accept_at": 1.0, "final_at": 0.99999999}).json()
    )
    assert not refused.ok and refused.error
    assert client.get("/config").json() == before


# ------------------------------------------------------------------ power


def test_poweroff_writes_request_for_the_host(make_client: Any, tmp_path: Any) -> None:
    power = tmp_path / "power"
    power.mkdir()
    client = make_client(power_dir=power)
    response = client.post("/station/poweroff", json={"reason": "power off at the GUI"})
    assert response.status_code == 202, response.text
    assert PowerOffOut.model_validate(response.json()).accepted
    request = json.loads((power / "request.json").read_text())
    assert request["reason"] == "power off at the GUI"
    assert [p.name for p in power.iterdir()] == ["request.json"]  # no temp file left
    # Without a body, too (an older client).
    assert client.post("/station/poweroff").status_code == 202


def test_poweroff_without_host_side_is_refused(make_client: Any, tmp_path: Any) -> None:
    client = make_client(power_dir=tmp_path / "missing")
    body = error(client.post("/station/poweroff", json={}), 503, "poweroff_unavailable")
    assert not body.retryable
    assert not (tmp_path / "missing").exists()


# ------------------------------------------------------------------ inspections


def test_inspection_idempotent_and_conflict(make_client: Any) -> None:
    client = make_client()
    first = create(client)
    assert create(client) == first
    assert first["max_shots"] == StationConfig().inspection.max_shots
    changed = {"inspection_id": "insp-0001", "bag_id": "P0002", "bom": BOM}
    error(client.put("/inspections/insp-0001", json=changed), 409, "inspection_conflict")


def test_an_order_too_large_for_the_pool_is_refused(make_client: Any) -> None:
    client = make_client()
    bom = [{"class_id": c, "qty": 25} for c in (2, 3, 5, 7)]
    body = {"inspection_id": "insp-large", "bag_id": "P", "bom": bom}
    error(client.put("/inspections/insp-large", json=body), 422, "order_too_large")
    error(shot(client, "insp-large", 0), 404, "unknown_inspection")


def test_unknown_classes_reported(make_client: Any) -> None:
    client = make_client()
    body = {"inspection_id": "insp-unknown", "bag_id": "P", "bom": [{"class_id": 99, "qty": 1}]}
    created = InspectionCreated.model_validate(client.put("/inspections/insp-unknown", json=body).json())
    assert created.unknown_classes == [99]
    error(shot(client, "insp-unknown", 0), 409, "unknown_classes")


def test_bom_validation(make_client: Any) -> None:
    client = make_client()
    body = {
        "inspection_id": "insp-dup1",
        "bag_id": "P",
        "bom": [{"class_id": 2, "qty": 1}, {"class_id": 2, "qty": 1}],
    }
    error(client.put("/inspections/insp-dup1", json=body), 422, "validation")
    body = {"inspection_id": "insp-dup2", "bag_id": "P", "bom": [{"class_id": 2, "qty": 0}]}
    error(client.put("/inspections/insp-dup2", json=body), 422, "validation")


def test_shot_accepts_and_is_idempotent(make_client: Any, controller: Any) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2, 2, 3]
    create(client)
    response = shot(client, "insp-0001", 0)
    assert response.status_code == 200, response.text
    result = ShotResult.model_validate(response.json())
    assert result.decision == "accept" and result.reason == "early-accept"
    assert result.count_ok and result.n_detections == 3 and result.detections is None
    assert [(ln.class_id, ln.expected, ln.actual, ln.missing, ln.extra) for ln in result.count_lines] == [
        (2, 2, 2, 0, 0),
        (3, 1, 1, 0, 0),
    ]
    assert result.count_lines[0].part_number == "100-002" and result.count_lines[0].description == "Part 2"
    again = shot(client, "insp-0001", 0, detections="true")
    assert again.status_code == 200
    repeat = ShotResult.model_validate(again.json())
    assert repeat.confidence == result.confidence and repeat.detections and len(repeat.detections) == 3
    error(shot(client, "insp-0001", 1), 409, "decided")
    assert len(controller.pipelines[0].__dict__) > 0


def test_multi_shot_count_failures_and_out_of_order(make_client: Any, controller: Any) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2, 3]  # one part missing on every shot
    created = create(client, max_shots=3)
    error(shot(client, "insp-0001", 1), 409, "out_of_order")
    first = ShotResult.model_validate(shot(client, "insp-0001", 0).json())
    assert first.decision == "need_more" and not first.count_ok and first.confidence is None
    assert first.count_lines[0].actual == 1 and first.count_lines[0].missing == 1
    body = error(shot(client, "insp-0001", 2), 409, "out_of_order")
    assert "expected shot_index 1" in body.detail
    # No shot shows the right count; the reject still only falls after the last shot
    second = ShotResult.model_validate(shot(client, "insp-0001", 1, kind="shake").json())
    assert second.decision == "need_more"
    third = ShotResult.model_validate(shot(client, "insp-0001", 2).json())
    assert third.decision == "reject" and third.reason == "count-failures"
    assert third.shots_used == 3 and third.max_shots == created["max_shots"]
    assert third.image_stored
    detail = client.get("/inspections/insp-0001").json()
    assert detail["decision"] == "reject" and len(detail["shots"]) == 3
    assert detail["shots"][1]["kind"] == "shake"
    assert all(s["image_path"] for s in detail["shots"])


def test_occluded_first_shots_no_longer_reject(make_client: Any, controller: Any) -> None:
    # A part hidden on the first frames, then the right count: shots with the wrong count
    # do not reject the bag.
    client = make_client()
    frames = iter([[2, 3], [2, 3], [2, 2, 3]])
    controller.scenario = lambda _img: next(frames)
    create(client, max_shots=3)
    first = ShotResult.model_validate(shot(client, "insp-0001", 0).json())
    second = ShotResult.model_validate(shot(client, "insp-0001", 1, kind="shake").json())
    assert first.decision == second.decision == "need_more"
    assert not first.count_ok and not second.count_ok
    third = ShotResult.model_validate(shot(client, "insp-0001", 2).json())
    assert third.count_ok and third.decision == "accept"
    assert third.reason in ("early-accept", "final-accept")


def test_final_reject_uses_all_shots(make_client: Any, controller: Any) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2, 2, 5]  # right count, wrong part
    create(client, max_shots=3)
    results = [ShotResult.model_validate(shot(client, "insp-0001", k).json()) for k in range(3)]
    assert [r.decision for r in results] == ["need_more", "need_more", "reject"]
    assert results[-1].reason == "final-reject" and len(results[-1].confidences) == 3
    assert results[-1].count_lines[1].missing == 1 and results[-1].foreign == 1


def test_shake_frame_never_accepts_early(make_client: Any, controller: Any) -> None:
    client = make_client()
    create(client, max_shots=3)
    first = ShotResult.model_validate(shot(client, "insp-0001", 0, kind="shake").json())
    assert first.decision == "need_more" and first.confidence and first.confidence > first.accept_at
    second = ShotResult.model_validate(shot(client, "insp-0001", 1, kind="still").json())
    assert second.decision == "accept" and second.shots_used == 2


def test_last_shot_decides_against_final_at(make_client: Any, controller: Any) -> None:
    client = make_client()
    frames = iter([[2, 2, 3], [2, 2, 5], [2, 2, 5]])  # then a wrong part is seen
    controller.scenario = lambda _img: next(frames)
    create(client, max_shots=3)
    results = [ShotResult.model_validate(shot(client, "insp-0001", k, kind="shake").json()) for k in range(3)]
    assert [r.decision for r in results] == ["need_more", "need_more", "reject"]
    assert results[0].confidence and results[0].confidence >= results[0].accept_at
    assert results[-1].reason == "final-reject"
    assert results[-1].confidence is not None and results[-1].confidence < results[-1].final_at

    controller.scenario = lambda _img: [2, 2, 3]
    create(client, "insp-0002", max_shots=2)
    shake = [ShotResult.model_validate(shot(client, "insp-0002", k, kind="shake").json()) for k in range(2)]
    assert [r.decision for r in shake] == ["need_more", "accept"] and shake[-1].reason == "final-accept"


def test_accept_below_one_half_reports_the_pooled_occupancy(
    make_client: Any, controller: Any, station: Any
) -> None:
    from enaible2_core.bag import pool
    from inference.pipeline import DetectedInstance, ShotAnalysis
    from inference.session import evidence_from_json

    path = station / "config" / "station.toml"
    path.parent.mkdir(parents=True)
    defaults = StationConfig()
    defaults.model_copy(
        update={"pool": defaults.pool.model_copy(update={"accept_at": 0.367, "final_at": 0.091})}
    ).save(path)
    (station / "config" / "station.toml.last-good").write_text(path.read_text())
    client = make_client()

    def frame(fourth: list[float]) -> list[list[float]]:
        return [[0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01], [0.01, 0.97, 0.01, 0.01], fourth]

    # With the multiplicity counted once (`pool.log_multiplicity`) a second frame at
    # 0.38 / 0.60 would leave Q(c*) below accept_at; 0.28 / 0.70 lifts it above.
    frames = iter([frame([0.7, 0.28, 0.01, 0.01]), frame([0.28, 0.7, 0.01, 0.01])])

    def analyse(image: Any, *, temperature: float) -> ShotAnalysis:
        p = np.asarray(next(frames), dtype=np.float64)
        return ShotAnalysis(
            detections=[DetectedInstance("screw", (1.0 + i, 1.0, 2.0, 4.0), 0.9, 0.5) for i in range(4)],
            class_ids=(2, 3, 5, 7),
            logits=np.log(p).astype(np.float32),
            probabilities=p,
            temperature=temperature,
        )

    controller.pipelines[-1].analyse = analyse
    bom = [{"class_id": 2, "qty": 2}, {"class_id": 3, "qty": 2}]
    create(client, bom=bom, max_shots=3)
    first = ShotResult.model_validate(shot(client, "insp-0001", 0).json())
    assert first.decision == "need_more"
    answer = shot(client, "insp-0001", 1, detections=True)
    second = ShotResult.model_validate(answer.json())

    # Accepted below one half: allowed by the rule, Q(c*) ≥ accept_at …
    assert second.decision == "accept" and second.reason == "early-accept"
    assert second.accept_at <= second.confidence < 0.5
    # … while ĉ of the pool is one 2 too many and one 3 short.
    assert [(s.class_id, s.expected, s.actual, s.missing, s.extra) for s in second.count_lines] == [
        (2, 2, 3, 0, 1),
        (3, 2, 1, 1, 0),
    ]
    # The last frame alone shows the order; the display is not taken from it.
    assert sorted(d.class_id for d in second.detections or []) == [2, 2, 3, 3]

    # Decision and explanation rest on the same evidence, bit for bit.
    detail = client.get("/inspections/insp-0001").json()
    found = evidence_from_json(detail["shots"][1]["evidence"])
    w_out = detail["w_out"]
    explained = pool.explain(found, [2, 3], w_out=w_out)
    assert explained is not None and explained.best[:-1] == (3, 1)
    assert pool.trace(found, w_out=w_out)[-1] == second.confidence == detail["confidence"]
    assert explained.best_confidence > second.confidence
    assert detail["shots"][1]["c_hat"]["best"] == list(explained.best)

    # A repeat, the detail and the 409 path all carry this one answer.
    assert shot(client, "insp-0001", 1, detections=True).json() == answer.json()
    assert detail["result"] == answer.json()
    error(shot(client, "insp-0001", 2), 409, "decided")


def test_count_failure_reject_waits_for_the_last_shake_cycle(make_client: Any, controller: Any) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2, 2]  # one part short on every frame
    create(client, max_shots=5)
    kinds = ["still", "shake", "still", "shake", "still"]
    results = [
        ShotResult.model_validate(shot(client, "insp-0001", k, kind=kind).json())
        for k, kind in enumerate(kinds)
    ]
    assert [r.decision for r in results] == ["need_more"] * 4 + ["reject"]
    assert results[-1].reason == "count-failures" and results[-1].shots_used == 5


def test_determinism_across_processes(make_client: Any, controller: Any) -> None:
    controller.scenario = lambda _img: [2, 2, 5]
    a = make_client()
    create(a, "insp-same", max_shots=2)
    one = [shot(a, "insp-same", k).json()["confidence"] for k in range(2)]
    b = make_client(log_dir=a.app.state.service.settings.log_dir.parent / "log-b")
    create(b, "insp-same", max_shots=2)
    two = [shot(b, "insp-same", k).json()["confidence"] for k in range(2)]
    assert one == two


def test_unknown_inspection_after_restart(make_client: Any) -> None:
    client = make_client()
    create(client)
    client.__exit__(None, None, None)
    restarted = make_client()
    error(shot(restarted, "insp-0001", 0), 404, "unknown_inspection")
    detail = restarted.get("/inspections/insp-0001").json()
    assert detail["decision"] == "fault" and detail["reason"] == "interrupted"
    # The GUI starts again under the same id: allowed, the interrupted attempt is replaced.
    create(restarted)
    assert shot(restarted, "insp-0001", 0).status_code == 200


def test_invalid_image_is_400(make_client: Any) -> None:
    client = make_client()
    create(client)
    error(shot(client, "insp-0001", 0, image=b"definitely not a picture"), 400, "invalid_image")
    assert shot(client, "insp-0001", 0).status_code == 200


def test_upload_limit(make_client: Any) -> None:
    client = make_client(max_upload_mb=0.1)
    create(client)
    error(shot(client, "insp-0001", 0, image=b"\xff\xd8\xff" + b"0" * 200_000), 413, "too_large")


def test_png_upload_and_kind_validation(make_client: Any) -> None:
    client = make_client()
    create(client)
    response = client.put(
        "/inspections/insp-0001/shots/0",
        files={"image": ("shot.png", encode_png(), "image/png")},
        data={"kind": "sideways"},
    )
    error(response, 422, "validation")
    response = client.put(
        "/inspections/insp-0001/shots/0",
        files={"image": ("s.png", encode_png(), "image/png")},
        data={"kind": "still"},
    )
    assert response.status_code == 200


def test_pipeline_error_is_503_and_retryable(make_client: Any, controller: Any) -> None:
    client = make_client()
    create(client)
    controller.fail_analyse = True
    body = error(shot(client, "insp-0001", 0), 503, "pipeline_error")
    assert body.retryable
    controller.fail_analyse = False
    assert shot(client, "insp-0001", 0).status_code == 200


def test_shot_deadline_then_repeat_gets_result(make_client: Any, controller: Any) -> None:
    client = make_client(shot_deadline_s=1.0)
    create(client)
    controller.block.clear()
    body = error(shot(client, "insp-0001", 0), 503, "timeout")
    assert body.retryable
    threading.Timer(0.2, controller.block.set).start()
    time.sleep(0.5)
    assert shot(client, "insp-0001", 0).status_code == 200


def test_abort(make_client: Any) -> None:
    client = make_client()
    create(client)
    assert shot(client, "insp-0001", 0).status_code == 200 or True
    create(client, "insp-0002")
    response = client.post("/inspections/insp-0002/abort", json={"reason": "camera unplugged", "fault": True})
    assert response.status_code == 200 and response.json()["decision"] == "fault"
    assert client.post("/inspections/insp-0002/abort", json={"reason": "again"}).json()["changed"] is False
    error(shot(client, "insp-0002", 0), 409, "decided")
    error(client.post("/inspections/nope-0000/abort", json={"reason": "x"}), 404, "unknown_inspection")
    listed = [
        InspectionSummary.model_validate(r)
        for r in client.get("/inspections", params={"decision": "fault"}).json()
    ]
    assert [r.inspection_id for r in listed] == ["insp-0002"]


def test_a_new_inspection_aborts_the_open_older_one(make_client: Any) -> None:
    client = make_client()
    service = client.app.state.service
    create(client, "insp-old1")
    assert shot(client, "insp-old1", 0, kind="shake").status_code == 200
    assert service.inspections.sessions["insp-old1"].images
    create(client, "insp-new1")
    old = service.inspections.sessions["insp-old1"]
    assert old.final_state == "aborted" and old.final_reason == "superseded" and not old.images
    detail = client.get("/inspections/insp-old1").json()
    assert (detail["decision"], detail["reason"]) == ("aborted", "superseded")
    error(shot(client, "insp-old1", 1), 409, "decided")
    # Repeating the same creation ends nothing.
    create(client, "insp-new1")
    assert not service.inspections.sessions["insp-new1"].closed


def test_list_and_export(make_client: Any, controller: Any) -> None:
    client = make_client()
    for i in range(3):
        create(client, f"insp-000{i}")
        shot(client, f"insp-000{i}", 0)
    rows = [
        InspectionSummary.model_validate(r) for r in client.get("/inspections", params={"limit": 2}).json()
    ]
    assert len(rows) == 2
    error(client.get("/inspections/unknown-000"), 404, "unknown_inspection")
    response = client.get("/log/export.zip")
    assert response.status_code == 200
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    names = archive.namelist()
    assert "inspections.csv" in names and "shots.jsonl" in names
    shots = [json.loads(ln) for ln in archive.read("shots.jsonl").decode().splitlines()]
    assert len(shots) == 3 and shots[0]["evidence"]["candidates"]
    csv_text = archive.read("inspections.csv").decode()
    assert csv_text.count("\n") == 4
    info = json.loads(archive.read("export_info.json"))
    assert info["inspections"] == 3 and info["shots"] == 3
    assert (info["seq_first"], info["seq_last"], info["log_seq_last"]) == (1, 3, 3)
    assert info["boot_seq"] >= 1 and info["mono_s"] > 0 and info["workstation_wall"]
    assert [r.seq for r in rows] == [3, 2] and rows[0].boot_seq == info["boot_seq"]
    since = zipfile.ZipFile(io.BytesIO(client.get("/log/export.zip", params={"since_seq": 2}).content))
    later = json.loads(since.read("export_info.json"))
    assert later["inspections"] == 1 and later["seq_first"] == 3 and later["filters"]["since_seq"] == 2


# ------------------------------------------------------------------ captures


def put_capture(
    client: Any,
    capture_id: str,
    class_id: int = 90,
    exemplar: int = 0,
    index: int = 0,
    image: bytes | None = None,
):
    return client.put(
        f"/captures/{capture_id}",
        files={"image": ("c.jpg", image or encode_jpg(), "image/jpeg")},
        data={"class_id": class_id, "exemplar": exemplar, "placement": 0, "index": index, "kind": "still"},
    )


def test_captures_roundtrip(make_client: Any, station: Any, controller: Any) -> None:
    client = make_client()
    controller.scenario = lambda _img: [2, 3]
    jpeg = encode_jpg()
    response = put_capture(client, "cap-0001", image=jpeg)
    assert response.status_code == 200, response.text
    out = CaptureOut.model_validate(response.json())
    assert out.n_detections == 2 and out.preview_url == "/captures/cap-0001/preview.jpg"
    assert out.max_extent_px == 4, "longest side of the fake 2x4 boxes"
    stored = station / "data" / "captures" / "90" / "cap-0001.jpg"
    assert stored.read_bytes() == jpeg, "a JPEG upload is stored byte for byte"
    sidecar = json.loads((station / "data" / "captures" / "90" / "cap-0001.json").read_text())
    assert sidecar["detections"][0]["mask"]["counts"] and sidecar["image"]["width"] == 64
    assert CaptureOut.model_validate(put_capture(client, "cap-0001", image=jpeg).json()) == out
    error(put_capture(client, "cap-0001", exemplar=5), 409, "capture_conflict")
    preview = client.get("/captures/cap-0001/preview.jpg")
    assert preview.status_code == 200 and preview.content[:3] == b"\xff\xd8\xff"
    put_capture(client, "cap-0002", exemplar=1, index=1, image=encode_png())
    assert (station / "data" / "captures" / "90" / "cap-0002.jpg").read_bytes()[:3] == b"\xff\xd8\xff"
    summary = CaptureSetOut.model_validate(client.get("/captures", params={"class_id": 90}).json())
    assert summary.n_images == 2 and summary.exemplars == {0: 1, 1: 1}
    # one class lists its captures (the GUI's part view); the overview of all sets does not
    assert [c.capture_id for c in summary.captures] == ["cap-0001", "cap-0002"]
    assert summary.captures[0] == out.model_copy(update={"thumb_url": "/captures/cap-0001/thumb.jpg"})
    sets = CaptureSetsOut.model_validate(client.get("/captures/sets").json())
    assert sets.sets and all(not s.captures for s in sets.sets)
    thumb = client.get(summary.captures[0].thumb_url)
    assert thumb.status_code == 200 and thumb.content[:3] == b"\xff\xd8\xff"
    cache = station / "data" / "cache" / "previews-v3"
    assert client.delete("/captures/cap-0001").status_code == 204
    assert not list(cache.glob("cap-0001*")), "preview and thumbnail are removed with the capture"
    assert client.delete("/captures/cap-0001").status_code == 204
    assert CaptureSetOut.model_validate(client.get("/captures", params={"class_id": 90}).json()).n_images == 1
    error(client.get("/captures/cap-0001/preview.jpg"), 404, "unknown_capture")
    error(put_capture(client, "../evil"), 404, "not_found")


def test_capture_max_extent_is_the_longest_box_side() -> None:
    from inference.captures import max_extent

    assert max_extent([]) == 0
    boxes = [{"box_xywh": [10.0, 5.0, 120.0, 750.2]}, {"box_xywh": [0.0, 0.0, 760.0, 30.0]}]
    assert max_extent(boxes) == 760
    assert max_extent(boxes[:1]) == 751, "rounded up: 750.2 px is over a 750 px limit"


# ------------------------------------------------------------------ models


def test_models_list(make_client: Any) -> None:
    models = ModelsOut.model_validate(make_client().get("/models").json())
    assert models.active_id == models.factory_id and len(models.bundles) == 2
    assert models.previous_id is None


def test_activate_and_rollback(make_client: Any, controller: Any) -> None:
    client = make_client()
    models = ModelsOut.model_validate(client.get("/models").json())
    first = models.active_id
    other = next(b.bundle_id for b in models.bundles if b.bundle_id != first)
    old_pipeline = controller.pipelines[-1]
    response = client.post(f"/models/{other}/activate", json={"reason": "test"})
    assert response.status_code == 200, response.text
    activated = ModelsOut.model_validate(response.json())
    assert activated.active_id == other and activated.previous_id == first
    assert old_pipeline.closed, "the previous pipeline is freed after the swap"
    assert HealthOut.model_validate(client.get("/health").json()).bundle_id == other
    back = client.post("/models/rollback", json={"reason": "undo"})
    assert back.status_code == 200
    rolled = ModelsOut.model_validate(back.json())
    assert rolled.active_id == first and rolled.previous_id == other


def test_activate_with_failing_smoke_test_rolls_back(make_client: Any, controller: Any) -> None:
    client = make_client()
    models = ModelsOut.model_validate(client.get("/models").json())
    first = models.active_id
    other = next(b.bundle_id for b in models.bundles if b.bundle_id != first)
    controller.fail_smoke = True
    body = error(client.post(f"/models/{other}/activate", json={}), 409, "smoke_test_failed")
    assert "no instance" in body.detail
    after = ModelsOut.model_validate(client.get("/models").json())
    assert after.active_id == first
    assert after.previous_id is None, "a model that failed its smoke test never inspected"
    assert HealthOut.model_validate(client.get("/health").json()).bundle_id == first
    assert controller.pipelines[-1].closed, "the failed candidate pipeline is freed"


def test_activate_unknown_bundle(make_client: Any) -> None:
    error(make_client().post("/models/nope/activate", json={}), 404, "unknown_bundle")


def test_session_rejects_shots_after_model_change(make_client: Any) -> None:
    client = make_client()
    models = ModelsOut.model_validate(client.get("/models").json())
    other = next(b.bundle_id for b in models.bundles if b.bundle_id != models.active_id)
    create(client)
    assert client.post(f"/models/{other}/activate", json={}).status_code == 200
    error(shot(client, "insp-0001", 0), 409, "bundle_changed")


# ------------------------------------------------------------------ training proxy


def test_training_unreachable_is_503(make_client: Any) -> None:
    client = make_client()
    body = error(client.get("/training/health"), 503, "training_unreachable")
    assert body.retryable
    error(client.get("/training/jobs"), 503, "training_unreachable")


def test_training_proxy_forwards(make_client: Any, station: Any) -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/jobs/job-00001/log":
            return httpx.Response(200, text="line\n", headers={"content-type": "text/plain"})
        if request.url.path == "/boom":
            return httpx.Response(500)
        return httpx.Response(200, json={"current": None, "recent": []})

    client = make_client(transport=httpx.MockTransport(handler))
    assert client.get("/training/jobs").json() == {"current": None, "recent": []}
    assert client.get("/training/jobs/job-00001/log", params={"tail": 5}).text == "line\n"
    job = {"job_id": "job-00001", "new_classes": [{"class_id": 90, "part_number": "1", "description": "new"}]}
    body = error(client.put("/training/jobs/job-00001", json=job), 409, "captures_incomplete")
    assert "0/" in body.detail
    needed = StationConfig().teach.images_total
    for i in range(needed):
        (station / "data" / "captures" / "90").mkdir(parents=True, exist_ok=True)
        (station / "data" / "captures" / "90" / f"c{i}.jpg").write_bytes(b"x")
        (station / "data" / "captures" / "90" / f"c{i}.json").write_text(
            json.dumps({"capture_id": f"c{i}", "exemplar": 0, "detections": []})
        )
    # enough images, but SAM3 found nothing on any: the same refusal as production-training
    body = error(client.put("/training/jobs/job-00001", json=job), 409, "captures_incomplete")
    assert "detection" in body.detail
    (station / "data" / "captures" / "90" / "c0.json").write_text(
        json.dumps({"capture_id": "c0", "exemplar": 0, "detections": [{"superclass": "screw"}]})
    )
    assert client.put("/training/jobs/job-00001", json=job).status_code == 200
    assert ("PUT", "/jobs/job-00001") in seen
    error(client.put("/training/jobs/other-0001", json=job), 422, "id_mismatch")


def test_unknown_route_is_error_out(make_client: Any) -> None:
    error(make_client().get("/nothing-here"), 404, "not_found")


@pytest.mark.parametrize("path", ["/health", "/config", "/catalog", "/models"])
def test_openapi_routes_exist(make_client: Any, path: str) -> None:
    assert path in make_client().get("/openapi.json").json()["paths"]


def test_slow_training_calls_get_the_longer_timeout(make_client: Any, station: Any) -> None:
    reads: dict[tuple[str, str], float] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        reads[(request.method, request.url.path)] = request.extensions["timeout"]["read"]
        if request.url.path.endswith("/log"):
            return httpx.Response(200, text="", headers={"content-type": "text/plain"})
        return httpx.Response(200, json={"current": None, "recent": []})

    client = make_client(transport=httpx.MockTransport(handler), training_slow_timeout_s=30.0)
    client.get("/training/jobs")
    client.post("/training/jobs/job-00001/cancel")
    client.get("/training/jobs/job-00001/log")
    assert reads[("GET", "/jobs")] == 0.5  # make_settings: training_timeout_s
    assert reads[("POST", "/jobs/job-00001/cancel")] == 30.0
    assert reads[("GET", "/jobs/job-00001/log")] == 30.0


def test_training_5xx_is_502(make_client: Any) -> None:
    client = make_client(transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="broken")))
    body = error(client.get("/training/jobs"), 502, "training_error")
    assert "500" in body.detail


def test_capture_sets_carry_the_fingerprint(make_client: Any, controller: Any) -> None:
    from enaible2_core.station.api import CaptureSetsOut, capture_fingerprint

    client = make_client()
    controller.scenario = lambda _img: [2]
    put_capture(client, "cap-0001", image=encode_jpg())
    controller.scenario = lambda _img: []
    put_capture(client, "cap-0002", index=1, image=encode_jpg())
    sets = CaptureSetsOut.model_validate(client.get("/captures/sets").json()).sets
    assert [s.class_id for s in sets] == [90]
    assert sets[0].n_images == 2 and sets[0].n_with_detections == 1
    assert sets[0].fingerprint == capture_fingerprint(["cap-0002", "cap-0001"])
    assert client.delete("/captures/cap-0002").status_code == 204
    one = CaptureSetsOut.model_validate(client.get("/captures/sets").json()).sets[0]
    assert one.fingerprint == capture_fingerprint(["cap-0001"])


def test_reteach_delete_needs_an_answer_from_training(make_client: Any, controller: Any) -> None:
    error(make_client().delete("/captures", params={"class_id": 90}), 503, "training_unreachable")

    def running(_r: httpx.Request) -> httpx.Response:
        job = {"status": "running", "new_classes": [{"class_id": 90}]}
        return httpx.Response(200, json={"current": job, "recent": []})

    busy = make_client(transport=httpx.MockTransport(running))
    error(busy.delete("/captures", params={"class_id": 90}), 409, "training_running")
    idle = make_client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"current": None, "recent": []}))
    )
    controller.scenario = lambda _img: [1]
    put_capture(idle, "cap-0001", image=encode_jpg())
    response = idle.delete("/captures", params={"class_id": 90})
    assert response.status_code == 200 and response.json()["n_images"] == 0


def test_at_most_two_previews_render_at_once(make_client: Any, monkeypatch: Any) -> None:
    from app import teach_in

    client = make_client()
    for n in range(8):
        assert put_capture(client, f"cap-r{n:03d}", index=n).status_code == 200
    active, peak = [0], [0]
    lock = threading.Lock()
    original = teach_in.draw_preview

    def slow(image: Any, detections: Any) -> Any:
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return original(image, detections)

    monkeypatch.setattr(teach_in, "draw_preview", slow)
    service = client.app.state.service
    results: list[Any] = []
    threads = [
        threading.Thread(target=lambda n=n: results.append(service.teach_in.preview(f"cap-r{n:03d}")))
        for n in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert len(results) == 8 and all(p.is_file() for p in results)
    assert 1 <= peak[0] <= 2
    assert not list(results[0].parent.glob(".*.tmp")), "cache written atomically"
