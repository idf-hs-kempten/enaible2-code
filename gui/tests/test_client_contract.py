import httpx
import pytest
from enaible2_core.bag.policy import PoolSettings
from enaible2_core.bundle.manifest import ClassEntry
from enaible2_core.station.api import BomLine, InspectionCreate, JobCreate
from enaible2_core.station.config import StationConfig
from enaible2_core.station.retry import retry

from conftest import FAST
from enaible2_gui.client.api import (
    RETRYABLE,
    ApiError,
    RetryableApiError,
    StationClient,
    TransportError,
)


def test_health_catalog_config(client, fake):
    h = client.health()
    assert h.ready and h.status == "ready"
    assert len(client.catalog().classes) == len(fake.classes)
    cfg = client.get_config()
    assert cfg.config == StationConfig()


def test_poweroff_station(client, fake):
    answer = client.poweroff_station("Power off at the Jetson")
    assert answer.accepted
    assert fake.poweroff_reasons == ["Power off at the Jetson"]


def test_down_is_transport_error(client, fake):
    fake.down = True
    with pytest.raises(TransportError):
        client.health()


def test_5xx_retryable_and_4xx_not(client, fake):
    fake.fail_next(1, 503)
    with pytest.raises(RetryableApiError):
        client.health()
    with pytest.raises(ApiError) as info:
        client.get_job("nope")
    assert not isinstance(info.value, RetryableApiError)
    assert info.value.error_code == "unknown_job"


def test_retry_recovers_after_transient_failures(client, fake):
    fake.fail_next(3, httpx.ConnectError)
    h = retry(client.health, retry_on=RETRYABLE, deadline_s=5, backoff=FAST)
    assert h.ready


def test_real_timeout_maps_to_transport_error(fake):
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    c = StationClient("http://x", transport=httpx.MockTransport(slow))
    with pytest.raises(TransportError):
        c.health()


def _create(client, iid="a" * 32, bag="P1", bom=None):
    return client.create_inspection(
        InspectionCreate(inspection_id=iid, bag_id=bag, bom=bom or [BomLine(class_id=0, qty=2)])
    )


def test_inspection_idempotent_resend_returns_stored_result(client, fake):
    created = _create(client)
    assert created.max_shots == StationConfig().inspection.max_shots
    assert _create(client) == created  # repeat of PUT is harmless
    first = client.put_shot("a" * 32, 0, "still", b"\xff\xd8jpeg\xff\xd9")
    assert first.decision == "need_more"
    fake.timeout_after_processing(1)
    with pytest.raises(TransportError):
        client.put_shot("a" * 32, 1, "shake", b"\xff\xd8jpeg\xff\xd9")
    again = client.put_shot("a" * 32, 1, "shake", b"\xff\xd8jpeg\xff\xd9")
    assert again.decision == "accept"
    assert len(fake.sessions["a" * 32].shots) == 2  # not processed twice


def test_unknown_classes_and_out_of_order_and_restart(client, fake):
    created = _create(client, bom=[BomLine(class_id=9999, qty=1)])
    assert created.unknown_classes == [9999]
    _create(client, iid="b" * 32)
    with pytest.raises(ApiError) as info:
        client.put_shot("b" * 32, 3, "still", b"x")
    assert info.value.error_code == "out_of_order"
    fake.restart()
    with pytest.raises(ApiError) as info:
        client.put_shot("b" * 32, 0, "still", b"x")
    assert info.value.status == 404 and info.value.error_code == "unknown_inspection"


def test_config_put_refused_and_preview(client, fake):
    bad = StationConfig(pool=PoolSettings(w_out=0.9))
    with pytest.raises(ApiError) as info:
        client.put_config(bad)
    assert info.value.status == 409 and info.value.error_code == "policy_refused"
    assert client.get_config().config == StationConfig()
    preview = client.preview_policy(PoolSettings(w_out=0.1))
    assert preview.ok and preview.synth_frr_final is not None


def test_captures_models_training(client, fake):
    out = client.put_capture(
        "c" * 32, b"\xff\xd8x\xff\xd9", class_id=90, exemplar=1, placement=1, index=0, kind="still"
    )
    assert out.n_detections == 1
    assert client.get_bytes(out.preview_url)
    captures = client.list_captures(90)
    assert (captures.n_images, captures.exemplars) == (1, {1: 1})
    body = JobCreate(job_id="j" * 32, new_classes=[ClassEntry(class_id=90, part_number="1", description="d")])
    with pytest.raises(ApiError) as info:  # like production-inference: images_total first
        client.create_job(body)
    assert info.value.error_code == "captures_incomplete"
    for i in range(1, fake.config.teach.images_total):
        client.put_capture(
            f"c{i:031d}", b"\xff\xd8x\xff\xd9", class_id=90, exemplar=1, placement=1, index=i, kind="still"
        )
    sets = client.capture_sets().sets
    assert [s.class_id for s in sets] == [90] and sets[0].n_images == fake.config.teach.images_total
    job = client.create_job(body)
    assert job.status == "running"
    with pytest.raises(ApiError) as info:
        client.create_job(JobCreate(job_id="k" * 32, new_classes=body.new_classes))
    assert info.value.error_code == "busy"
    for _ in range(12):
        jobs = client.training_jobs()
    assert jobs.recent[0].status == "succeeded"
    candidate = jobs.recent[0].candidate_bundle_id
    fake.smoke_fail.add(candidate)
    with pytest.raises(ApiError) as info:
        client.activate_model(candidate)
    assert info.value.error_code == "smoke_test_failed"
    fake.smoke_fail.clear()
    models = client.activate_model(candidate)
    assert models.active_id == candidate == client.models().active_id
    active = next(b for b in models.bundles if b.bundle_id == candidate)
    assert active.manifest is not None and active.manifest.capture_sets == {90: sets[0].fingerprint}
    assert 90 in {c.class_id for c in client.catalog().classes}
    client.rollback_model()
    assert client.models().active_id != candidate
    client.delete_capture("c" * 32)
    client.delete_capture("c" * 32)  # 404 tolerated
    fake.training_online = False
    with pytest.raises(RetryableApiError) as info:
        client.training_jobs()
    assert info.value.error_code == "training_unreachable"


def test_export_streams_to_file(client, fake, tmp_path):
    target = tmp_path / "export.zip"
    seen = []
    n = client.export_log(target, on_progress=seen.append)
    assert target.stat().st_size == n and seen
    assert not (tmp_path / "export.zip.part").exists()
