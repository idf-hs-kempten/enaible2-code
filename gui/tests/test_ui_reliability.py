from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import shiboken6
from enaible2_core.station.api import AutoActivationOut
from PySide6.QtQml import QQmlApplicationEngine, QQmlExpression

from conftest import process_until
from enaible2_gui.backend.services import SqliteRepository
from enaible2_gui.backend.text import P_NUMBER_MAX, parse_p_number
from enaible2_gui.client.api import StationClient, StationError
from enaible2_gui.client.fake_server import FakeStation
from enaible2_gui.controllers import CaptureController, CatalogController, ModelsController
from enaible2_gui.controllers.settings_controllers import bundle_to_dict, metric_to_dict
from enaible2_gui.services import StationState
from test_settings_wizard import station as station


@pytest.mark.parametrize(
    "value", [0, -1, True, None, "", "1e2", "1.5", 1.5, float("inf"), float("nan"), 4295067295]
)
def test_invalid_p_number_is_never_converted_to_another_identity(value):
    assert parse_p_number(value) is None


def test_p_numbers_round_trip_through_qml_without_integer_overflow(qapp, tmp_path):
    repo = SqliteRepository(tmp_path / "catalog.db")
    catalog = CatalogController(repo)
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("catalog", catalog)

    def evaluate(code):
        expression = QQmlExpression(engine.rootContext(), None, code)
        result, _ = expression.evaluate()
        assert not expression.hasError(), expression.error().toString()
        return result

    try:
        # Check numeric and string callers; neither may be narrowed by a Qt int slot.
        for value in ("4295067295", "'4295067295'", "2147483648", "-1", "1.5"):
            assert evaluate(f"catalog.isPNumberAvailable({value})") is False
            assert evaluate(f"catalog.createBag('99887766', {value}, '', {{'0': 1}})") == ""
            assert repo.get_bag("99887766") is None
        assert evaluate(f"catalog.createBag('99887766', '{P_NUMBER_MAX}', '', {{'0': 1}})") == "99887766"
        assert repo.get_bag("99887766").p_number == P_NUMBER_MAX
        assert evaluate(f"catalog.isPNumberAvailable('{P_NUMBER_MAX}')") is False
    finally:
        shiboken6.delete(engine)
        repo._conn.close()


@pytest.fixture
def capture_session(station, tmp_path):
    repo = SqliteRepository(tmp_path / "capture.db")
    capture = CaptureController(station, CatalogController(repo, station.state))
    assert capture.begin("100-910", "") == ""
    yield capture
    capture.abort()
    capture.shutdown()
    repo._conn.close()


def test_review_without_preview_stays_unconfirmed_and_can_recover(capture_session, station, monkeypatch):
    capture = capture_session
    get_bytes = station.client.get_bytes

    def unavailable(_):
        raise OSError("preview unavailable")

    monkeypatch.setattr(station.client, "get_bytes", unavailable)
    capture.capturePlacement()
    assert process_until(lambda: capture.reviewing and not capture.running)
    image = capture.reviewItem
    assert image["preview"] == ""
    capture.confirm(image["id"])
    assert capture.confirmedTotal == 0 and not capture.placementDone
    capture.retryPreview(image["id"])
    assert process_until(lambda: not capture.reviewItem["previewLoading"])
    assert not capture.reviewItem["preview"]
    monkeypatch.setattr(station.client, "get_bytes", get_bytes)
    capture.retryPreview(image["id"])
    assert process_until(lambda: bool(capture.reviewItem.get("preview")))
    capture.confirm(image["id"])
    assert capture.confirmedTotal == 1


def test_late_preview_retry_cannot_restore_an_aborted_session(capture_session, station, monkeypatch):
    capture = capture_session
    capture.capturePlacement()
    assert process_until(lambda: capture.reviewing and not capture.running)
    pending = []
    monkeypatch.setattr(
        "enaible2_gui.controllers.capture_controller.run_task",
        lambda work, done, failed: pending.append((work, done)),
    )
    capture.retryPreview(capture.reviewItem["id"])
    capture.retryPreview(capture.reviewItem["id"])
    assert len(pending) == 1
    capture.abort()
    # A response which was already being downloaded arrives after the abort.
    path = Path(station.preview_dir) / "late.jpg"
    path.write_bytes(b"late image")
    pending[0][1](path.as_uri())
    assert not capture.active and capture.reviewItem == {} and not path.exists()


def test_capture_waits_for_camera_and_gpio_recovery(capture_session, station):
    capture = capture_session
    station.state.set_camera("reconnecting", "connection lost")
    assert not capture.readyToCapture and "connection lost" in capture.hardwareError
    capture.capturePlacement()
    assert not capture.running and not station.fake.captures
    station.state.set_camera("connected", "")
    station.state.set_gpio_fault("shaker unavailable")
    assert not capture.readyToCapture and "shaker unavailable" in capture.hardwareError
    capture.capturePlacement()
    assert not capture.running
    station.state.set_gpio_fault("")
    assert capture.readyToCapture and capture.hardwareError == ""


def test_models_follow_automatic_activation_without_reopening_the_tab(station):
    models = ModelsController(station)
    models.refresh()
    assert process_until(lambda: bool(models.active))
    previous = models.active["id"]
    bundle = station.fake._bundle("20260102-123456_12345678", "New model", status="candidate")
    station.fake.bundles.append(bundle)
    station.fake._switch(bundle.bundle_id)
    station.fake.auto_activation = AutoActivationOut(
        job_id="automatic-job",
        bundle_id=bundle.bundle_id,
        outcome="activated",
        detail="Activated automatically",
    )
    station.monitor.refresh()
    assert process_until(lambda: models.active.get("id") == bundle.bundle_id)
    assert models.autoActivation["stillActive"]
    assert [b["id"] for b in models.bundles if b["previous"]] == [previous]


def _deferred_models(monkeypatch):
    fake = FakeStation()
    client = StationClient("http://station", transport=fake.transport)
    initial = client.models()
    state = StationState()
    state.set_snapshot(replace(state.snapshot, models=initial))
    controller = ModelsController(SimpleNamespace(state=state, client=client))
    pending = []
    monkeypatch.setattr(
        "enaible2_gui.controllers.settings_controllers.run_task",
        lambda work, done, failed: pending.append((done, failed)),
    )
    return controller, initial, pending


def test_model_refresh_ignores_out_of_order_responses(qapp, monkeypatch):
    models, initial, pending = _deferred_models(monkeypatch)
    newer = initial.model_copy(update={"active_id": "new-active"})
    models.refresh()
    models.refresh()
    pending[1][0](newer)
    pending[0][0](initial)
    pending[0][1](OSError("old request failed"))
    assert models._models.active_id == "new-active"
    assert models.message == "" and not models.messageIsError


def test_model_refresh_clears_connection_errors_but_preserves_action_errors(qapp, monkeypatch):
    models, initial, pending = _deferred_models(monkeypatch)
    models.refresh()
    pending[-1][1](OSError("offline"))
    assert models.messageIsError
    models.refresh()
    pending[-1][0](initial)
    assert models.message == "" and not models.messageIsError
    models._act(lambda: None, "activated")
    pending[-1][1](StationError("activation failed"))
    pending[-1][0](initial)  # Successful follow-up refresh must retain the action's error.
    assert "activation failed" in models.message and models.messageIsError


BUNDLE_METRICS = {
    # Numeric entries of a bundle's metrics.json as production-training writes them.
    "synth_frr_accept": 0.0942,
    "synth_frr_final": 0.0766,
    "synth_far_accept": 0.0001,
    "synth_far_final": 0.0001625,
    "accept_at": 0.9,
    "final_at": 0.55,
    "temperature": 0.7655,
    "w_out": 0.01,
    "eval_bags_false_accepts": 9.0,
    "eval_bags_negatives": 4768.0,
    "eval_bags_frr": 0.0973,
    "eval_bags_far_upper": 0.00358,
    "base_eval_bags_frr": 0.0923,
    "new_class_recall/83": 0.9984,
    "degraded_classes": 3.0,
    "gates": {"pool_fit": True},
    "warnings": ["x"],
}


def test_rate_metrics_have_meaningful_labels_and_keep_small_nonzero_values():
    rate = metric_to_dict("eval_bags_far_upper", 0.00018)
    assert rate["key"] == "eval_bags_far_upper" and rate["raw"] == 0.00018
    assert rate["label"] == "False accept rate upper bound" and rate["value"] == "0.018 %"


def test_bundle_shows_main_metrics_labelled_in_order():
    bundle = SimpleNamespace(
        bundle_id="b" * 8,
        status="candidate",
        manifest=None,
        metrics=BUNDLE_METRICS,
        error=None,
        factory=False,
    )
    rows = bundle_to_dict(bundle, None, None)["metrics"]
    assert [(r["label"], r["value"]) for r in rows] == [
        ("False rejection rate", "9.73 %"),
        ("False accepts", "9 of 4768"),
        ("False accept rate upper bound", "0.358 %"),
    ]


def test_bundle_without_main_metrics_shows_raw_numbers():
    bundle = SimpleNamespace(
        bundle_id="f" * 8, status="active", manifest=None, metrics={"frr": 0.1}, error=None, factory=True
    )
    assert [r["key"] for r in bundle_to_dict(bundle, None, None)["metrics"]] == ["frr"]


def _put_ids(fake):
    return {path for method, path in fake.requests if method == "PUT" and path.startswith("/captures/")}


def test_lost_workstation_stops_the_series_after_the_first_image(capture_session, station, monkeypatch):
    capture = capture_session
    monkeypatch.setattr(station.cfg.server, "capture_timeout_s", 0.3)
    station.fake.down = True
    capture.capturePlacement()
    assert capture.running
    # One image waits out its retry deadline (0.6 s), the others are dropped at once.
    assert process_until(lambda: not capture.running, 5)
    assert len(_put_ids(station.fake)) == 1
    assert "Capture stopped" in capture.error and capture.taken == 0
    assert capture.readyToCapture and not capture.reviewing
    # Back online: the missing images are taken again, the session goes on.
    station.fake.down = False
    capture.capturePlacement()
    assert process_until(lambda: capture.reviewing and not capture.running)
    assert capture.taken == capture.imagesPerPlacement and capture.error == ""


def test_abort_interrupts_the_upload_retry(capture_session, station):
    capture = capture_session
    station.fake.down = True  # default deadline: 2 × 60 s
    capture.capturePlacement()
    assert process_until(lambda: len(_put_ids(station.fake)) == 1)
    capture.abort()
    assert not capture.active and not capture.running
    assert process_until(lambda: station.hardware.busy.acquire(blocking=False), 5)
    station.hardware.busy.release()
    attempts = sum(1 for method, _ in station.fake.requests if method == "PUT")
    process_until(lambda: False, 6)  # longer than the longest backoff (5 s)
    assert sum(1 for method, _ in station.fake.requests if method == "PUT") == attempts
    assert len(_put_ids(station.fake)) == 1


def test_a_rejected_image_does_not_stop_the_series(capture_session, station):
    capture = capture_session
    station.fake.fail_next(1, 422, path_prefix="/captures/")
    capture.capturePlacement()
    assert process_until(lambda: not capture.running)
    assert capture.taken == capture.imagesPerPlacement - 1
    assert capture.error.startswith("Image not uploaded") and "stopped" not in capture.error
