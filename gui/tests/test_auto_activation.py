from enaible2_core.station.api import JobCreate

from conftest import process_until
from enaible2_gui.client.fake_server import FAKE_WARNINGS
from test_settings_wizard import station  # noqa: F401 (fixture)


def run_job_to_end(st, job_id="job-auto-0001"):
    st.fake.add_captures(0)
    st.client.create_job(JobCreate(job_id=job_id, new_classes=[st.fake.classes[0]], base_bundle=None))
    for _ in range(20):  # the fake advances one stage per request
        jobs = st.client.training_jobs()
        if jobs.current is None:
            break
    job = st.client.get_job(job_id)
    assert job.status == "succeeded"
    return job


def test_notice_once_per_job_and_persisted(station, tmp_path):  # noqa: F811
    from enaible2_gui.controllers.notice_controller import SEEN_FILE, NoticeController

    station.fake.auto_activate = True
    job = run_job_to_end(station)
    notices = NoticeController(station, tmp_path)
    assert process_until(lambda: any(i["key"] == "auto:job-auto-0001" for i in notices.items), 5)
    item = next(i for i in notices.items if i["key"].startswith("auto:"))
    assert item["title"] == "New model active" and "activated automatically" in item["text"]
    assert item["lines"] == FAKE_WARNINGS and item["tone"] == "warn"  # with the job's warnings
    assert "Settings → Models" in item["text"]
    assert station.fake.active_id == job.candidate_bundle_id

    notices.dismiss(item["key"])
    assert not notices.items and (tmp_path / SEEN_FILE).exists()
    # GUI restart: the same job does not report again.
    again = NoticeController(station, tmp_path)
    process_until(lambda: False, 0.3)
    assert not again.items

    # A new result (new job_id) appears again, also a failed one.
    station.fake.auto_activation = station.fake.auto_activation.model_copy(
        update={"job_id": "job-auto-0002", "outcome": "failed", "detail": "… not activated: smoke test"}
    )
    assert process_until(lambda: any(i["key"] == "auto:job-auto-0002" for i in again.items), 5)
    failed = again.items[0]
    assert failed["title"] == "New model not activated" and failed["tone"] == "warn"


def test_models_tab_shows_auto_activation_with_job_warnings(station):  # noqa: F811
    from enaible2_gui.controllers import ModelsController

    station.fake.auto_activate = True
    job = run_job_to_end(station, "job-auto-0003")
    models = ModelsController(station)
    models.refresh()
    assert process_until(lambda: bool(models.autoActivation), 5)
    info = models.autoActivation
    assert info["jobId"] == "job-auto-0003" and info["bundleId"] == job.candidate_bundle_id
    assert info["activated"] and info["stillActive"] and info["warnings"] == FAKE_WARNINGS
    # The operator decides: switch back via the model marked as previous.
    previous = [b["id"] for b in models.bundles if b["previous"]]
    assert len(previous) == 1 and previous[0] != job.candidate_bundle_id
    models.activate(previous[0])
    assert process_until(lambda: not models.busy and models.active.get("id") == previous[0], 5)
    assert not models.autoActivation["stillActive"]


def test_health_warnings_in_overview_and_band(station, tmp_path):  # noqa: F811
    from enaible2_gui.controllers import StatusController
    from enaible2_gui.controllers.notice_controller import NoticeController

    text = "Log database was damaged and has been restored from backup"
    station.fake.warnings = [text]
    assert process_until(lambda: station.state.snapshot.health.warnings == [text], 5)
    status = StatusController(station)
    rows = [r for r in status.items if r["label"] == "Notice"]
    assert rows and rows[0]["detail"] == text and rows[0]["warn"]
    inference = next(r for r in status.items if r["label"] == "Inference")
    assert inference["warn"] and not inference["ok"]  # degraded

    notices = NoticeController(station, tmp_path)
    item = next(i for i in notices.items if i["key"].startswith("warnings:"))
    assert item["lines"] == [text]
    notices.dismiss(item["key"])
    assert not notices.items
    station.fake.warnings = [text, "GPU locks missing"]
    assert process_until(lambda: len(notices.items) == 1, 5)  # changed warnings come back


def test_overview_shows_training_pause(station):  # noqa: F811
    from enaible2_gui.controllers import StatusController

    station.fake.block_training = True
    assert process_until(lambda: bool(station.state.training_blocked), 5)
    inference = next(r for r in StatusController(station).items if r["label"] == "Inference")
    assert "Training in progress" in inference["detail"] and inference["warn"]
