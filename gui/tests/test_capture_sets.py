from enaible2_core.station.api import JobState

from conftest import process_until
from enaible2_gui.backend.models import Part
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.controllers.serialize import retrain_pending
from enaible2_gui.controllers.training_controller import job_to_dict
from test_settings_wizard import station  # noqa: F401 (fixture)


def test_retrain_pending_by_fingerprint():
    part = Part(class_number=7, part_number="300-001", description="x")
    retaught = part.model_copy(
        update={"retaught_at": "2025-01-15T10:00:00+00:00", "retaught_base_bundle": "B"}
    )
    # trained on exactly these captures → not pending, whatever the ids say
    assert not retrain_pending(retaught, "B", frozenset(), fingerprint="f1", active_capture_sets={7: "f1"})
    # other captures now (re-taught) or a model without them (rollback) → pending
    assert retrain_pending(part, "C", frozenset({7}), fingerprint="f2", active_capture_sets={7: "f1"})
    assert retrain_pending(part, "A", frozenset(), fingerprint="f1", active_capture_sets={})
    # no captures: the re-teach mark decides (old ones deleted, new ones not there yet)
    assert retrain_pending(retaught, "B", frozenset(), fingerprint="", active_capture_sets={})
    assert not retrain_pending(part, "B", frozenset(), fingerprint="", active_capture_sets={})
    # unknown (not fetched, or a bundle without capture_sets): the bundle-id rule applies
    assert retrain_pending(retaught, "B", frozenset({7}), fingerprint=None, active_capture_sets={7: "f1"})
    assert not retrain_pending(retaught, "C", frozenset({7}), fingerprint="f2", active_capture_sets=None)


def test_a_cancelled_job_is_not_resumable():
    base = {"job_id": "j" * 32, "new_classes": [], "created_at": "2025-01-15T10:00:00+00:00"}
    assert not job_to_dict(JobState(status="cancelled", **base))["resumable"]
    assert job_to_dict(JobState(status="interrupted", **base))["resumable"]
    assert job_to_dict(JobState(status="failed", **base))["resumable"]


def test_a_late_upload_of_an_ended_session_is_dropped(station, tmp_path):  # noqa: F811
    from enaible2_gui.controllers import CaptureController, CatalogController

    repo = SqliteRepository(tmp_path / "c.db")
    cap = CaptureController(station, CatalogController(repo, station.state))
    assert cap.begin("200-005", "New") == ""
    old = cap._session
    late = station.fake.add_captures(cap.classNumber, 1, prefix="late")[0]
    cap._uploading_delta(+1, old)
    cap.abort()
    assert cap.begin("200-006", "New 2") == ""  # next session
    cap._uploaded(
        {
            "id": late,
            "exemplar": 1,
            "placement": 1,
            "index": 0,
            "kind": "still",
            "detections": 1,
            "preview": "",
        },
        old,
    )
    assert cap._uploading == 0 and cap.taken == 0, "never counted in the new session"
    assert process_until(lambda: late not in station.fake.captures, 5), "deleted on the server"
    cap.abort()
    repo._conn.close()


def test_deleting_a_part_deletes_its_captures(station, tmp_path):  # noqa: F811
    from enaible2_core.bundle.manifest import ClassEntry
    from enaible2_core.station.api import JobCreate

    from enaible2_gui.controllers import CatalogController

    repo = SqliteRepository(tmp_path / "c.db")
    repo.create_part(Part(class_number=300, part_number="300-300", description="Goes", images=12))
    repo.create_part(Part(class_number=301, part_number="300-301", description="Stays", images=12))
    station.fake.add_captures(300)
    station.fake.add_captures(301)
    catalog = CatalogController(
        repo, station.state, delete_captures=lambda cid: station.client.delete_class_captures(cid)
    )
    deleted = []
    catalog.deleted.connect(deleted.append)
    # refused while a job uses the class: the part stays, the reason is shown
    station.client.create_job(
        JobCreate(job_id="d" * 32, new_classes=[ClassEntry(class_id=301, part_number="300-301")])
    )
    catalog.deletePart(301)
    assert process_until(lambda: not catalog.deleting, 5)
    assert "running training" in catalog.deleteError and repo.get_part(301) is not None
    catalog.deletePart(300)
    assert process_until(lambda: deleted == [300], 5)
    assert repo.get_part(300) is None
    assert not [c for c, _ in station.fake.captures.values() if c.class_id == 300]
    repo._conn.close()


def test_class_numbers_start_above_what_the_workstation_uses(tmp_path):
    repo = SqliteRepository(tmp_path / "c.db")
    first = repo.reserve_class_number()
    assert repo.reserve_class_number(taken={first + 40}) == first + 41
    assert repo.reserve_class_number(taken={3}) == first + 42, "never backwards"
    repo._conn.close()
