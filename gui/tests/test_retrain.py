from conftest import process_until, review_all
from enaible2_gui.backend.models import Part
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.client.api import StationClient
from enaible2_gui.client.fake_server import FakeStation
from enaible2_gui.controllers.serialize import retrain_pending
from test_settings_wizard import station  # noqa: F401 (fixture)


def _old_capture(fake, class_id, n=None):
    return fake.add_captures(class_id, n, prefix="old")


def test_client_delete_class_captures_is_idempotent_and_refused_while_training():
    import pytest
    from enaible2_core.bundle.manifest import ClassEntry
    from enaible2_core.station.api import JobCreate

    from enaible2_gui.client.api import ApiError

    fake = FakeStation()
    client = StationClient("http://s", transport=fake.transport)
    _old_capture(fake, 5)
    _old_capture(fake, 6)
    out = client.delete_class_captures(5)
    assert out.class_id == 5 and out.n_images == 0
    assert client.list_captures(5).n_images == 0
    assert client.list_captures(6).n_images == fake.config.teach.images_total
    assert client.delete_class_captures(5).n_images == 0  # idempotent
    client.create_job(
        JobCreate(job_id="j" * 32, new_classes=[ClassEntry(class_id=6, part_number="1", description="x")])
    )
    with pytest.raises(ApiError) as info:
        client.delete_class_captures(6)
    assert info.value.status == 409 and info.value.error_code == "training_running"


def test_retrain_pending_needs_other_bundle_listing_the_class():
    part = Part(
        class_number=7,
        part_number="300-001",
        description="x",
        retaught_at="2025-01-15T10:00:00+00:00",
        retaught_base_bundle="B-old",
    )
    assert retrain_pending(part, "B-old", frozenset({7}))  # same bundle as at the re-teach
    assert retrain_pending(part, "B-new", frozenset({3}))  # newer model, class not retrained
    assert retrain_pending(part, "B-new", None)  # manifest unknown (models not fetched)
    assert retrain_pending(part, None, frozenset({7}))
    assert not retrain_pending(part, "B-new", frozenset({7, 3}))
    assert not retrain_pending(Part(class_number=1, part_number="300-002", description="y"), None, None)
    # the Jetson clock plays no role: a nonsense timestamp changes nothing
    odd = part.model_copy(update={"retaught_at": "1970-01-01T00:00:00+00:00"})
    assert not retrain_pending(odd, "B-new", frozenset({7}))


def test_sqlite_keeps_retaught_mark_across_reimport(tmp_path):
    db = tmp_path / "c.db"
    repo = SqliteRepository(db)
    part = repo.get_part(0)
    repo.upsert_part(
        part.model_copy(
            update={"retaught_at": "2025-01-15T10:00:00+00:00", "retaught_base_bundle": "B-old", "images": 12}
        )
    )
    repo._conn.close()
    repo = SqliteRepository(db)
    try:
        again = repo.get_part(0)
        assert again.retaught_at == "2025-01-15T10:00:00+00:00" and again.images == 12
        assert again.retaught_base_bundle == "B-old"
    finally:
        repo._conn.close()


def test_add_images_flow_end_to_end(station, tmp_path):  # noqa: F811
    from enaible2_gui.controllers import (
        CaptureController,
        CatalogController,
        ModelsController,
        TrainingController,
    )

    fake = station.fake
    repo = SqliteRepository(tmp_path / "c.db")
    catalog = CatalogController(repo, station.state)
    cap = CaptureController(station, catalog)
    part = repo.get_part(0)
    class_id = part.class_number
    old = _old_capture(fake, class_id, 5)
    _old_capture(fake, class_id + 1, 2)  # another part: untouched
    _trained_on_current_captures(fake, class_id)  # the active model knows these images
    _refresh(station)
    assert catalog.getPart(part.class_number)["trained"] is True
    assert not catalog.getPart(part.class_number)["retrainPending"]

    assert cap.beginAdd(part.class_number) == ""
    assert cap.adding and cap.classNumber == class_id and cap.part_number == "100-001"
    assert process_until(lambda: cap.readyToCapture)
    assert cap.existingImages == 5 and cap.partImagesTotal == 5
    assert cap.exemplar > 1, "new images get exemplar numbers above the stored ones"
    assert cap.allDone and not cap.isLastPlacement  # adding can stop at any time
    per = cap.imagesPerPlacement
    rounds = 0
    while cap.partImagesTotal < cap.imagesTotal:  # 5 stored + rounds of `per` until 12
        if rounds:
            cap.nextPlacement()
        cap.capturePlacement()
        review_all(cap)
        assert cap.placementDone and cap.allDone
        assert "Capture more images or finish" in cap.instruction
        rounds += 1
    total = 5 + rounds * per
    assert cap.partImagesTotal == total
    base = station.state.active_bundle_id
    assert cap.finish() == part.class_number
    stored = repo.get_part(part.class_number)
    assert stored.class_number == class_id and stored.images == total and stored.retaught_at
    assert stored.retaught_base_bundle == base
    mine = {cid for cid, (c, _) in fake.captures.items() if c.class_id == class_id}
    assert len(mine) == total and set(old) <= mine, "the stored images stay"
    _refresh(station)
    assert catalog.getPart(part.class_number)["retrainPending"]  # new fingerprint, old model

    # Training offers the changed part (together with new ones) in new_classes
    new_part = Part(class_number=200, part_number="200-001", description="New", images=12)
    repo.create_part(new_part)
    _old_capture(fake, 200)
    _refresh(station)
    training = TrainingController(station, repo)
    ready = {p["id"]: p["kind"] for p in training.partsReady}
    assert ready == {class_id: "images changed", 200: "new"}
    training.start()
    assert process_until(lambda: training.job.get("status") == "running", 5)
    job = next(iter(fake.jobs.values()))
    # plus every earlier trained class with captures (production-training takes it along)
    assert {c.class_id for c in job.new_classes} == {class_id, 200, class_id + 1}
    for _ in range(12):
        training.poll()
        process_until(lambda: not training._polling, 5)
        if training.job.get("status") == "succeeded":
            break
    assert training.job["status"] == "succeeded"
    assert training.job["eta"] and "detail" in training.job
    # Activation is enabled by the health poll after the training job finishes.
    assert process_until(lambda: not station.state.training_blocked, 5)

    # Activating a different bundle that does NOT list the class keeps the mark
    other = fake._bundle("20250115-010101_11111111", "without class", new_classes=(200,), status="candidate")
    fake.bundles.append(other)
    models = ModelsController(station)
    models.activate(other.bundle_id)
    assert process_until(
        lambda: (
            station.state.active_bundle_id == other.bundle_id
            and station.state.active_new_classes == frozenset({200})
        ),
        5,
    )
    assert catalog.getPart(part.class_number)["retrainPending"]

    # Activating the newer model whose manifest lists the class clears "needs training"
    models.activate(training.job["candidate"])
    assert process_until(lambda: station.state.active_bundle_id == training.job["candidate"], 5)
    assert process_until(lambda: not catalog.getPart(part.class_number)["retrainPending"], 5)
    assert class_id not in {p["id"] for p in training.partsReady}
    # … and it stays cleared after a later training that did not ask for it
    assert class_id in {p["id"] for p in training.partsKept}

    # Back to the model without these captures: "needs training" again, no local state
    assert [b["id"] for b in models.bundles if b["previous"]] == [other.bundle_id]
    models.activate(other.bundle_id)
    assert process_until(lambda: station.state.active_bundle_id == other.bundle_id, 5)
    assert process_until(lambda: catalog.getPart(part.class_number)["retrainPending"], 5)
    repo._conn.close()


def _refresh(st):
    before = st.state.snapshot.captures
    st.monitor.refresh()
    assert process_until(lambda: st.state.snapshot.captures is not before, 5)


def _trained_on_current_captures(fake, class_id):
    fingerprint = fake.capture_summary(class_id).fingerprint
    fake.bundles = [
        b.model_copy(
            update={"manifest": b.manifest.model_copy(update={"capture_sets": {class_id: fingerprint}})}
        )
        if b.bundle_id == fake.active_id and b.manifest is not None
        else b
        for b in fake.bundles
    ]


def test_add_images_abort_deletes_only_the_new_ones(station, tmp_path):  # noqa: F811
    from enaible2_gui.controllers import CaptureController, CatalogController

    repo = SqliteRepository(tmp_path / "c.db")
    part = repo.get_part(0)
    old = set(_old_capture(station.fake, part.class_number, 4))
    cap = CaptureController(station, CatalogController(repo, station.state))
    _refresh(station)
    assert cap.beginAdd(part.class_number) == "" and cap.existingImages == 4
    assert process_until(lambda: cap.readyToCapture)
    cap.capturePlacement()
    review_all(cap)
    assert len(station.fake.captures) == 4 + cap.imagesPerPlacement
    cap.abort()
    assert process_until(lambda: set(station.fake.captures) == old, 5)
    assert repo.get_part(part.class_number).retaught_at == ""  # nothing changed locally
    repo._conn.close()
