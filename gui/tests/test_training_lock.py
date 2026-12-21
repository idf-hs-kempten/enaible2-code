from conftest import process_until
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.core.training_lock import MODELS_LOCKED, TEACH_INTERRUPTED, TEACH_LOCKED
from test_settings_wizard import station  # noqa: F401 (fixture)


def blocked(st, value=True):
    st.fake.block_training = value
    assert process_until(lambda: bool(st.state.training_blocked) == value, 5)


def controllers(st, tmp_path):
    from enaible2_gui.controllers import CaptureController, CatalogController

    repo = SqliteRepository(tmp_path / "c.db")
    catalog = CatalogController(repo, st.state)
    return repo, catalog, CaptureController(st, catalog)


def test_teach_in_locked_while_training(station, tmp_path):  # noqa: F811
    repo, catalog, cap = controllers(station, tmp_path)
    try:
        blocked(station)
        assert cap.trainingBlocked and cap.lockText == TEACH_LOCKED
        assert cap.begin("100-999", "New") == TEACH_LOCKED and not cap.active
        part = repo.list_parts()[0]
        assert cap.beginAdd(part.class_number) == TEACH_LOCKED and not cap.active
        # Still allowed: editing parts (local only), creating bags.
        assert catalog.updatePart(part.class_number, part.part_number, "New description")

        blocked(station, False)
        assert not cap.trainingBlocked and cap.lockText == ""
        assert cap.begin("100-999", "New") == ""
        cap.abort()
    finally:
        cap.shutdown()
        repo._conn.close()


def test_training_starting_mid_teach_in_shows_hint_not_error(station, tmp_path):  # noqa: F811
    repo, _catalog, cap = controllers(station, tmp_path)
    try:
        assert cap.begin("100-999", "New") == ""
        # Training starts before /health has told the GUI: the images come back with 409.
        station.monitor.pause_and_wait(2.0)
        station.fake.block_training = True
        assert cap.readyToCapture
        cap.capturePlacement()
        assert process_until(lambda: not cap.running, 10)
        assert cap.error == TEACH_INTERRUPTED and cap.taken == 0
        # Once /health reports the lock: no new attempt, the notice stays.
        station.monitor.resume()
        assert process_until(lambda: cap.trainingBlocked, 5)
        assert not cap.readyToCapture
        cap.capturePlacement()
        assert cap.error == TEACH_LOCKED and not cap.running
        cap.abort()
    finally:
        cap.shutdown()
        repo._conn.close()


def test_models_locked_while_training_and_409_race(station):  # noqa: F811
    from enaible2_gui.controllers import ModelsController

    models = ModelsController(station)
    models.refresh()
    assert process_until(lambda: len(models.bundles) == 1, 5)
    factory = models.bundles[0]["id"]
    blocked(station)
    assert models.trainingBlocked and models.lockText == MODELS_LOCKED
    before = len(station.fake.requests)
    models.activate(factory)
    assert models.message == MODELS_LOCKED and models.messageIsError and not models.busy
    assert not [r for r in station.fake.requests[before:] if r[0] == "POST"]  # nichts geschickt

    # Race: the GUI still thinks the station is free, the workstation refuses with 409.
    station.monitor.pause_and_wait(2.0)
    station.fake.block_training = False
    station.state.set_snapshot(_unblocked(station.state.snapshot))
    station.fake.block_training = True
    models.activate(factory)
    assert process_until(lambda: not models.busy, 5)
    assert models.message == MODELS_LOCKED and models.messageIsError
    station.monitor.resume()


def _unblocked(snap):
    from dataclasses import replace

    return replace(snap, health=snap.health.model_copy(update={"inspection_blocked": None}))


def test_activation_allowed_while_inference_is_in_error(station):  # noqa: F811
    from enaible2_gui.controllers import ModelsController

    fake = station.fake
    candidate = "20261001-120000_cafe0001"
    fake.bundles.append(fake._bundle(candidate, "Kandidat", status="candidate"))
    fake.status = "error"
    assert process_until(lambda: station.state.snapshot.health.status == "error", 5)
    models = ModelsController(station)
    assert models.inferenceError and not models.trainingBlocked and models.lockText == ""
    models.refresh()
    assert process_until(lambda: len(models.bundles) == 2, 5)
    models.activate(candidate)
    assert process_until(lambda: not models.busy and models.message, 5)
    assert fake.active_id == candidate and not models.messageIsError
