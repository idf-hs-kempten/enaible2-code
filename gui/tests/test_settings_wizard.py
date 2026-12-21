import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from enaible2_core.station.config import ShakerSettings, StationConfig, TeachSettings

from conftest import process_until, review_all
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.client.api import StationClient
from enaible2_gui.client.fake_server import FakeStation
from enaible2_gui.core.cache import JsonCache
from enaible2_gui.core.monitor import StationMonitor
from enaible2_gui.core.password import PasswordStore
from enaible2_gui.hardware.gpio import MockGpio
from enaible2_gui.hardware.traffic_light import (
    TrafficLight,
    lamps_at,
    pattern_for_home_state,
)
from enaible2_gui.qt.dispatch import init_dispatcher


@pytest.fixture
def station(qapp, tmp_path):
    from enaible2_gui.config import AppConfig
    from enaible2_gui.services import Station

    init_dispatcher()
    fake = FakeStation()
    fake.config = StationConfig(
        shaker=ShakerSettings(duration_s=0.05, capture_window_s=0.1, settle_s=0.05),
        teach=TeachSettings(exemplars=2, placements=2, shake_cycles=1, images_during_shake=1),
    )
    cfg = AppConfig(
        state_dir=str(tmp_path),
        backend="fake",
        camera={"backend": "dummy", "dummy_image_dir": str(tmp_path)},
        gpio={"backend": "mock"},
        server={"health_interval_s": 0.1},
    )
    st = Station(cfg, transport=fake.transport, gpio=MockGpio())
    st.fake = fake
    st.start()
    assert process_until(lambda: st.state.snapshot.ready and st.state.camera_state == "connected", 5)
    assert process_until(lambda: st.state.station_config.teach.exemplars == 2, 5)
    yield st
    st.stop()


@pytest.mark.parametrize("description,expected_description", [(" New \t part ", "New part"), (" \t ", "")])
def test_wizard_counts_uploads_and_discard(station, tmp_path, description, expected_description):
    from enaible2_gui.controllers import CaptureController, CatalogController

    repo = SqliteRepository(tmp_path / "c.db")
    catalog = CatalogController(repo, station.state)
    cap = CaptureController(station, catalog)
    assert cap.begin(" 100-001 ", "Duplicate") != ""  # part number already in the catalog (spacing)
    assert cap.begin("", "") != ""
    assert cap.begin("200-001", description) == ""
    number = cap.classNumber
    assert number == 6  # next after the shipped classes, reserved first
    per = cap.imagesPerPlacement
    assert per == 3 and cap.imagesTotal == 12
    cap.capturePlacement()
    assert process_until(lambda: cap.placementCount == per and not cap.running, 10)
    assert cap.last["detections"] == 1 and Path(QUrlPath(cap.last["preview"])).exists()
    fake = station.fake
    assert {c.class_id for c, _ in fake.captures.values()} == {number}
    # every image waits for review: nothing counts yet, no further series, no next placement
    assert cap.reviewing and cap.placementConfirmed == 0 and not cap.placementDone
    first = cap.reviewItem
    assert (first["position"], first["of"], first["open"]) == (1, per, per)
    assert "Review" in cap.instruction
    cap.capturePlacement()
    assert not cap.running, "a new series waits until the images are reviewed"
    cap.nextPlacement()
    assert cap.placement == 1
    cap.confirm(first["id"])
    assert cap.placementConfirmed == 1 and cap.reviewItem["position"] == 2
    # discard one → counted back, server deletes it
    victim = cap.reviewItem["id"]
    cap.discard(victim)
    assert process_until(lambda: cap.placementCount == per - 1, 5)
    assert victim not in fake.captures
    cap.confirm(cap.reviewItem["id"])
    assert not cap.reviewing and not cap.placementDone
    assert "Capture 1 more image" in cap.instruction
    cap.capturePlacement()  # takes only the missing one
    assert process_until(lambda: cap.placementCount == per and not cap.running, 10)
    assert cap.reviewing and cap.reviewItem["open"] == 1
    assert cap.finish() == -1, "unconfirmed images are never stored"
    review_all(cap)
    assert cap.placementDone and "Placement done" in cap.instruction
    for _ in range(3):
        cap.nextPlacement()
        cap.capturePlacement()
        review_all(cap)
        assert cap.placementDone
    assert cap.allDone and cap.taken == 12
    part_id = cap.finish()
    part = repo.get_part(part_id)
    assert part.class_number == number and part.images == 12
    assert (part.part_number, part.description) == ("200-001", expected_description)
    assert catalog.getPart(part_id)["trained"] is False
    repo._conn.close()


def QUrlPath(url):
    from PySide6.QtCore import QUrl

    return QUrl(url).toLocalFile()


def test_wizard_zero_detections_warns_and_abort_deletes(station, tmp_path):
    from enaible2_gui.controllers import CaptureController, CatalogController

    station.fake.capture_detections = lambda class_id, index: 0
    repo = SqliteRepository(tmp_path / "c.db")
    cap = CaptureController(station, CatalogController(repo, station.state))
    cap.begin("200-002", "Part")
    cap.capturePlacement()
    assert process_until(lambda: cap.placementCount == 3 and not cap.running, 10)
    assert "No part detected" in cap.last["warning"]
    cap.abort()
    assert process_until(lambda: not station.fake.captures, 5)
    # class number is never reused
    assert repo.reserve_class_number() > 6
    repo._conn.close()


def test_wizard_abort_while_series_runs(station, tmp_path):
    from enaible2_gui.controllers import CaptureController, CatalogController

    repo = SqliteRepository(tmp_path / "c.db")
    cap = CaptureController(station, CatalogController(repo, station.state))
    cap.begin("200-003", "Part")
    cap.capturePlacement()
    assert cap.running
    cap.abort()
    assert not cap.running and not cap.active
    # the old series ends later: it must not touch the next session, its images are deleted
    assert cap.begin("200-004", "Next") == ""
    assert process_until(lambda: station.hardware.busy.acquire(blocking=False), 10)
    station.hardware.busy.release()
    assert process_until(lambda: not station.fake.captures, 10)
    assert not cap.running and cap.taken == 0
    repo._conn.close()


def test_wizard_too_large_part_is_deleted_and_not_counted(station, tmp_path):
    from enaible2_gui.controllers import CaptureController, CatalogController

    station.fake.capture_extent = lambda class_id, index: 751 if index == 1 else 750
    repo = SqliteRepository(tmp_path / "c.db")
    cap = CaptureController(station, CatalogController(repo, station.state))
    cap.begin("200-005", "Long screw")
    cap.capturePlacement()
    assert process_until(lambda: not cap.running, 10)
    assert cap.placementCount == 2, "750 px is still allowed, 751 px is not"
    assert "too large (751 px, max. 750 px)" in cap.error
    assert {c.index for c, _ in station.fake.captures.values()} == {0, 2}
    repo._conn.close()


def test_training_start_uses_class_ids_and_models_activate(station, tmp_path):
    from enaible2_gui.backend.models import Part
    from enaible2_gui.controllers import ModelsController, TrainingController

    repo = SqliteRepository(tmp_path / "c.db")
    repo.create_part(Part(class_number=90, part_number="200-001", description="New", images=12))
    # never taught: no warning, only counted
    repo.create_part(Part(class_number=91, part_number="200-002", description="Catalog only", images=0))
    station.fake.add_captures(90)
    station.monitor.refresh()  # the wizard does this when it finishes
    assert process_until(
        lambda: (station.state.capture_set(90) or SimpleNamespace(n_images=0)).n_images > 0, 5
    )
    training = TrainingController(station, repo)
    assert [p["id"] for p in training.partsReady] == [90]
    assert training.partsShort == [] and training.untaughtCount == 1
    assert training.canStart
    training.start()
    assert process_until(lambda: training.job.get("status") == "running", 5)
    job = next(iter(station.fake.jobs.values()))
    assert [(c.class_id, c.part_number, c.description) for c in job.new_classes] == [(90, "200-001", "New")]
    for _ in range(12):
        training.poll()
        process_until(lambda: not training._polling, 5)
    assert training.job["status"] == "succeeded" and training.job["candidate"]
    models = ModelsController(station)
    models.refresh()
    assert process_until(lambda: len(models.bundles) == 2, 5)
    station.fake.smoke_fail.add(training.job["candidate"])
    models.activate(training.job["candidate"])
    assert process_until(lambda: not models.busy and models.message, 5)
    assert "Smoke test" in models.message and models.messageIsError
    station.fake.smoke_fail.clear()
    models.activate(training.job["candidate"])
    assert process_until(lambda: models.active.get("id") == training.job["candidate"], 5)
    # trained = in the active model's catalog
    assert process_until(lambda: 90 in (station.state.trained_classes or set()), 5)
    assert not training.partsReady
    station.fake.training_online = False
    training.poll()
    assert process_until(lambda: not training.online, 5)
    repo._conn.close()


def test_traffic_light_patterns(qapp):
    assert pattern_for_home_state("idle") == "off"
    assert pattern_for_home_state("checking") == "busy"
    assert pattern_for_home_state("starting") == "busy"
    assert pattern_for_home_state("ok") == "ok"
    assert pattern_for_home_state("nok") == "nok"
    assert pattern_for_home_state("fault") == "fault"
    assert pattern_for_home_state("whatever") == "fault"
    assert lamps_at("fault") == (False, True, False)  # orange steady, never red
    assert lamps_at("nok") == (True, False, False)
    gpio = MockGpio()
    light = TrafficLight(gpio)
    light._apply_pattern("fault")
    process_until(lambda: False, 0.1)
    assert gpio.snapshot() == {"shaker": False, "red": False, "orange": True, "green": False}
    light._apply_pattern("off")
    assert gpio.snapshot() == {"shaker": False, "red": False, "orange": False, "green": False}


def test_password_is_hashed_and_can_be_changed(tmp_path):
    path = tmp_path / "gui_state.json"
    store = PasswordStore(path, initial_password="1234")
    raw = path.read_text()
    assert "1234" not in raw and "scrypt" in raw
    assert store.check("1234") and not store.check("0000")
    assert store.change("wrong", "abcd") != ""
    assert store.change("1234", "ab") != ""
    assert store.change("1234", "new-pw") == ""
    again = PasswordStore(path, initial_password="1234")  # the initial password no longer counts
    assert again.check("new-pw") and not again.check("1234")


def test_config_cache_fallback_when_offline(tmp_path):
    fake = FakeStation()
    fake.config = StationConfig(teach=TeachSettings(exemplars=5))
    client = StationClient("http://s", transport=fake.transport)
    monitor = StationMonitor(client, JsonCache(tmp_path))
    monitor.poll_once()
    assert monitor.snapshot.config.config.teach.exemplars == 5
    # reboot while the workstation is down
    fake.down = True
    fresh = StationMonitor(client, JsonCache(tmp_path), offline_after_failures=2)
    assert fresh.snapshot.config_from_cache
    assert fresh.snapshot.config.config.teach.exemplars == 5
    assert fresh.snapshot.catalog is not None
    fresh.poll_once()
    fresh.poll_once()
    assert fresh.snapshot.connection == "offline" and fresh.snapshot.config.config.teach.exemplars == 5
    fake.down = False
    fresh.poll_once()
    assert fresh.snapshot.ready and not fresh.snapshot.config_from_cache


def test_local_config_toml_and_env(tmp_path, monkeypatch):
    from enaible2_gui.config import AppConfig

    toml = tmp_path / "gui.toml"
    toml.write_text('backend = "remote"\n[server]\nurl = "http://192.0.2.5:8000"\n[gpio]\nshaker_pin = 7\n')
    monkeypatch.setenv("BPS_CONFIG_FILE", str(toml))
    monkeypatch.setenv("BPS_GPIO__RED_PIN", "12")
    cfg = AppConfig()
    assert cfg.server.url == "http://192.0.2.5:8000"
    assert (cfg.gpio.shaker_pin, cfg.gpio.red_pin, cfg.gpio.green_pin) == (7, 12, 32)


def test_smoke_start_offscreen(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        BPS_SMOKE="1",
        BPS_BACKEND="fake",
        BPS_CAMERA__BACKEND="dummy",
        BPS_GPIO__BACKEND="mock",
        QT_QPA_PLATFORM="offscreen",
        BPS_STATE_DIR=str(tmp_path),
        BPS_CONFIG_FILE="",
        PYTHONPATH=str(root / "src"),
    )
    result = subprocess.run(
        [sys.executable, str(root / "src" / "main.py")],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Smoke OK" in result.stdout
    assert (tmp_path / "logs" / "gui.log").exists()
    assert json.loads((tmp_path / "gui_state.json").read_text())["settings_password"]["algo"] == "scrypt"
