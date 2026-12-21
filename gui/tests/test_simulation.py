"""Simulated hardware is named on every page and never feeds a real workstation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from enaible2_gui.backend.services import SqliteRepository
from enaible2_gui.client.fake_server import FakeStation
from enaible2_gui.config import AppConfig
from enaible2_gui.controllers import CaptureController, CatalogController
from enaible2_gui.controllers.app_controller import AppController
from enaible2_gui.core.training_lock import TEACH_SIMULATED
from enaible2_gui.hardware.gpio import MockGpio
from enaible2_gui.qt.dispatch import init_dispatcher
from enaible2_gui.services import Station


class _Signal:
    def connect(self, _slot):
        pass


def _app(tmp_path, backend, camera, gpio, fault=""):
    state = SimpleNamespace(
        camera_kind=camera,
        gpio_kind=gpio,
        gpio_fault=fault,
        snapshotChanged=_Signal(),
        snapshot=SimpleNamespace(connection="unknown", ready=False),
        training_blocked="",
    )
    controller = AppController(AppConfig(state_dir=str(tmp_path), backend=backend))
    controller._station = SimpleNamespace(state=state)
    return controller


@pytest.mark.parametrize(
    ("backend", "camera", "gpio", "fault", "banner", "manual"),
    [
        ("remote", "pyspin", "jetson", "", "", False),
        ("remote", "pyspin-bridge", "mock", "no GPIO", "", False),  # a fault, shown as one
        ("remote", "dummy", "mock", "", "SIMULATION: camera, shaker and traffic light", True),
        ("fake", "dummy", "mock", "", "SIMULATION: results, camera, shaker and traffic light", True),
        ("fake", "pyspin", "jetson", "", "SIMULATION: results", True),
    ],
)
def test_the_banner_names_what_is_simulated(qapp, tmp_path, backend, camera, gpio, fault, banner, manual):
    app = _app(tmp_path, backend, camera, gpio, fault)
    assert app.simulation == banner
    assert app.testMode is manual


@pytest.mark.parametrize("backend", ["remote", "fake"])
def test_dummy_pictures_are_not_uploaded_to_a_real_workstation(qapp, tmp_path, backend):
    init_dispatcher()
    fake = FakeStation()
    config = AppConfig(
        state_dir=str(tmp_path), backend=backend, camera={"backend": "dummy"}, gpio={"backend": "mock"}
    )
    station = Station(config, transport=fake.transport, gpio=MockGpio())
    repo = SqliteRepository(tmp_path / "c.db")
    try:
        capture = CaptureController(station, CatalogController(repo, station.state))
        expected = TEACH_SIMULATED if backend == "remote" else ""
        assert capture.lockText == expected and capture.teachLocked is bool(expected)
        assert capture.begin("200-001", "New part") == expected
        assert capture.active is not bool(expected)
        if expected:
            assert capture.beginAdd(repo.list_parts()[0].class_number) == expected
    finally:
        station.stop()
        repo._conn.close()
