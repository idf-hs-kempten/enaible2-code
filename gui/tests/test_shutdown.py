import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from enaible2_core.station.api import PowerOffOut

from conftest import process_until
from enaible2_gui.client.api import RetryableApiError, StationClient, TransportError
from enaible2_gui.config import AppConfig
from enaible2_gui.controllers import app_controller
from enaible2_gui.controllers.app_controller import POWEROFF_CMD, AppController
from enaible2_gui.qt.dispatch import init_dispatcher


@pytest.fixture(autouse=True)
def quick(monkeypatch, qapp):
    init_dispatcher()
    monkeypatch.setattr(app_controller, "ANSWER_SHOW_S", 0.0)


def ok_run(order):
    return lambda cmd, **_: order.append(("jetson", cmd)) or subprocess.CompletedProcess(cmd, 0, "", "")


def make(tmp_path, monkeypatch, run):
    monkeypatch.setattr(app_controller.subprocess, "run", run)
    quits = []
    monkeypatch.setattr(app_controller.QGuiApplication, "quit", lambda: quits.append(1))
    return AppController(AppConfig(state_dir=str(tmp_path))), quits


def test_on_the_station_powers_off_instead_of_quitting(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv(app_controller.STATION_ENV, "1")
    ctrl, quits = make(tmp_path, monkeypatch, ok_run(calls))
    ctrl.shutdown()
    assert ctrl.poweringOff and ctrl.wait_power_thread(5)
    assert calls == [("jetson", POWEROFF_CMD)]
    assert quits == []  # Restart=always would bring a quit GUI straight back


def test_refused_poweroff_is_reported_and_operation_resumes(tmp_path, monkeypatch):
    monkeypatch.setenv(app_controller.STATION_ENV, "1")
    ctrl, quits = make(
        tmp_path,
        monkeypatch,
        lambda cmd, **_: subprocess.CompletedProcess(cmd, 1, "", "Access denied\n"),
    )
    ctrl.shutdown()
    assert ctrl.wait_power_thread(5)
    assert process_until(lambda: not ctrl.poweringOff, 5)
    assert ctrl.powerOffError.startswith("Power off failed: Access denied")
    ctrl.dismissPowerOffError()
    assert ctrl.powerOffError == "" and quits == []


@pytest.mark.parametrize(
    ("station", "backend"), [(None, "remote"), ("", "remote"), ("0", "remote"), (None, "fake"), ("1", "fake")]
)
def test_outside_the_station_only_quits(tmp_path, monkeypatch, station, backend):
    monkeypatch.setenv("INVOCATION_ID", "abc")  # inherited from a systemd desktop session
    monkeypatch.delenv(app_controller.STATION_ENV, raising=False)
    if station is not None:
        monkeypatch.setenv(app_controller.STATION_ENV, station)
    monkeypatch.setattr(app_controller.subprocess, "run", lambda *a, **k: pytest.fail("powered off"))
    quits = []
    monkeypatch.setattr(app_controller.QGuiApplication, "quit", lambda: quits.append(1))
    ctrl = AppController(AppConfig(state_dir=str(tmp_path), backend=backend))
    ctrl.shutdown()
    assert quits == [1] and not ctrl.poweringOff


def test_the_systemd_unit_marks_the_station():
    unit = Path(__file__).parents[1] / "deploy" / "enaible2-gui.service"
    assert f"Environment={app_controller.STATION_ENV}=1" in unit.read_text(encoding="utf-8").splitlines()


class FakeClient:
    def __init__(self, order, error=None, answer=None, delay=0.0):
        self.order, self.error, self.answer, self.delay = order, error, answer, delay

    def poweroff_station(self, reason="", read_timeout_s=None):
        self.order.append(("workstation", reason, read_timeout_s))
        time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return self.answer or PowerOffOut(accepted=True, detail="Workstation shutting down")


class FakeWaker:
    def __init__(self):
        self.suppressed = False
        self.resumed = 0

    def suppress(self):
        self.suppressed = True

    def resume(self):
        self.suppressed = False
        self.resumed += 1


class FakeMonitor:
    def __init__(self, order):
        self.order = order

    def pause_and_wait(self, timeout_s):
        self.order.append(("pause",))
        return True

    def resume(self):
        self.order.append(("resume",))


def make_station_ctrl(tmp_path, monkeypatch, *, error=None, answer=None, delay=0.0, run=None, **config):
    monkeypatch.setenv(app_controller.STATION_ENV, "1")
    order = []
    monkeypatch.setattr(app_controller.subprocess, "run", run or ok_run(order))
    monkeypatch.setattr(app_controller.QGuiApplication, "quit", lambda: order.append(("quit",)))
    station = SimpleNamespace(
        client=FakeClient(order, error, answer, delay), waker=FakeWaker(), monitor=FakeMonitor(order)
    )
    ctrl = AppController(AppConfig(state_dir=str(tmp_path), **config), station=station)
    return ctrl, station, order


def test_monitor_paused_then_workstation_then_jetson(tmp_path, monkeypatch):
    ctrl, station, order = make_station_ctrl(tmp_path, monkeypatch)
    ctrl.shutdown()
    assert station.waker.suppressed  # no Wake-on-LAN while it powers off, already in the GUI thread
    assert ctrl.wait_power_thread(5)
    assert order == [
        ("pause",),
        ("workstation", "Power off at the Jetson", app_controller.POWEROFF_TIMEOUT_S),
        ("jetson", POWEROFF_CMD),
    ]
    assert app_controller.POWEROFF_TIMEOUT_S <= 3.0


def test_gui_thread_is_not_blocked(tmp_path, monkeypatch):
    done = threading.Event()

    def slow_run(cmd, **_):
        done.wait(2)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    ctrl, _, _order = make_station_ctrl(tmp_path, monkeypatch, delay=1.0, run=slow_run)
    started = time.monotonic()
    ctrl.shutdown()
    assert time.monotonic() - started < 0.2
    assert ctrl.poweringOff and ctrl.powerOffDetail  # the "shutting down" text shows at once
    done.set()
    assert ctrl.wait_power_thread(5)


def test_stays_on_answer_is_shown(tmp_path, monkeypatch):
    answer = PowerOffOut(accepted=True, workstation="stays_on", detail="Training in progress")
    ctrl, _, order = make_station_ctrl(tmp_path, monkeypatch, answer=answer)
    ctrl.shutdown()
    assert ctrl.wait_power_thread(5)
    assert process_until(lambda: "keeps training" in ctrl.powerOffDetail, 5)
    assert order[-1] == ("jetson", POWEROFF_CMD)


@pytest.mark.parametrize(
    "error",
    [
        TransportError("ConnectError: refused"),
        RetryableApiError(503, "poweroff_unavailable", "missing", False),
    ],
)
def test_unreachable_workstation_does_not_block_the_jetson(tmp_path, monkeypatch, error):
    ctrl, _, order = make_station_ctrl(tmp_path, monkeypatch, error=error)
    ctrl.shutdown()
    assert ctrl.wait_power_thread(5)
    assert order[-1] == ("jetson", POWEROFF_CMD)


def test_failed_jetson_poweroff_reenables_monitor_and_wake_on_lan(tmp_path, monkeypatch):
    ctrl, station, order = make_station_ctrl(
        tmp_path, monkeypatch, run=lambda cmd, **_: subprocess.CompletedProcess(cmd, 1, "", "polkit")
    )
    ctrl.shutdown()
    assert ctrl.wait_power_thread(5)
    assert process_until(lambda: not ctrl.poweringOff, 5)
    assert order[-1] == ("resume",)
    assert not station.waker.suppressed and station.waker.resumed == 1
    assert "polkit" in ctrl.powerOffError


def test_workstation_left_alone(tmp_path, monkeypatch):
    ctrl, _, order = make_station_ctrl(tmp_path, monkeypatch, power={"shutdown_workstation": False})
    assert ctrl.powerPlan["mode"] == "jetson"
    assert ctrl.powerPlan["title"] == "Only the Jetson will be powered off. The workstation stays on."
    ctrl.shutdown()
    assert ctrl.wait_power_thread(5)
    assert order == [("jetson", POWEROFF_CMD)]


def test_development_never_powers_off_the_workstation(tmp_path, monkeypatch):
    ctrl, _, order = make_station_ctrl(tmp_path, monkeypatch)
    monkeypatch.delenv(app_controller.STATION_ENV)
    ctrl.shutdown()
    assert order == [("quit",)]


def test_dialog_texts_without_and_with_training(qapp, tmp_path, monkeypatch):
    from enaible2_core.station.api import HealthOut

    from enaible2_gui.core.monitor import Snapshot
    from enaible2_gui.services import StationState

    state = StationState(
        Snapshot(connection="online", health=HealthOut(service="inference", status="ready", ready=True))
    )
    station = SimpleNamespace(state=state, client=None, waker=None)
    ctrl = AppController(AppConfig(state_dir=str(tmp_path)), station=station)
    changes = []
    ctrl.powerChanged.connect(lambda: changes.append(1))
    assert ctrl.powerPlan["mode"] == "both"
    assert ctrl.powerPlan["title"] == "Jetson and workstation will be powered off."

    state.set_snapshot(
        Snapshot(
            connection="online",
            health=HealthOut(
                service="inference", status="starting", ready=False, inspection_blocked="training"
            ),
        )
    )
    assert changes  # the open dialog follows the state
    assert ctrl.powerPlan["mode"] == "jetson_training"
    assert ctrl.powerPlan["title"] == (
        "Only the Jetson will be powered off. The workstation keeps training and powers itself "
        "off when training succeeds."
    )


def test_no_health_poll_after_poweroff_request(qapp, tmp_path, monkeypatch):
    from enaible2_gui.client.fake_server import FakeStation
    from enaible2_gui.core.cache import JsonCache
    from enaible2_gui.core.monitor import StationMonitor

    monkeypatch.setenv(app_controller.STATION_ENV, "1")
    order = []
    monkeypatch.setattr(app_controller.subprocess, "run", ok_run(order))
    fake = FakeStation()
    fake.block_training = True
    fake.latency_s = 0.01
    client = StationClient("http://station", transport=fake.transport)
    monitor = StationMonitor(client, JsonCache(tmp_path / "cache"), interval_s=0.01)
    monitor.start()
    try:
        assert process_until(lambda: fake.requests.count(("GET", "/health")) >= 3, 5)
        station = SimpleNamespace(client=client, waker=FakeWaker(), monitor=monitor)
        ctrl = AppController(AppConfig(state_dir=str(tmp_path)), station=station)
        ctrl.shutdown()
        assert ctrl.wait_power_thread(5)
        time.sleep(0.2)  # the monitor would poll several times by now
        post = fake.requests.index(("POST", "/station/poweroff"))
        assert ("GET", "/health") not in fake.requests[post:]
        assert fake.poweroff_reasons == ["Power off at the Jetson"]
        assert order == [("jetson", POWEROFF_CMD)]
        assert monitor.paused
    finally:
        monitor.stop()
        client.close()
