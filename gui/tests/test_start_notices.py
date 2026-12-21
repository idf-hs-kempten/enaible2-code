import pytest
from enaible2_core.station.api import ConfigOut, HealthOut
from PySide6.QtCore import QObject, Signal

from enaible2_gui.client.api import INCOMPATIBLE_TEXT, IncompatibleError, _parse, describe_error
from enaible2_gui.core.cache import JsonCache
from enaible2_gui.core.monitor import Snapshot, StationMonitor


def newer_config(client) -> dict:
    body = client.request("GET", "/config").json()
    body["config"]["training"]["future_key"] = 5
    return body


def test_unknown_field_is_a_version_skew_not_a_crash(client):
    with pytest.raises(IncompatibleError, match=r"config\.training\.future_key") as caught:
        _parse(ConfigOut, newer_config(client))
    assert describe_error(caught.value) == INCOMPATIBLE_TEXT


def test_monitor_keeps_running_and_marks_the_skew(client, tmp_path, monkeypatch):
    body = newer_config(client)
    monkeypatch.setattr(client, "get_config", lambda: _parse(ConfigOut, body))
    monitor = StationMonitor(client, JsonCache(tmp_path))
    monitor.poll_once()
    snap = monitor.snapshot
    assert snap.connection == "online" and "future_key" in snap.incompatible


class _State(QObject):
    snapshotChanged = Signal()

    def __init__(self, snapshot: Snapshot) -> None:
        super().__init__()
        self.snapshot = snapshot


class _Station:
    def __init__(self, snapshot: Snapshot) -> None:
        self.state = _State(snapshot)


def online(detail: str, incompatible: str = "") -> Snapshot:
    health = HealthOut(service="inference", status="ready", ready=True, detail=detail)
    return Snapshot(connection="online", health=health, incompatible=incompatible)


def test_version_notice_names_both_releases_and_stays_dismissed(qapp, tmp_path):
    from enaible2_gui.controllers.notice_controller import NoticeController

    station = _Station(online("enaible2-inference 1.3.0: ready"))
    notices = NoticeController(station, tmp_path, jetson_version="1.2.0")
    (item,) = notices.items
    assert item["title"] == "Software versions do not match"
    assert "Workstation 1.3.0, Jetson 1.2.0" in item["text"]
    assert "blocked" not in item["text"]
    notices.dismiss(item["key"])
    assert not notices.items

    # Answers that do not fit are a new notice: inspection is blocked.
    station.state.snapshot = online("enaible2-inference 1.3.0: ready", "ConfigOut: x")
    station.state.snapshotChanged.emit()
    (item,) = notices.items
    assert "blocked" in item["text"]


def test_same_release_shows_nothing(qapp, tmp_path):
    from enaible2_gui.controllers.notice_controller import NoticeController

    station = _Station(online("enaible2-inference 1.3.0: ready"))
    assert not NoticeController(station, tmp_path, jetson_version="1.3.0").items


def test_missing_touch_guard_is_a_start_notice(qapp, tmp_path):
    from enaible2_gui.controllers.notice_controller import NoticeController

    notices = NoticeController(_Station(Snapshot()), tmp_path, touch_guard="missing")
    (item,) = notices.items
    assert item["key"] == "touchguard" and item["title"] == "Touch guard not active"
    notices.dismiss("touchguard")
    assert not notices.items
    assert not NoticeController(_Station(Snapshot()), tmp_path, touch_guard="ok").items


def test_home_blocks_inspection_on_version_skew(qapp, tmp_path):
    from enaible2_gui.backend.services import SqliteRepository
    from enaible2_gui.controllers.home_controller import HomeController
    from enaible2_gui.qt.dispatch import init_dispatcher
    from enaible2_gui.services import StationState

    init_dispatcher()
    state = StationState()
    state.set_camera("connected", "dummy")
    home = HomeController(SqliteRepository(tmp_path / "c.db"), state)
    state.set_snapshot(online("enaible2-inference 1.3.0: ready", "ConfigOut: x"))
    assert home._derive() == ("fault", INCOMPATIBLE_TEXT)


def test_main_window_shows_notices_in_a_modal_and_acknowledges_all(qapp, tmp_path):
    from pathlib import Path

    import shiboken6
    from PySide6.QtCore import Property, QUrl, Slot
    from PySide6.QtQml import QQmlApplicationEngine

    from conftest import process_until
    from enaible2_gui.config import AppConfig
    from enaible2_gui.controllers.app_controller import AppController
    from enaible2_gui.controllers.keyboard_controller import KeyboardController
    from enaible2_gui.fonts import register_fonts

    class FakeNotices(QObject):
        changed = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._items = [
                {"key": "auto:j1", "tone": "ok", "title": "New model active", "text": "t", "lines": []}
            ]
            self.dismissed: list[str] = []

        @Property(list, notify=changed)
        def items(self) -> list:
            return self._items

        @Slot(str)
        def dismiss(self, key: str) -> None:
            self.dismissed.append(key)
            self._items = [i for i in self._items if i["key"] != key]
            self.changed.emit()

    ui = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"
    register_fonts()
    page = tmp_path / "Empty.qml"
    page.write_text("import QtQuick\nItem {}", encoding="utf-8")
    config = AppConfig(
        state_dir=str(tmp_path),
        fullscreen=False,
        start_page=QUrl.fromLocalFile(str(page)).toString(),
        virtual_keyboard="never",
    )
    controller = AppController(config, notices=["Catalog rebuilt"])
    notices = FakeNotices()
    engine = QQmlApplicationEngine()
    keyboard = KeyboardController(config, engine)
    engine.addImportPath(str(ui))
    context = engine.rootContext()
    context.setContextProperty("app", controller)
    context.setContextProperty("keyboard", keyboard)
    context.setContextProperty("stationNotices", notices)
    warnings = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.load(QUrl.fromLocalFile(str(ui / "Main.qml")))
    assert engine.rootObjects(), warnings
    window = engine.rootObjects()[0]
    try:
        dialog = window.findChild(QObject, "noticeDialog")
        assert process_until(lambda: dialog.property("opened"))
        assert dialog.property("title") == "Notices"  # two notices: startup and workstation
        dialog.acknowledge()
        assert process_until(lambda: not dialog.property("visible"))
        assert notices.dismissed == ["auto:j1"] and controller.notices == []
        assert warnings == []
    finally:
        window.close()
        shiboken6.delete(engine)
