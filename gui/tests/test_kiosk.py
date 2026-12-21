import importlib.util
import json
import shutil
import subprocess
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from enaible2_gui.config import AppConfig
from enaible2_gui.controllers.app_controller import EXIT_MAINTENANCE, AppController
from enaible2_gui.tools import desktop_session

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
spec = importlib.util.spec_from_file_location("configure_kiosk", DEPLOY / "configure_kiosk.py")
assert spec is not None and spec.loader is not None
configure_kiosk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(configure_kiosk)


def test_install_update_restore_preserves_desktop_configuration(tmp_path):
    gdm = tmp_path / "etc/gdm3/custom.conf"
    gdm.parent.mkdir(parents=True)
    gdm.write_text("[daemon]\nWaylandEnable=true\n")
    configure_kiosk.configure(tmp_path, PurePosixPath("/opt/enaible2"), PurePosixPath("/home/station"))
    assert gdm.read_text() == "[daemon]\nWaylandEnable=true\n"
    assert not (tmp_path / "etc/X11/xorg.conf.d/90-enaible2-kiosk.conf").exists()
    assert not (tmp_path / "var/lib/AccountsService/users/station").exists()
    autostart = tmp_path / "home/station/.config/autostart/enaible2-desktop-session.desktop"
    assert "tools.desktop_session session" in autostart.read_text()
    indicator = tmp_path / "home/station/.config/autostart/nvpmodel_indicator.desktop"
    assert "Hidden=true" in indicator.read_text()
    extension = tmp_path / f"usr/share/gnome-shell/extensions/{desktop_session.EXTENSION}/extension.js"
    assert extension.exists()
    override = tmp_path / "etc/systemd/system/enaible2-gui.service.d/kiosk.conf"
    assert "run --executable /opt/enaible2/venv/bin/enaible2-gui" in override.read_text()
    configure_kiosk.configure(tmp_path, PurePosixPath("/opt/new"), PurePosixPath("/home/station"))
    assert "/opt/new/venv/bin/python" in autostart.read_text()
    configure_kiosk.restore(tmp_path)
    assert gdm.read_text() == "[daemon]\nWaylandEnable=true\n"
    assert not autostart.exists() and not extension.exists() and not override.exists()
    assert not indicator.exists()


def test_previous_bare_session_is_restored_before_installing_desktop_guard(tmp_path):
    backup = tmp_path / configure_kiosk.OLD_BACKUP
    original = backup / "files/etc/gdm3/custom.conf"
    original.parent.mkdir(parents=True)
    original.write_text("[daemon]\nAutomaticLogin=station\n")
    (backup / "originals.json").write_text(json.dumps({"etc/gdm3/custom.conf": True}))
    target = tmp_path / "etc/gdm3/custom.conf"
    target.parent.mkdir(parents=True)
    target.write_text("[daemon]\nAutomaticLogin=bare-kiosk\n")
    configure_kiosk.configure(tmp_path, PurePosixPath("/app"), PurePosixPath("/home/station"))
    assert target.read_text() == "[daemon]\nAutomaticLogin=station\n"


def test_handoff_passes_actual_display_authentication_and_session_bus(tmp_path, monkeypatch):
    cookie = tmp_path / "cookie"
    cookie.touch()
    environment = {
        "DISPLAY": ":1",
        "XAUTHORITY": str(cookie),
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
    }
    path = tmp_path / "session.json"
    path.write_text(json.dumps({"pid": 1234, "started": "5678", "environment": environment}))
    monkeypatch.setattr(desktop_session, "process_started", lambda _: "5678")
    expected = {**environment, "BPS_FULLSCREEN": "true", "BPS_TOUCH_GUARD": "ok"}
    assert desktop_session.read_session(path) == expected
    path.write_text(
        json.dumps({"pid": 1234, "started": "5678", "environment": environment, "touch_guard": False})
    )
    assert desktop_session.read_session(path)["BPS_TOUCH_GUARD"] == "missing"
    monkeypatch.setattr(desktop_session, "process_started", lambda _: "9999")
    assert desktop_session.read_session(path) is None


def test_gui_waits_for_session_and_preserves_watchdog_environment(tmp_path, monkeypatch):
    answers = iter([None, {"DISPLAY": ":1", "BPS_FULLSCREEN": "true"}])
    monkeypatch.setattr(desktop_session, "read_session", lambda _: next(answers))
    monkeypatch.setattr(desktop_session.time, "sleep", lambda _: None)
    monkeypatch.setenv("INVOCATION_ID", "watchdog-test")
    calls = []
    monkeypatch.setattr(desktop_session.os, "execve", lambda *args: calls.append(args))
    desktop_session.run_gui(tmp_path / "session.json", "/app/venv/bin/enaible2-gui")
    executable, argv, env = calls[0]
    assert executable == "/app/venv/bin/enaible2-gui" and argv == [executable]
    assert env["INVOCATION_ID"] == "watchdog-test" and env["DISPLAY"] == ":1"


def test_unavailable_touch_guard_still_hands_over_the_session_marked_unprotected(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop_session, "session_environment", lambda _: {"DISPLAY": ":1"})
    monkeypatch.setattr(desktop_session, "process_started", lambda _: "1234")

    def fail():
        raise RuntimeError("extension failed")

    monkeypatch.setattr(desktop_session, "enable_touch_guard", fail)
    path = tmp_path / "session.json"
    published = []

    def sleep(_):
        published.append(json.loads(path.read_text()))
        raise SystemExit(0)

    monkeypatch.setattr(desktop_session.time, "sleep", sleep)
    with pytest.raises(SystemExit):
        desktop_session.serve_session(path)
    assert published[0]["touch_guard"] is False and published[0]["environment"] == {"DISPLAY": ":1"}
    assert not path.exists()


def test_gui_starts_without_handoff_after_the_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop_session, "read_session", lambda _: None)
    monkeypatch.setenv("DISPLAY", ":0")
    calls = []
    monkeypatch.setattr(desktop_session.os, "execve", lambda *args: calls.append(args))
    desktop_session.run_gui(tmp_path / "session.json", "/app/venv/bin/enaible2-gui", wait_s=0)
    env = calls[0][2]
    assert env["DISPLAY"] == ":0" and env["BPS_TOUCH_GUARD"] == "missing"


def test_extension_must_respond_before_gui_is_allowed_to_start(monkeypatch):
    replies = iter(
        [
            SimpleNamespace(returncode=0),
            SimpleNamespace(returncode=0),
            SimpleNamespace(returncode=1, stdout=""),
            SimpleNamespace(returncode=0, stdout="(true,)\n"),
        ]
    )
    commands = []

    def run(command, **_):
        commands.append(command)
        return next(replies)

    monkeypatch.setattr(desktop_session.subprocess, "run", run)
    monkeypatch.setattr(desktop_session.time, "sleep", lambda _: None)
    desktop_session.enable_touch_guard()
    assert commands[0] == ["gsettings", "set", "org.gnome.shell", "disable-user-extensions", "false"]
    assert commands[1] == ["gnome-extensions", "enable", desktop_session.EXTENSION]
    assert len(commands) == 4


def test_maintenance_exit_suppresses_restart_and_does_not_power_off(qapp, tmp_path, monkeypatch):
    controller = AppController(AppConfig(state_dir=str(tmp_path)))
    exits = []
    monkeypatch.setattr("enaible2_gui.controllers.app_controller.QGuiApplication.exit", exits.append)
    monkeypatch.setattr(
        "enaible2_gui.controllers.app_controller.subprocess.run",
        lambda *a, **k: pytest.fail("maintenance must not call poweroff"),
    )
    controller.quitForMaintenance()
    assert exits == [EXIT_MAINTENANCE]
    unit = (DEPLOY / "enaible2-gui.service").read_text()
    assert f"RestartPreventExitStatus={EXIT_MAINTENANCE}" in unit
    assert "Restart=always" in unit and "ExecStopPost=" in unit


def test_gnome_touch_guard_behavior():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node needed for GNOME extension simulation")
    test = Path(__file__).with_name("gnome_touch_guard.test.cjs")
    extension = configure_kiosk.ASSETS / "extension.js"
    subprocess.run([node, str(test), str(extension)], check=True, capture_output=True)
