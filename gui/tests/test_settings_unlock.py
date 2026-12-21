import threading
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QMetaObject, QObject, QPointF, QTimer, QUrl
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtTest import QTest

from conftest import SYSTEM_TRIGGER_STUB, process_until
from enaible2_gui.config import AppConfig
from enaible2_gui.controllers.app_controller import EXIT_MAINTENANCE, AppController
from enaible2_gui.core.password import PasswordStore
from enaible2_gui.fonts import register_fonts
from enaible2_gui.qt.dispatch import init_dispatcher

UI = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"


def test_password_verification_does_not_block_gui(qapp, tmp_path, monkeypatch):
    init_dispatcher()
    store = PasswordStore(tmp_path / "password.json")
    controller = AppController(AppConfig(state_dir=str(tmp_path)), passwords=store)
    release = threading.Event()
    started = threading.Event()
    threads = []
    answers = []
    ticks = []

    def slow_check(password):
        threads.append(threading.get_ident())
        started.set()
        assert release.wait(5)
        return password == "1234"

    monkeypatch.setattr(store, "check", slow_check)
    controller.passwordChecked.connect(lambda request, accepted: answers.append((request, accepted)))
    request = controller.checkPasswordAsync("1234")
    try:
        assert process_until(started.is_set)
        QTimer.singleShot(0, lambda: ticks.append(True))
        assert process_until(lambda: bool(ticks))
        assert not answers
        assert len(threads) == 1
        assert threads[0] != threading.get_ident()
    finally:
        release.set()
        assert process_until(lambda: bool(answers))
    assert answers == [(request, True)]


@pytest.fixture
def unlock_ui(qapp, tmp_path, monkeypatch):
    register_fonts()
    pending = []

    def defer(work, done, failed):
        pending.append((done, failed))

    monkeypatch.setattr("enaible2_gui.controllers.app_controller.run_task", defer)
    store = PasswordStore(tmp_path / "password.json")
    controller = AppController(AppConfig(state_dir=str(tmp_path)), passwords=store)
    engine = QQmlApplicationEngine()
    engine.addImportPath(str(UI))
    engine.rootContext().setContextProperty("app", controller)
    warnings = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.loadData(
        b"""
import QtQuick
import QtQuick.Controls.Basic
import "dialogs" as Dialogs
import "pages/settings" as Settings
ApplicationWindow {
    visible: true; width: 1366; height: 768
    property real keyboardInset: 0
    property int acceptedCount: 0
    QtObject { id: system; property string message: ""; property bool messageIsError: false; @SYSTEM_TRIGGER@ }
    Settings.SystemTab { objectName: "systemForm"; anchors.fill: parent; visible: false }
    Dialogs.PasswordDialog { objectName: "password"; onAccepted: acceptedCount++ }
}
""".replace(b"@SYSTEM_TRIGGER@", SYSTEM_TRIGGER_STUB.encode()),
        QUrl.fromLocalFile(str(UI / "unlock-test.qml")),
    )
    assert engine.rootObjects(), warnings
    window = engine.rootObjects()[0]
    dialog = window.findChild(QObject, "password")
    yield window, dialog, pending
    window.close()
    shiboken6.delete(engine)
    assert warnings == []


def test_unlock_ignores_canceled_results_and_allows_retry(unlock_ui):
    window, dialog, pending = unlock_ui
    QMetaObject.invokeMethod(dialog, "open")
    assert process_until(lambda: dialog.property("opened"))
    field = window.findChild(QObject, "settingsPasswordInput")
    field.setProperty("text", "1234")
    QMetaObject.invokeMethod(dialog, "tryUnlock")
    assert dialog.property("checking")
    assert field.property("enabled")
    assert field.property("activeFocus")
    QMetaObject.invokeMethod(dialog, "tryUnlock")
    assert len(pending) == 1  # Duplicate taps cannot start another check.

    QMetaObject.invokeMethod(dialog, "close")
    assert process_until(lambda: not dialog.property("opened"))
    QMetaObject.invokeMethod(dialog, "open")
    assert process_until(lambda: dialog.property("opened"))
    field.setProperty("text", "wrong")
    QMetaObject.invokeMethod(dialog, "tryUnlock")
    pending[0][0](True)  # An earlier success must not unlock the reopened dialog.
    assert window.property("acceptedCount") == 0
    assert dialog.property("checking")
    pending[1][0](False)
    assert not dialog.property("checking")
    assert dialog.property("opened")
    assert dialog.property("error") == "Wrong password. Please try again."
    assert field.property("text") == ""
    assert field.property("enabled")
    assert field.property("activeFocus")

    field.setProperty("text", "1234")
    QMetaObject.invokeMethod(dialog, "tryUnlock")
    pending[2][0](True)
    assert process_until(lambda: not dialog.property("opened"))
    assert window.property("acceptedCount") == 1


def test_system_maintenance_exit_requires_confirmation(unlock_ui, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtQuick import QQuickItem

    window, _, _ = unlock_ui
    window.findChild(QObject, "systemForm").setProperty("visible", True)
    exits = []
    monkeypatch.setattr("enaible2_gui.controllers.app_controller.QGuiApplication.exit", exits.append)
    button = window.findChild(QQuickItem, "maintenanceExitButton")
    dialog = window.findChild(QObject, "maintenanceExitDialog")

    def click(item):
        QTest.mouseClick(
            window, Qt.LeftButton, pos=item.mapToScene(QPointF(item.width() / 2, item.height() / 2)).toPoint()
        )

    QTest.qWait(50)
    click(button)
    assert process_until(lambda: dialog.property("opened"))
    assert exits == []
    QMetaObject.invokeMethod(dialog, "close")
    QTest.qWait(50)
    assert exits == []
    click(button)
    assert process_until(lambda: dialog.property("opened"))
    QTest.qWait(50)
    click(window.findChild(QQuickItem, "maintenanceExitConfirm"))
    assert exits == [EXIT_MAINTENANCE]


def test_unlock_failure_restores_input_without_accepting(unlock_ui):
    window, dialog, pending = unlock_ui
    QMetaObject.invokeMethod(dialog, "open")
    assert process_until(lambda: dialog.property("opened"))
    QMetaObject.invokeMethod(dialog, "tryUnlock")
    pending[0][1](RuntimeError("verification failed"))
    assert not dialog.property("checking")
    assert dialog.property("opened")
    assert window.property("acceptedCount") == 0


def test_password_change_runs_off_gui_thread_and_persists(qapp, tmp_path, monkeypatch):
    init_dispatcher()
    path = tmp_path / "password.json"
    store = PasswordStore(path, "1234")
    controller = AppController(AppConfig(state_dir=str(tmp_path)), passwords=store)
    release, started = threading.Event(), threading.Event()
    answers, threads, ticks = [], [], []
    original = store.change

    def slow_change(old, new):
        threads.append(threading.get_ident())
        started.set()
        assert release.wait(5)
        return original(old, new)

    monkeypatch.setattr(store, "change", slow_change)
    controller.passwordChanged.connect(lambda request, error: answers.append((request, error)))
    request = controller.changePasswordAsync("1234", "5678", "5678")
    try:
        assert process_until(started.is_set)
        QTimer.singleShot(0, lambda: ticks.append(True))
        assert process_until(lambda: bool(ticks))
        assert not answers
        assert len(threads) == 1 and threads[0] != threading.get_ident()
    finally:
        release.set()
        assert process_until(lambda: bool(answers))
    assert answers == [(request, "")]
    saved = PasswordStore(path)
    assert saved.check("5678") and not saved.check("1234")


def test_system_password_change_handles_retry_and_worker_failure(unlock_ui):
    window, _, pending = unlock_ui
    form = window.findChild(QObject, "systemForm")
    form.setProperty("visible", True)
    fields = [
        window.findChild(QObject, name)
        for name in ("systemPasswordInput", "systemNewPasswordInput", "systemRepeatPasswordInput")
    ]
    for field, value in zip(fields, ("wrong", "5678", "5678"), strict=True):
        field.setProperty("text", value)
    QMetaObject.invokeMethod(form, "changePassword")
    assert form.property("pwChanging")
    assert all(not field.property("enabled") for field in fields)
    QMetaObject.invokeMethod(form, "changePassword")
    assert len(pending) == 1
    pending[0][0]("The current password is wrong.")
    assert not form.property("pwChanging")
    assert form.property("pwError")
    assert form.property("pwMessage") == "The current password is wrong."
    assert all(field.property("text") == "" and field.property("enabled") for field in fields)
    QMetaObject.invokeMethod(form, "changePassword")
    pending[1][1](OSError("write failed"))
    assert not form.property("pwChanging")
    assert form.property("pwError")
    QMetaObject.invokeMethod(form, "changePassword")
    pending[2][0]("")
    assert not form.property("pwChanging")
    assert not form.property("pwError")
    assert form.property("pwMessage") == "Password changed."


def test_unlock_dialog_and_buttons_keep_geometry_with_keyboard(unlock_ui):
    window, dialog, pending = unlock_ui
    window.setProperty("keyboardInset", 427)
    QMetaObject.invokeMethod(dialog, "open")
    assert process_until(lambda: dialog.property("opened"))
    QTest.qWait(50)
    cancel = window.findChild(QObject, "settingsCancelButton")
    unlock = window.findChild(QObject, "settingsUnlockButton")

    def geometry():
        return (
            dialog.property("y"),
            dialog.property("height"),
            cancel.mapToScene(QPointF(0, 0)),
            cancel.width(),
            unlock.mapToScene(QPointF(0, 0)),
            unlock.width(),
        )

    baseline = geometry()
    assert dialog.property("height") == dialog.property("implicitHeight")
    assert dialog.property("y") + dialog.property("height") <= window.height() - 427 - 12
    assert cancel.width() == unlock.width()
    assert abs(cancel.x() - (cancel.parentItem().width() - unlock.x() - unlock.width())) <= 1
    assert unlock.mapToScene(QPointF(0, unlock.height())).y() <= 768 - 427
    QMetaObject.invokeMethod(dialog, "tryUnlock")
    QTest.qWait(30)
    assert geometry() == baseline
    pending[0][0](False)
    QTest.qWait(30)
    assert geometry() == baseline
