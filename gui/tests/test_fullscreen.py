from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QWindow
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtTest import QTest

from conftest import process_until
from enaible2_gui.config import AppConfig
from enaible2_gui.controllers.app_controller import AppController
from enaible2_gui.controllers.keyboard_controller import KeyboardController
from enaible2_gui.fonts import register_fonts

UI = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"


@pytest.mark.parametrize("fullscreen", [True, False])
def test_window_mode_changes(qapp, tmp_path, fullscreen):
    register_fonts()
    page = tmp_path / "Empty.qml"
    page.write_text("import QtQuick\nItem {}", encoding="utf-8")
    config = AppConfig(
        state_dir=str(tmp_path),
        fullscreen=fullscreen,
        start_page=QUrl.fromLocalFile(str(page)).toString(),
        virtual_keyboard="never",
    )
    controller = AppController(config)
    engine = QQmlApplicationEngine()
    keyboard = KeyboardController(config, engine)
    engine.addImportPath(str(UI))
    engine.rootContext().setContextProperty("app", controller)
    engine.rootContext().setContextProperty("keyboard", keyboard)
    warnings = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.load(QUrl.fromLocalFile(str(UI / "Main.qml")))
    assert engine.rootObjects(), warnings
    window = engine.rootObjects()[0]
    try:
        assert bool(window.flags() & Qt.FramelessWindowHint) == fullscreen
        if fullscreen:
            for change_state in (window.showNormal, window.showMaximized):
                change_state()
                assert process_until(lambda: window.visibility() == QWindow.Visibility.FullScreen)
            window.showMinimized()
            QTest.qWait(30)
            assert window.visibility() == QWindow.Visibility.Minimized
        else:
            window.showNormal()
            QTest.qWait(30)
            assert window.visibility() == QWindow.Visibility.Windowed
        # A pending restoration must never reopen a window that has been closed.
        window.showNormal()
        window.close()
        QTest.qWait(30)
        assert not window.isVisible()
        assert warnings == []
    finally:
        window.close()
        shiboken6.delete(engine)
