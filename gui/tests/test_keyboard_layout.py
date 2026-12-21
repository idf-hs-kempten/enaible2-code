import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

from unittest.mock import patch

import shiboken6
from PySide6.QtCore import QMetaObject, QPointF, Qt, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest

from conftest import SYSTEM_TRIGGER_STUB
from enaible2_gui.config import AppConfig
from enaible2_gui.controllers.keyboard_controller import KeyboardController

UI_DIR = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"
HARNESS = b"""
import QtQuick
import QtQuick.Controls.Basic
import Bps
import "dialogs" as Dialogs
import "pages/settings" as Settings
ApplicationWindow {
    id: window
    visible: true; width: 1366; height: 768
    property real keyboardInset: 0
    property int page: 0
    QtObject { id: app; property string version: "test"
        function changePassword(a, b, c) { return ""; } }
    QtObject { id: system; property string message: ""; property bool messageIsError: false
        function testTrafficLight() {} function testShaker() {} @SYSTEM_TRIGGER@ }
    QtObject { id: catalog; property var bags: [
        { id: "1", pNumber: 1 }, { id: "2", pNumber: 2 },
        { id: "3", pNumber: 3 }, { id: "4", pNumber: 4 },
        { id: "5", pNumber: 5 }, { id: "6", pNumber: 6 },
        { id: "7", pNumber: 7 }, { id: "8", pNumber: 8 },
        { id: "9", pNumber: 9 }, { id: "10", pNumber: 10 },
        { id: "11", pNumber: 11 }, { id: "12", pNumber: 12 }
    ] }
    Item { objectName: "pageFrame"; anchors.fill: parent }
    Settings.SystemTab { objectName: "systemForm"; anchors.fill: parent; visible: window.page === 1 }
    KeyboardScrollView {
        objectName: "longForm"; anchors.fill: parent; visible: window.page === 2
        contentHeight: 1400
        Item {
            width: parent.width; height: 1400
            AppTextField { objectName: "upperInput"; y: 20; width: 500 }
            AppTextField { objectName: "numberInput"; y: 800; width: 500; inputMethodHints: Qt.ImhDigitsOnly }
            AppTextArea { objectName: "longInput"; y: 900; width: 500; rows: 18 }
        }
    }
    Dialogs.PasswordDialog { id: password; objectName: "passwordDialog" }
    Dialogs.BagPickerDialog { id: bags; objectName: "bagDialog" }
    function openPassword() { password.open(); }
    function closePassword() { password.close(); }
    function openBags() { bags.open(); }
}
""".replace(b"@SYSTEM_TRIGGER@", SYSTEM_TRIGGER_STUB.encode())


class KeyboardLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QGuiApplication.instance() or QGuiApplication([])

    def setUp(self):
        self.engine = QQmlApplicationEngine()
        self.controller = KeyboardController(AppConfig(virtual_keyboard="always"), self.engine)
        self.app.installEventFilter(self.controller)
        self.engine.rootContext().setContextProperty("keyboard", self.controller)
        self.engine.addImportPath(str(UI_DIR))
        self.warnings = []
        self.engine.warnings.connect(lambda errors: self.warnings.extend(e.toString() for e in errors))
        self.engine.loadData(HARNESS, QUrl.fromLocalFile(str(UI_DIR / "keyboard-test.qml")))
        self.assertTrue(self.engine.rootObjects(), self.warnings)
        self.window = self.engine.rootObjects()[0]
        self.window.requestActivate()
        QTest.qWait(80)

    def tearDown(self):
        self.app.removeEventFilter(self.controller)
        self.window.close()
        shiboken6.delete(self.engine)
        self.assertEqual(self.warnings, [])

    def item(self, name):
        result = self.window.findChild(QQuickItem, name)
        self.assertIsNotNone(result, name)
        return result

    def assert_visible_above_keyboard(self, item, cursor=False):
        rect = item.property("cursorRectangle") if cursor else item.boundingRect()
        top = item.mapToScene(rect.topLeft()).y()
        bottom = item.mapToScene(rect.bottomLeft()).y()
        self.assertGreaterEqual(top, -1)
        self.assertLessEqual(bottom, self.window.height() - self.window.property("keyboardInset") + 1)

    def test_password_dialog_stays_visible_and_returns_when_keyboard_closes(self):
        QMetaObject.invokeMethod(self.window, "openPassword")
        QTest.qWait(80)
        field = self.item("settingsPasswordInput")
        baseline = field.mapToScene(QPointF(0, 0)).y()
        self.window.setProperty("keyboardInset", 360)
        QTest.qWait(500)
        self.assertTrue(field.hasActiveFocus())
        self.assert_visible_above_keyboard(field)
        self.assertEqual(self.item("pageFrame").height(), 768)
        self.window.setProperty("keyboardInset", 0)
        QTest.qWait(300)
        self.assertAlmostEqual(field.mapToScene(QPointF(0, 0)).y(), baseline, delta=1)

    def test_lower_system_field_scrolls_into_view(self):
        self.window.setProperty("page", 1)
        field = self.item("systemPasswordInput")
        field.forceActiveFocus()
        self.window.setProperty("keyboardInset", 420)
        QTest.qWait(500)
        self.assert_visible_above_keyboard(field)
        self.assertEqual(self.item("systemForm").height(), 768)

    def test_bag_picker_numeric_field_remains_accessible(self):
        QMetaObject.invokeMethod(self.window, "openBags")
        QTest.qWait(80)
        fields = self.window.findChildren(QQuickItem)
        field = next(f for f in fields if f.property("placeholderText") == "Enter P number …")
        field.forceActiveFocus()
        self.window.setProperty("keyboardInset", 420)
        QTest.qWait(500)
        self.assert_visible_above_keyboard(field)

    def test_bag_tiles_keep_touch_size_when_keyboard_opens(self):
        QMetaObject.invokeMethod(self.window, "openBags")
        QTest.qWait(80)
        for inset in (350, 427, 0):
            self.window.setProperty("keyboardInset", inset)
            QTest.qWait(350)
            grid = self.item("bagPickerGrid")
            tiles = sorted(
                [item for item in grid.childItems() if item.objectName().startswith("bagPickerTile")],
                key=lambda item: item.property("index"),
            )
            self.assertEqual(len(tiles), 12)
            for tile in tiles:
                self.assertGreaterEqual(tile.height(), 80)
            for row in range(2):
                upper = tiles[row * 4]
                lower = tiles[(row + 1) * 4]
                self.assertGreaterEqual(lower.y(), upper.y() + upper.height() + 11)
            if inset:
                flick = grid.parentItem()
                while flick and flick.property("contentY") is None:
                    flick = flick.parentItem()
                self.assertIsNotNone(flick)
                self.assertGreater(flick.property("contentHeight"), flick.height())
                flick.setProperty("contentY", flick.property("contentHeight") - flick.height())
                QTest.qWait(80)
                self.assert_visible_above_keyboard(tiles[-1])

    def test_switch_fields_and_follow_multiline_cursor(self):
        self.window.setProperty("page", 2)
        self.window.setProperty("keyboardInset", 360)
        number = self.item("numberInput")
        number.forceActiveFocus()
        QTest.qWait(500)
        self.assert_visible_above_keyboard(number)
        upper = self.item("upperInput")
        upper.forceActiveFocus()
        QTest.qWait(500)
        self.assert_visible_above_keyboard(upper)
        text = self.item("longInput")
        text.setProperty("text", "\n".join(f"Line {n}" for n in range(18)))
        text.setProperty("cursorPosition", len(text.property("text")))
        text.forceActiveFocus()
        QTest.qWait(500)
        self.assert_visible_above_keyboard(text, cursor=True)

    def test_click_outside_clears_focus_and_field_click_reopens(self):
        self.window.setProperty("page", 2)
        field = self.item("upperInput")
        with patch.object(QGuiApplication, "inputMethod") as input_method:
            point = field.mapToScene(QPointF(30, 20)).toPoint()
            QTest.mousePress(self.window, Qt.LeftButton, pos=point)
            QTest.qWait(30)
            input_method.reset_mock()
            QTest.mouseRelease(self.window, Qt.LeftButton, pos=point)
            QTest.qWait(30)
            self.assertTrue(field.hasActiveFocus())
            input_method.return_value.show.assert_called()
            input_method.reset_mock()
            QTest.mouseClick(self.window, Qt.LeftButton, pos=QPointF(700, 100).toPoint())
            QTest.qWait(30)
            self.assertFalse(field.hasActiveFocus())
            input_method.return_value.hide.assert_called()
            input_method.reset_mock()
            QTest.mouseClick(self.window, Qt.LeftButton, pos=point)
            QTest.qWait(30)
            self.assertTrue(field.hasActiveFocus())
            input_method.return_value.show.assert_called()
