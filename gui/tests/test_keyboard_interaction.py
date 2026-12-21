import os
import subprocess
import sys
import unittest
from pathlib import Path

from conftest import SYSTEM_TRIGGER_STUB


class RealKeyboardTests(unittest.TestCase):
    def test_single_click_interactions(self):
        self.run_interactions("offscreen")

    @unittest.skipUnless(sys.platform == "win32", "Requires the Windows Qt platform")
    def test_native_windows_interactions(self):
        self.run_interactions("windows")

    def run_interactions(self, platform):
        root = Path(__file__).resolve().parents[1]
        env = dict(
            os.environ,
            QT_IM_MODULE="qtvirtualkeyboard",
            QT_VIRTUALKEYBOARD_DESKTOP_DISABLE="1",
            QT_VIRTUALKEYBOARD_STYLE="bpslight",
            QT_QPA_PLATFORM=platform,
            QT_QUICK_BACKEND="software",
            PYTHONPATH=str(root / "src"),
        )
        result = subprocess.run(
            [sys.executable, "-c", SCRIPT],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


SCRIPT = r'''
from pathlib import Path
from PySide6.QtCore import Q_ARG, QMetaObject, QObject, QPoint, QPointF, Qt, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest
from enaible2_gui.config import AppConfig
from enaible2_gui.controllers.keyboard_controller import KeyboardController
from enaible2_gui.fonts import register_fonts
app = QGuiApplication([])
register_fonts()
controller = KeyboardController(AppConfig(virtual_keyboard="always"))
app.installEventFilter(controller)
engine = QQmlApplicationEngine()
engine.rootContext().setContextProperty("keyboard", controller)
engine.addImportPath(str(Path("src/enaible2_gui/ui").resolve()))
warnings = []
engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
engine.loadData("""
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps
import "dialogs" as Dialogs
import "pages/settings" as Settings
ApplicationWindow {
    id: window
    visible: true; width: 1366; height: 768
    readonly property real keyboardInset: dock.visible ? height - dock.y : 0
    property bool showSystem: false
    QtObject {
        id: app
        property int request: 0
        signal passwordChecked(int request, bool accepted)
        function checkPasswordAsync(value) { return ++request; }
    }
    Dialogs.PasswordDialog { id: password; objectName: "passwordDialog" }
    function openPassword() { password.open(); }
    function passwordResult(accepted) { app.passwordChecked(app.request, accepted); }
    AppTextField { objectName: "first"; x: 20; y: 20; width: 400 }
    AppTextField { objectName: "second"; x: 450; y: 20; width: 400 }
    QtObject { id: system; property string message: ""; property bool messageIsError: false
        function testTrafficLight() {} function testShaker() {} @SYSTEM_TRIGGER@ }
    Button { objectName: "button"; x: 900; y: 20; text: "Action"
        property int clicks: 0; onClicked: clicks++ }
    AppModal { id: modal; objectName: "modal"; closeOnOutside: false
        title: "Input test"; preferredHeight: 600
        AppTextField { objectName: "popupField"; implicitHeight: 64; Layout.fillWidth: true }
        AppTextArea { objectName: "popupArea"; rows: 3; Layout.fillWidth: true }
    }
    function openModal() { modal.open(); }
    Settings.SystemTab { anchors.fill: parent; visible: window.showSystem }
    KeyboardDock { id: dock; objectName: "virtualKeyboardDock"; width: parent.width
        parent: Overlay.overlay.parent; z: Overlay.overlay.z + 1
        keyboardEnabled: true }
}
""".encode(), QUrl.fromLocalFile(str(Path("src/enaible2_gui/ui/keyboard-interaction-test.qml").resolve())))
assert engine.rootObjects(), warnings
window = engine.rootObjects()[0]
def wait_for(condition, timeout_ms=5000):
    # Poll instead of fixed sleeps: on a loaded machine the window and the input method
    # need longer, and a click on a window that is not active yet opens no keyboard.
    for _ in range(timeout_ms // 20):
        if condition():
            return True
        QTest.qWait(20)
    return condition()
window.requestActivate()
assert wait_for(window.isActive), "window not active"
QTest.qWait(100)
def click(x, y, visible):
    QTest.mouseClick(window, Qt.LeftButton, pos=QPoint(x, y))
    assert wait_for(lambda: app.inputMethod().isVisible() == visible), (x, y, visible)
    QTest.qWait(50)
for _ in range(3):
    click(50, 40, True)
    click(480, 40, True)
    assert window.activeFocusItem().objectName() == "second"
    click(880, 150, False)
# Reopen a still-focused field after manually hiding the keyboard.
click(50, 40, True)
keyboard_dock = window.findChild(QQuickItem, "virtualKeyboardDock")
assert abs(keyboard_dock.height() - window.height() * 0.45) <= 1

def walk(item):
    yield item
    for child in item.childItems():
        yield from walk(child)

letter_key = next(item for item in walk(keyboard_dock) if item.property("displayText") == "q")
assert letter_key.height() >= 48
point = letter_key.mapToScene(QPointF(letter_key.width()/2, letter_key.height()/2)).toPoint()
QTest.mouseClick(window, Qt.LeftButton, pos=point)
assert wait_for(lambda: window.findChild(QQuickItem, "first").property("text").lower() == "q")
app.inputMethod().hide()
assert wait_for(lambda: not app.inputMethod().isVisible())
click(50, 40, True)
# Dismissal does not depend on receiving a matching release.
QTest.mousePress(window, Qt.LeftButton, pos=QPoint(880, 150))
assert wait_for(lambda: not app.inputMethod().isVisible())
QTest.mouseRelease(window, Qt.LeftButton, pos=QPoint(880, 150))
QTest.qWait(300)
assert not app.inputMethod().isVisible()
click(50, 40, True)
click(920, 40, False)
assert window.findChild(QQuickItem, "button").property("clicks") == 1
device = QTest.createTouchDevice()
for x, y, visible in [(50, 40, True), (880, 150, False), (480, 40, True)]:
    QTest.touchEvent(window, device).press(0, QPoint(x, y), window).commit()
    QTest.qWait(50)
    QTest.touchEvent(window, device).release(0, QPoint(x, y), window).commit()
    assert wait_for(lambda: app.inputMethod().isVisible() == visible), ("touch", x, y, visible)
    QTest.qWait(50)
assert window.findChild(QQuickItem, "virtualKeyboardDock").width() == window.width()
# Real popup geometry moves with the animated keyboard inset.
QMetaObject.invokeMethod(window, "openModal")
QTest.qWait(300)
def click_item(name):
    item = window.findChild(QQuickItem, name)
    point = item.mapToScene(QPointF(30, 25)).toPoint()
    click(point.x(), point.y(), True)
    assert window.activeFocusItem() == item
for _ in range(3):
    click_item("popupField")
    click(50, 150, False)  # Modal overlay consumes the click.
    click_item("popupArea")
    click(50, 150, False)
click_item("popupField")
field = window.findChild(QQuickItem, "popupField")
point = field.mapToScene(QPointF(30, 25)).toPoint()
QTest.mouseDClick(window, Qt.LeftButton, pos=point)
QTest.qWait(300)
assert wait_for(lambda: app.inputMethod().isVisible())
click(50, 150, False)
click_item("popupField")
for name in ("popupArea", "popupField", "popupArea"):
    item = window.findChild(QQuickItem, name)
    point = item.mapToScene(QPointF(30, 25)).toPoint()
    QTest.touchEvent(window, device).press(0, point, window).commit()
    QTest.qWait(100)
    QTest.touchEvent(window, device).release(0, point, window).commit()
    assert wait_for(lambda: app.inputMethod().isVisible() and window.activeFocusItem() == item)
click(50, 150, False)
click_item("popupField")
# Submit with a held pointer: the keyboard must stay open from press to result.
QMetaObject.invokeMethod(window.findChild(QObject, "modal"), "close")
QMetaObject.invokeMethod(window, "openPassword")
QTest.qWait(350)
assert wait_for(lambda: window.findChild(QObject, "passwordDialog").property("opened"))
QTest.qWait(100)
dialog = window.findChild(QObject, "passwordDialog")
unlock = window.findChild(QQuickItem, "settingsUnlockButton")
cancel = window.findChild(QQuickItem, "settingsCancelButton")
assert app.inputMethod().isVisible()
assert unlock.width() == cancel.width()
assert dialog.property("height") == dialog.property("implicitHeight")
assert dialog.property("y") + dialog.property("height") <= window.height() - window.property("keyboardInset") - 12
def geometry():
    return (dialog.property("y"), dialog.property("height"), unlock.mapToScene(QPointF(0, 0)), unlock.width())
baseline = geometry()
point = unlock.mapToScene(QPointF(unlock.width()/2, unlock.height()/2)).toPoint()
QTest.mousePress(window, Qt.LeftButton, pos=point)
QTest.qWait(100)
assert app.inputMethod().isVisible()
assert geometry() == baseline
QTest.mouseRelease(window, Qt.LeftButton, pos=point)
assert wait_for(lambda: dialog.property("checking"))
QTest.qWait(300)
assert app.inputMethod().isVisible()
assert geometry() == baseline
assert QMetaObject.invokeMethod(window, "passwordResult", Q_ARG("QVariant", False))
assert wait_for(lambda: not dialog.property("checking"))
QTest.qWait(300)
assert app.inputMethod().isVisible()
assert geometry() == baseline
# Successful verification closes the dialog and its keyboard together.
point = unlock.mapToScene(QPointF(unlock.width()/2, unlock.height()/2)).toPoint()
QTest.touchEvent(window, device).press(0, point, window).commit()
QTest.qWait(100)
assert app.inputMethod().isVisible()
QTest.touchEvent(window, device).release(0, point, window).commit()
assert wait_for(lambda: dialog.property("checking"))
assert app.inputMethod().isVisible()
assert QMetaObject.invokeMethod(window, "passwordResult", Q_ARG("QVariant", True))
assert wait_for(lambda: not dialog.property("opened") and not app.inputMethod().isVisible())
# Both real threshold fields select the numeric layout, including a decimal key.
window.setProperty("showSystem", True)
QTest.qWait(100)
for name in ("triggerBagInput", "triggerHandInput"):
    click_item(name)
    numeric_keyboard = next(item for item in walk(keyboard_dock) if item.property("layoutType") is not None)
    assert numeric_keyboard.property("layoutType") == "numbers"
    field = window.findChild(QQuickItem, name)
    QTest.keyClick(window, Qt.Key_A, Qt.ControlModifier)
    QTest.keyClick(window, Qt.Key_1)
    decimal_key = next(item for item in walk(keyboard_dock)
        if item.property("displayText") in (".", ",") and item.isVisible() and item.isEnabled())
    point = decimal_key.mapToScene(QPointF(decimal_key.width()/2, decimal_key.height()/2)).toPoint()
    QTest.mouseClick(window, Qt.LeftButton, pos=point)
    QTest.keyClick(window, Qt.Key_5)
    assert field.property("text") == "1.5", field.property("text")
# Numeric inputs use one compact block, with every icon inside its key background.
def assert_numeric_geometry(decimals):
    keys = [item for item in walk(keyboard_dock) if item.isVisible() and item.property("key") is not None]
    expected = set(range(Qt.Key_0, Qt.Key_9 + 1)) | {Qt.Key_Backspace, Qt.Key_Return, Qt.Key_unknown}
    if decimals:
        expected.add(Qt.Key_Period)
    assert {item.property("key") for item in keys} == expected
    assert len(keys) == len(expected)
    left = min(item.mapToScene(QPointF(0, 0)).x() for item in keys)
    right = max(item.mapToScene(QPointF(item.width(), 0)).x() for item in keys)
    assert right - left <= keyboard_dock.height() + 1
    assert abs((left + right) / 2 - window.width() / 2) <= 1
    for item in keys:
        assert min(item.width(), item.height()) >= 44
    icon = window.findChild(QQuickItem, "keyboardEnterIcon")
    assert icon.isVisible() and min(icon.width(), icon.height()) > 0
    assert icon.x() >= 0 and icon.y() >= 0
    assert icon.x() + icon.width() <= icon.parentItem().width()
    assert icon.y() + icon.height() <= icon.parentItem().height()

for width, height in ((1366, 768), (1024, 600), (800, 480)):
    window.resize(width, height)
    QTest.qWait(250)
    assert_numeric_geometry(True)
window.resize(1366, 768)
window.setProperty("showSystem", False)
first = window.findChild(QQuickItem, "first")
first.setProperty("inputMethodHints", Qt.ImhDigitsOnly.value)
QTest.qWait(100)
click(50, 40, True)
assert numeric_keyboard.property("layoutType") == "digits"
assert_numeric_geometry(False)
# Text and symbol layouts still use Qt's English keyboard.
first.setProperty("inputMethodHints", 0)
QTest.qWait(100)
numeric_keyboard.setProperty("symbolMode", True)
QTest.qWait(100)
assert numeric_keyboard.property("layoutType") == "symbols"
assert not warnings, warnings
window.close()
'''.replace("@SYSTEM_TRIGGER@", SYSTEM_TRIGGER_STUB)
