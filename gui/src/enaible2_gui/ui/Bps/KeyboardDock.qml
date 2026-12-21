import QtQuick
import QtQuick.VirtualKeyboard
import QtQuick.VirtualKeyboard.Settings

// The original field keeps focus; forms follow the animated keyboard edge.
// English (en_US) only: no language key, no language name on the space bar (style bpslight).
// Text layouts are Qt's; the numeric ones are our own (keyboard/layouts).
InputPanel {
    required property bool keyboardEnabled
    readonly property bool shown: keyboardEnabled && active
    y: shown ? parent.height - height : parent.height
    visible: shown || y < parent.height
    enabled: keyboardEnabled
    Behavior on y {
        NumberAnimation { duration: 220; easing.type: Easing.OutCubic }
    }
    Component.onCompleted: {
        VirtualKeyboardSettings.layoutPath = Qt.resolvedUrl("../keyboard/layouts");
        VirtualKeyboardSettings.locale = "en_US";
        VirtualKeyboardSettings.activeLocales = ["en_US"];
        VirtualKeyboardSettings.visibleFunctionKeys = QtVirtualKeyboard.KeyboardFunctionKeys.Hide;
    }
}
