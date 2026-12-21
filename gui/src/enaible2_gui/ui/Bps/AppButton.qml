import QtQuick
import QtQuick.Layouts

// Touch-sized button matching the design's variants and sizes.
Item {
    id: root

    property string kind: "secondary"   // primary | secondary | ghost | danger | dangerSolid | soft
    property string size: "md"          // sm | md | lg
    property string icon: ""
    property string iconRight: ""
    property string text: ""
    property int textPixelSize: 0
    property int iconPixelSize: 0
    property int contentSpacing: 10
    property bool fullWidth: false
    property bool keepKeyboardOpen: false
    signal clicked
    property bool keyboardPressed: false
    readonly property bool pressed: mouse.pressed || keyboardPressed

    activeFocusOnTab: true
    Accessible.role: Accessible.Button
    Accessible.name: text || (icon === "chevronLeft" ? "Back" : icon === "chevronRight" ? "Next" : icon === "x" ? "Close" : icon)
    Accessible.onPressAction: if (root.enabled) root.clicked()
    Keys.onReturnPressed: function (event) { if (root.enabled && !event.isAutoRepeat) root.clicked(); }
    Keys.onEnterPressed: function (event) { if (root.enabled && !event.isAutoRepeat) root.clicked(); }
    Keys.onPressed: function (event) {
        if (event.key === Qt.Key_Space && root.enabled) {
            if (!event.isAutoRepeat) root.keyboardPressed = true;
            event.accepted = true;
        } else event.accepted = false;
    }
    Keys.onReleased: function (event) {
        if (event.key === Qt.Key_Space) {
            if (root.keyboardPressed && root.enabled && !event.isAutoRepeat) root.clicked();
            if (!event.isAutoRepeat) root.keyboardPressed = false;
            event.accepted = true;
        } else event.accepted = false;
    }
    onActiveFocusChanged: if (!activeFocus) keyboardPressed = false
    onEnabledChanged: if (!enabled) keyboardPressed = false

    readonly property int _h: size === "lg" ? Theme.touch.btnLg : size === "sm" ? Theme.touch.min : Theme.touch.btn
    readonly property int _padX: size === "sm" ? 14 : size === "lg" ? 24 : 18
    readonly property int _fs: textPixelSize > 0 ? textPixelSize : size === "lg" ? Theme.size.md : size === "sm" ? Theme.size.sm : Theme.size.base
    readonly property int _iconSize: iconPixelSize > 0 ? iconPixelSize : size === "lg" ? 20 : 18

    implicitHeight: _h
    implicitWidth: row.implicitWidth + _padX * 2
    height: implicitHeight
    opacity: enabled ? 1.0 : 0.5
    Layout.fillWidth: fullWidth

    function _fg() {
        switch (kind) {
        case "primary":
        case "dangerSolid":
            return "white";
        case "danger":
            return Theme.color.nok;
        case "soft":
            return Theme.color.accent;
        default:
            return Theme.color.text;
        }
    }
    function _bg(pressed) {
        switch (kind) {
        case "primary":
            return pressed ? Theme.color.accentPress : Theme.color.accent;
        case "dangerSolid":
            return pressed ? Qt.darker(Theme.color.nok, 1.15) : Theme.color.nok;
        case "soft":
            return Theme.color.accentSoft;
        case "ghost":
            return pressed ? Theme.color.surfaceSunk : "transparent";
        case "danger":
            return pressed ? Theme.color.nokSoft : Theme.color.surface;
        default:
            return pressed ? Theme.color.surfaceSunk : Theme.color.surface;
        }
    }
    function _border() {
        switch (kind) {
        case "primary":
            return Theme.color.accent;
        case "dangerSolid":
        case "danger":
            return Theme.color.nok;
        case "soft":
            return Theme.color.accentSoft;
        case "ghost":
            return "transparent";
        default:
            return Theme.color.borderStrong;
        }
    }

    MouseArea {
        id: mouse
        anchors.fill: parent
        onClicked: root.clicked()
    }

    Rectangle {
        id: bg
        anchors.fill: parent
        radius: 10
        color: root._bg(root.pressed)
        border.width: 1
        border.color: root._border()
        Behavior on color {
            ColorAnimation { duration: 120 }
        }
    }

    Row {
        id: row
        anchors.centerIn: parent
        spacing: root.contentSpacing

        AppIcon {
            visible: root.icon !== ""
            name: root.icon
            size: root._iconSize
            color: root._fg()
            anchors.verticalCenter: parent.verticalCenter
        }
        Text {
            visible: root.text !== ""
            text: root.text
            color: root._fg()
            font.family: Theme.font.sans
            font.pixelSize: root._fs
            font.weight: Font.DemiBold
            horizontalAlignment: Text.AlignHCenter
            anchors.verticalCenter: parent.verticalCenter
        }
        AppIcon {
            visible: root.iconRight !== ""
            name: root.iconRight
            size: root._iconSize
            color: root._fg()
            anchors.verticalCenter: parent.verticalCenter
        }
    }

    Rectangle {
        anchors.fill: parent
        anchors.margins: -3
        radius: 13
        color: "transparent"
        border.width: 2
        border.color: Theme.color.accent
        visible: root.activeFocus
    }
}
