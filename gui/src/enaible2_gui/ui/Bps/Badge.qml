import QtQuick

// Small pill label with a semantic tone.
Rectangle {
    id: root
    property string tone: "neutral"   // neutral | ok | warn | nok | accent
    property string text: ""
    property bool dot: false
    property bool mono: false

    function _bg() {
        switch (tone) {
        case "ok": return Theme.color.okSoft;
        case "warn": return Theme.color.warnSoft;
        case "nok": return Theme.color.nokSoft;
        case "accent": return Theme.color.accentSoft;
        default: return Theme.color.surfaceSunk;
        }
    }
    function _fg() {
        switch (tone) {
        case "ok": return Theme.color.ok;
        case "warn": return Theme.color.warn;
        case "nok": return Theme.color.nok;
        case "accent": return Theme.color.accent;
        default: return Theme.color.text;
        }
    }
    function _bd() {
        switch (tone) {
        case "ok": return Theme.color.okBorder;
        case "warn": return Theme.color.warnBorder;
        case "nok": return Theme.color.nokBorder;
        case "accent": return Theme.color.accentBorder;
        default: return Theme.color.border;
        }
    }

    implicitHeight: 32
    implicitWidth: row.implicitWidth + 24
    radius: Theme.radius.pill
    color: _bg()
    border.width: 1
    border.color: _bd()

    Row {
        id: row
        anchors.centerIn: parent
        spacing: 6

        Rectangle {
            visible: root.dot
            width: 6
            height: 6
            radius: 3
            color: root._fg()
            anchors.verticalCenter: parent.verticalCenter
        }
        Text {
            text: root.text
            color: root._fg()
            font.family: root.mono ? Theme.font.mono : Theme.font.sans
            font.pixelSize: Theme.size.sm
            font.weight: Font.DemiBold
            anchors.verticalCenter: parent.verticalCenter
        }
    }
}
