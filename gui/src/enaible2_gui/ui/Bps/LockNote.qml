import QtQuick
import QtQuick.Layouts

// Note about a locked function (e.g. while training runs): orange, with a lock icon,
// one to three sentences. Hidden while `text` is empty.
Rectangle {
    id: root
    property string text: ""
    property string icon: "lock"
    visible: text !== ""
    Layout.fillWidth: true
    implicitHeight: visible ? row.implicitHeight + 24 : 0
    radius: 10
    color: Theme.color.warnSoft
    border.width: 2
    border.color: Theme.color.warn

    RowLayout {
        id: row
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.verticalCenter: parent.verticalCenter
        anchors.leftMargin: 14
        anchors.rightMargin: 14
        spacing: 12
        AppIcon { Layout.alignment: Qt.AlignTop; name: root.icon; size: 24; color: Theme.color.warn }
        Text {
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: root.text
            color: Theme.color.text
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.sm
            font.weight: Font.DemiBold
        }
    }
}
