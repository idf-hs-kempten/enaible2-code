import QtQuick
import QtQuick.Layouts

// Top app bar with optional back button, title/subtitle and a right-hand slot.
Rectangle {
    id: root
    property string title: ""
    property string subtitle: ""
    property bool showBack: false
    property int barHeight: 72
    default property alias rightItems: rightRow.data
    signal back

    implicitHeight: barHeight
    color: Theme.color.surface

    Rectangle {
        anchors.bottom: parent.bottom
        width: parent.width
        height: 2
        color: Theme.color.border
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 16
        anchors.rightMargin: 16
        spacing: 12

        Rectangle {
            visible: root.showBack
            width: 56
            height: 56
            radius: 12
            color: Theme.color.surface
            border.width: 2
            border.color: Theme.color.borderStrong
            AppIcon {
                anchors.centerIn: parent
                name: "chevronLeft"
                size: 26
                color: Theme.color.text
            }
            MouseArea {
                anchors.fill: parent
                onClicked: root.back()
            }
        }

        ColumnLayout {
            spacing: 0
            Layout.fillWidth: true
            Text {
                text: root.title
                color: Theme.color.text
                font.family: Theme.font.sans
                font.pixelSize: Theme.size.lg
                font.weight: Font.Bold
            }
            Text {
                visible: root.subtitle !== ""
                text: root.subtitle
                color: Theme.color.textMuted
                font.family: Theme.font.sans
                font.pixelSize: Theme.size.sm
            }
        }

        RowLayout {
            id: rightRow
            spacing: 8
        }
    }
}
