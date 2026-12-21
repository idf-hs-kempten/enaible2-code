import QtQuick
import QtQuick.Layouts

// Wizard progress indicator: numbered/checked steps with connectors.
RowLayout {
    id: root
    property var steps: []
    property int current: 0
    spacing: 8

    Repeater {
        model: root.steps
        delegate: RowLayout {
            id: item
            required property int index
            required property string modelData
            readonly property bool done: index < root.current
            readonly property bool active: index === root.current
            spacing: 8

            Rectangle {
                radius: Theme.radius.pill
                color: item.active ? Theme.color.accentSoft : "transparent"
                implicitHeight: 34
                implicitWidth: pill.implicitWidth + 24

                RowLayout {
                    id: pill
                    anchors.centerIn: parent
                    spacing: 8

                    Rectangle {
                        width: 22
                        height: 22
                        radius: 11
                        color: (item.done || item.active) ? Theme.color.accent : Theme.color.surfaceSunk
                        border.width: (!item.done && !item.active) ? 1 : 0
                        border.color: Theme.color.border

                        AppIcon {
                            visible: item.done
                            anchors.centerIn: parent
                            name: "check"
                            size: 13
                            color: "white"
                        }
                        Text {
                            visible: !item.done
                            anchors.centerIn: parent
                            text: item.index + 1
                            color: item.active ? "white" : Theme.color.textMuted
                            font.pixelSize: 12
                            font.weight: Font.Bold
                        }
                    }
                    Text {
                        text: item.modelData
                        color: item.active ? Theme.color.accent : item.done ? Theme.color.text : Theme.color.textMuted
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.sm
                        font.weight: Font.DemiBold
                    }
                }
            }

            Rectangle {
                visible: item.index < root.steps.length - 1
                Layout.alignment: Qt.AlignVCenter
                width: 16
                height: 1
                color: Theme.color.border
            }
        }
    }
}
