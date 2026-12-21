import QtQuick

// Status traffic light: a dark housing with three lamps; the active one (per `state`)
// lights up with its colour, a soft halo and a status icon. Mirrors the physical lamp
// (red top, orange middle, green bottom):
// "fault" = orange steady (never red), so a fault never looks like NOK.
Rectangle {
    id: root
    property string state: "ok"   // ok | warn | nok | fault | idle

    readonly property int lampSize: Math.round(width * 0.73)
    readonly property int haloSize: Math.round(width * 0.87)

    color: Theme.color.trafficBody
    radius: Theme.radius.xl
    implicitWidth: 150

    Column {
        anchors.centerIn: parent
        spacing: Math.round(root.width * 0.095)

        Repeater {
            model: [
                { key: "nok", glow: Theme.color.nok, icon: "x" },
                { key: "warn", glow: Theme.color.warn, icon: "clock" },
                { key: "ok", glow: Theme.color.ok, icon: "check" }
            ]
            delegate: Item {
                id: lamp
                required property var modelData
                readonly property bool on: modelData.key === root.state
                    || (root.state === "fault" && modelData.key === "warn")
                width: root.lampSize
                height: root.lampSize

                Rectangle {
                    visible: lamp.on
                    anchors.centerIn: parent
                    width: root.haloSize
                    height: root.haloSize
                    radius: width / 2
                    color: lamp.modelData.glow
                    opacity: 0.28
                }
                Rectangle {
                    anchors.fill: parent
                    radius: width / 2
                    color: lamp.on ? lamp.modelData.glow : Qt.rgba(1, 1, 1, 0.04)
                    border.width: 2
                    border.color: lamp.on ? lamp.modelData.glow : Qt.rgba(1, 1, 1, 0.06)

                    Rectangle {
                        visible: lamp.on
                        x: Math.round(parent.width * 0.2)
                        y: Math.round(parent.height * 0.145)
                        width: Math.round(parent.width * 0.27)
                        height: width
                        radius: width / 2
                        color: Qt.rgba(1, 1, 1, 0.22)
                    }
                    AppIcon {
                        visible: lamp.on
                        anchors.centerIn: parent
                        name: lamp.modelData.icon
                        size: Math.round(root.lampSize * 0.37)
                        color: "white"
                    }
                }
            }
        }
    }
}
