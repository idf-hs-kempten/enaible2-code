import QtQuick
import QtQuick.Layouts
import Bps

// Show which devices will shut down and whether training will continue.
AppModal {
    id: dlg
    readonly property var plan: typeof app !== "undefined" && app.powerPlan ? app.powerPlan : ({})
    title: "Shut down now?"
    subtitle: plan.detail || ""
    width: 560
    dangerHeader: true
    signal confirmed

    Text {
        objectName: "shutdownPlanTitle"
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: dlg.plan.title || ""
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.lg
        font.weight: Font.Bold
    }

    Rectangle {
        Layout.fillWidth: true
        radius: 10
        color: Theme.color.warnSoft
        border.width: 1
        border.color: Theme.color.warnBorder
        implicitHeight: warnRow.implicitHeight + 28
        RowLayout {
            id: warnRow
            anchors.fill: parent
            anchors.margins: 14
            spacing: 14
            AppIcon { name: "alert"; size: 22; color: Theme.color.warn; Layout.alignment: Qt.AlignTop }
            Text {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: "Make sure no bag is left in the inspection area. The screen will then go dark."
                color: Theme.color.text
                font.family: Theme.font.sans
                font.pixelSize: Theme.size.sm
            }
        }
    }

    footer: [
        AppButton {
            kind: "secondary"
            size: "lg"
            text: "Cancel"
            onClicked: dlg.close()
        },
        AppButton {
            kind: "dangerSolid"
            size: "lg"
            icon: "power"
            text: "Shut down"
            onClicked: {
                dlg.close();
                dlg.confirmed();
            }
        }
    ]
}
