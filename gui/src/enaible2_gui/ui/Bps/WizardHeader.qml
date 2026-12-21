import QtQuick
import QtQuick.Layouts

// Keep wizard navigation reachable above both the content and the keyboard.
Rectangle {
    id: root
    property string title: ""
    property var steps: []
    property int current: 0
    property int firstStep: 0
    property bool showSteps: true
    property bool backEnabled: true
    property bool forwardEnabled: true
    readonly property bool finalStep: current === steps.length - 1
    signal back()
    signal forward()

    height: 72
    color: Theme.color.surface
    Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.color.border }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 24
        anchors.rightMargin: 24
        spacing: 16
        AppButton {
            objectName: "wizardBack"
            Layout.preferredWidth: 180
            kind: "secondary"
            size: "lg"
            enabled: root.backEnabled
            icon: "chevronLeft"
            text: root.current === root.firstStep ? "Cancel" : "Back"
            onClicked: root.back()
        }
        ColumnLayout {
            Layout.fillWidth: true
            Layout.minimumWidth: 0
            spacing: 6
            Text {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                elide: Text.ElideRight
                text: root.title
                color: Theme.color.text
                font.family: Theme.font.sans
                font.pixelSize: Theme.size.md
                font.weight: Font.Bold
            }
            StepDots {
                visible: root.showSteps
                Layout.alignment: Qt.AlignHCenter
                steps: root.steps
                current: root.current
            }
        }
        AppButton {
            objectName: "wizardNext"
            Layout.preferredWidth: 180
            kind: "primary"
            size: "lg"
            enabled: root.forwardEnabled
            iconRight: root.finalStep ? "" : "chevronRight"
            icon: root.finalStep ? "check" : ""
            text: root.finalStep ? "Save" : "Next"
            onClicked: root.forward()
        }
    }
}
