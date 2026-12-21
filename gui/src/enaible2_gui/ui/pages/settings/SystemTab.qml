import QtQuick
import QtQuick.Layouts
import Bps

// Settings → System: password, hardware tests (traffic light, shaker), maintenance and
// the presence trigger (live values at 10 Hz while visible, two thresholds, calibration).
KeyboardScrollView {
    id: tab
    contentHeight: systemColumns.implicitHeight + 40

    function loadThresholds() {
        bagField.text = system.bagThreshold;
        handField.text = system.handThreshold;
    }

    onVisibleChanged: {
        system.setTriggerLive(visible);
        if (visible)
            tab.loadThresholds();
    }
    Component.onCompleted: {
        system.setTriggerLive(visible);
        tab.loadThresholds();
    }
    Component.onDestruction: system.setTriggerLive(false)

    property string pwMessage: ""
    property bool pwError: false
    property bool pwChanging: false
    property int pwRequest: -1

    function changePassword() {
        if (tab.pwChanging)
            return;
        tab.pwMessage = "";
        tab.pwError = false;
        tab.pwChanging = true;
        tab.pwRequest = app.changePasswordAsync(pwOld.text, pwNew.text, pwRepeat.text);
    }

    Connections {
        target: typeof app !== "undefined" ? app : null
        ignoreUnknownSignals: true
        function onPasswordChanged(request, error) {
            if (!tab.pwChanging || request !== tab.pwRequest)
                return;
            tab.pwChanging = false;
            tab.pwRequest = -1;
            tab.pwError = error !== "";
            tab.pwMessage = error !== "" ? error : "Password changed.";
            pwOld.text = ""; pwNew.text = ""; pwRepeat.text = "";
        }
    }

    RowLayout {
        id: systemColumns
        x: 20
        y: 20
        width: tab.availableWidth - 40
        spacing: 20

        ColumnLayout {
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            Layout.alignment: Qt.AlignTop
            spacing: 20

            // access
            Card {
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Layout.preferredHeight: accCol.implicitHeight + 2 * padding
                ColumnLayout {
                    id: accCol
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    spacing: 12
                    SectionTitle { text: "Access" }
                    Field { label: "Current password"; Layout.fillWidth: true; AppTextField { id: pwOld; objectName: "systemPasswordInput"; password: true; enabled: !tab.pwChanging } }
                    Field { label: "New password"; Layout.fillWidth: true; AppTextField { id: pwNew; objectName: "systemNewPasswordInput"; password: true; enabled: !tab.pwChanging } }
                    Field { label: "Repeat new password"; Layout.fillWidth: true; AppTextField { id: pwRepeat; objectName: "systemRepeatPasswordInput"; password: true; enabled: !tab.pwChanging } }
                    AppButton {
                        kind: "primary"
                        icon: "lock"
                        Layout.fillWidth: true
                        enabled: !tab.pwChanging
                        text: tab.pwChanging ? "Changing …" : "Change password"
                        onClicked: tab.changePassword()
                    }
                    Text { visible: tab.pwMessage !== ""; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: tab.pwMessage; color: tab.pwError ? Theme.color.nok : Theme.color.ok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }
                }
            }

            Card {
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Layout.preferredHeight: maintenanceCol.implicitHeight + 2 * padding
                ColumnLayout {
                    id: maintenanceCol
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    spacing: 12
                    SectionTitle { text: "Maintenance" }
                    Text {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: "The Jetson and workstation stay on when you exit to the desktop."
                        color: Theme.color.textMuted
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.base
                    }
                    AppButton {
                        objectName: "maintenanceExitButton"
                        Layout.fillWidth: true
                        kind: "secondary"
                        text: "Exit to desktop"
                        onClicked: maintenanceDialog.open()
                    }
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            Layout.alignment: Qt.AlignTop
            spacing: 20

            // presence trigger
            Card {
                objectName: "triggerCard"
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Layout.preferredHeight: trigCol.implicitHeight + 2 * padding
                ColumnLayout {
                    id: trigCol
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    spacing: 12
                    SectionTitle { text: "Trigger" }

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 2
                        columnSpacing: 16
                        rowSpacing: 4
                        LiveLabel { text: "State" }
                        LiveValue { objectName: "triggerState"; text: system.triggerState }
                        LiveLabel { text: "Bag tray" }
                        LiveValue { objectName: "triggerPlate"; text: system.triggerPlate }
                        LiveLabel { text: "Dark pixel ratio" }
                        LiveValue { text: system.triggerDark + " %   (bag threshold " + system.bagThreshold + " %)" }
                        LiveLabel { text: "Hand detection score" }
                        LiveValue { text: system.triggerHand + " %   (hand threshold " + system.handThreshold + " %)" }
                        LiveLabel { text: "Change ΔD" }
                        LiveValue { text: system.triggerDelta }
                        LiveLabel { text: "Brightness" }
                        LiveValue { text: system.triggerLevel + "   (calibrated " + system.triggerCalibratedAt + ")" }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 12
                        Field {
                            label: "Bag threshold %"
                            hint: "Default " + system.bagDefault + " %, allowed 0.1–5"
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            ThresholdInput { id: bagField; objectName: "triggerBagInput" }
                        }
                        Field {
                            label: "Hand threshold %"
                            hint: "Default " + system.handDefault + " %, allowed 30–95"
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            ThresholdInput { id: handField; objectName: "triggerHandInput" }
                        }
                    }
                    AppButton {
                        objectName: "triggerSaveButton"
                        Layout.fillWidth: true
                        kind: "primary"
                        icon: "check"
                        text: "Save thresholds"
                        onClicked: {
                            system.saveTriggerThresholds(bagField.text, handField.text);
                            if (!system.triggerMessageIsError)
                                tab.loadThresholds();
                        }
                    }
                    AppButton {
                        objectName: "triggerCalibrateButton"
                        Layout.fillWidth: true
                        kind: "secondary"
                        icon: "refresh"
                        text: system.calibrating ? "Calibrating …" : "Calibrate empty bag tray"
                        enabled: system.triggerAvailable && !system.calibrating
                        onClicked: system.calibrateTrigger()
                    }
                    Text { visible: system.triggerMessage !== ""; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: system.triggerMessage; color: system.triggerMessageIsError ? Theme.color.nok : Theme.color.ok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }
                }
            }

            // hardware tests
            Card {
                objectName: "hardwareTestCard"
                Layout.fillWidth: true
                Layout.alignment: Qt.AlignTop
                Layout.preferredHeight: hwCol.implicitHeight + 2 * padding
                ColumnLayout {
                    id: hwCol
                    anchors.top: parent.top
                    anchors.left: parent.left
                    anchors.right: parent.right
                    spacing: 12
                    SectionTitle { text: "Hardware test" }
                    AppButton { Layout.fillWidth: true; kind: "secondary"; icon: "checkCircle"; text: "Test traffic light (green, orange, red)"; onClicked: system.testTrafficLight() }
                    AppButton { Layout.fillWidth: true; kind: "secondary"; icon: "shake"; text: "Run shaker once"; onClicked: system.testShaker() }
                    Text { visible: system.message !== ""; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: system.message; color: system.messageIsError ? Theme.color.nok : Theme.color.ok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }
                }
            }
        }
    }

    AppModal {
        id: maintenanceDialog
        objectName: "maintenanceExitDialog"
        title: "Exit to desktop?"
        subtitle: "This stops any inspection or image capture in progress. To return, start the app manually or restart the Jetson."
        width: 560
        footer: [
            AppButton {
                Layout.fillWidth: true
                Layout.preferredWidth: 1
                kind: "secondary"
                text: "Cancel"
                onClicked: maintenanceDialog.close()
            },
            AppButton {
                objectName: "maintenanceExitConfirm"
                Layout.fillWidth: true
                Layout.preferredWidth: 1
                kind: "primary"
                text: "Exit to desktop"
                onClicked: {
                    maintenanceDialog.close();
                    app.quitForMaintenance();
                }
            }
        ]
    }

    component ThresholdInput: AppTextField {
        inputMethodHints: Qt.ImhFormattedNumbersOnly
        validator: RegularExpressionValidator { regularExpression: /[0-9]*([,.][0-9]*)?/ }
        onTextEdited: {
            if (text.indexOf(",") !== -1) {
                var position = cursorPosition;
                text = text.replace(/,/g, ".");
                cursorPosition = position;
            }
        }
    }

    component LiveLabel: Text {
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.base
    }

    component LiveValue: Text {
        Layout.fillWidth: true
        elide: Text.ElideRight
        color: Theme.color.text
        font.family: Theme.font.mono
        font.pixelSize: Theme.size.base
        font.weight: Font.DemiBold
    }

    component SectionTitle: Text {
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.lg
        font.weight: Font.Bold
    }
}
