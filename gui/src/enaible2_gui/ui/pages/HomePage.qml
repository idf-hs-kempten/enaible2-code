import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps
import "../dialogs"

// Touch-first operator view: one unambiguous state, the active P number and large counts.
// All state comes from `home` (HomeController); a fault is never shown as NOK.
Item {
    id: page

    readonly property bool controllerReady: typeof home !== "undefined" && home !== null
    readonly property string currentState: controllerReady ? home.state : "starting"
    readonly property var selectedBag: controllerReady && home.selectedBag ? home.selectedBag : ({})
    readonly property var displayCounts: controllerReady ? home.counts : []
    readonly property var trainingInfo: controllerReady && home.trainingInfo ? home.trainingInfo : ({})

    // Auto trigger only while this page is on top (not while teaching in the settings).
    StackView.onActivated: if (controllerReady) home.setActive(true)
    StackView.onDeactivated: if (controllerReady) home.setActive(false)

    readonly property var warnStates: ["fault", "checking", "starting", "blocked", "nobag", "remove", "noplate", "training"]

    // Theme color name of a state; the soft variant appends "Soft".
    function statusTone(state) {
        if (state === "ok" || state === "nok") return state;
        return warnStates.indexOf(state) >= 0 ? "warn" : "accent";
    }

    function statusColor(state) { return Theme.color[statusTone(state)]; }
    function statusSoft(state) { return Theme.color[statusTone(state) + "Soft"]; }

    Rectangle {
        id: topBar
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: 76
        color: Theme.color.surface

        Rectangle { anchors.bottom: parent.bottom; width: parent.width; height: 1; color: Theme.color.border }

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 22
            anchors.rightMargin: 16
            spacing: 14

            Rectangle {
                width: 48
                height: 48
                radius: 12
                color: Theme.color.accent
                AppIcon { anchors.centerIn: parent; name: "bag"; size: 28; color: "white" }
            }
            Text {
                text: "Bag Inspection"
                color: Theme.color.text
                font.family: Theme.font.sans
                font.pixelSize: 24
                font.weight: Font.Bold
            }
            Item { Layout.fillWidth: true }
            Row {
                spacing: 8
                Layout.alignment: Qt.AlignVCenter
                Rectangle {
                    anchors.verticalCenter: parent.verticalCenter
                    width: 14; height: 14; radius: 7
                    color: !page.controllerReady ? Theme.color.textSubtle
                          : home.connection.state === "online" ? Theme.color.ok
                          : home.connection.state === "offline" ? Theme.color.nok : Theme.color.warn
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: page.controllerReady ? home.connection.label : ""
                    color: Theme.color.textMuted
                    font.family: Theme.font.sans
                    font.pixelSize: 16
                }
            }
            Item { width: 12 }
            HeaderButton { icon: "gear"; label: "Settings"; onClicked: passwordDialog.open() }
            HeaderButton { icon: "power"; label: "Shut down"; danger: true; onClicked: shutdownDialog.open() }
        }
    }

    RowLayout {
        anchors.top: topBar.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 16
        spacing: 16

        Rectangle {
            Layout.preferredWidth: 420
            Layout.fillHeight: true
            radius: 20
            color: page.statusSoft(page.currentState)
            border.width: 3
            border.color: page.statusColor(page.currentState)

            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 28
                spacing: 18

                Text {
                    Layout.alignment: Qt.AlignHCenter
                    text: "INSPECTION STATUS"
                    color: Theme.color.text
                    font.family: Theme.font.sans
                    font.pixelSize: 20
                    font.weight: Font.Bold
                    font.letterSpacing: 1.2
                }
                Item {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    TrafficLight {
                        anchors.centerIn: parent
                        width: 170
                        height: 444
                        state: page.controllerReady ? home.trafficState : "warn"
                    }
                }
                Text {
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    text: page.controllerReady ? home.statusTitle : ""
                    color: page.statusColor(page.currentState)
                    font.family: Theme.font.sans
                    font.pixelSize: 34
                    font.weight: Font.Bold
                }
                // What to do now, e.g. "Remove bag" or "Trigger not ready".
                Text {
                    objectName: "homeStatusNote"
                    visible: text !== ""
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    text: page.controllerReady ? home.statusNote : ""
                    color: Theme.color.text
                    font.family: Theme.font.sans
                    font.pixelSize: 20
                }
                Text {
                    visible: text !== ""
                    Layout.fillWidth: true
                    horizontalAlignment: Text.AlignHCenter
                    wrapMode: Text.WordWrap
                    maximumLineCount: 3
                    elide: Text.ElideRight
                    text: page.controllerReady ? home.faultDetail : ""
                    color: Theme.color.textMuted
                    font.family: Theme.font.mono
                    font.pixelSize: 13
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 174
                radius: 20
                color: Theme.color.surface
                border.width: 1
                border.color: Theme.color.border

                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 22
                    spacing: 22

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Text {
                            text: "SELECTED BAG"
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: 18
                            font.weight: Font.Bold
                        }
                        Text {
                            text: page.selectedBag.pNumber ? "P" + page.selectedBag.pNumber : "-"
                            color: Theme.color.text
                            font.family: Theme.font.mono
                            font.pixelSize: 52
                            font.weight: Font.Bold
                        }
                        Text {
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            text: !page.selectedBag.id ? "No bag selected"
                                  : page.selectedBag.description || "Article no. " + page.selectedBag.id
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: 20
                        }
                    }

                    AppButton {
                        kind: "primary"
                        size: "lg"
                        icon: "grid"
                        enabled: !page.controllerReady || !home.busy
                        text: "Change\nbag"
                        textPixelSize: 24
                        iconPixelSize: 44
                        contentSpacing: 18
                        height: 110
                        Layout.preferredHeight: 110
                        Layout.preferredWidth: 230
                        Layout.minimumWidth: 230
                        onClicked: bagPickerDialog.open()
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                radius: 20
                color: Theme.color.surface
                border.width: 1
                border.color: Theme.color.border

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 18
                    spacing: 12

                    Text {
                        text: page.currentState === "checking" ? "INSPECTING"
                              : page.currentState === "nok" ? "WHAT IS WRONG"
                              : page.currentState === "fault" ? "FAULT"
                              : page.currentState === "blocked" ? "CANNOT INSPECT"
                              : page.currentState === "nobag" ? "NO BAG SELECTED"
                              : page.currentState === "training" ? "TRAINING IN PROGRESS"
                              : "BAG CONTENTS · EXPECTED / FOUND"
                        color: page.currentState === "nok" ? Theme.color.nok : page.currentState === "fault" ? Theme.color.warn : Theme.color.text
                        font.family: Theme.font.sans
                        font.pixelSize: 20
                        font.weight: Font.Bold
                    }

                    // running: progress
                    ColumnLayout {
                        visible: page.currentState === "checking"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 18
                        Item { Layout.fillHeight: true }
                        Text {
                            Layout.alignment: Qt.AlignHCenter
                            text: page.controllerReady ? "Image " + home.shotsUsed + " of " + home.maxShots : ""
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: 40
                            font.weight: Font.Bold
                        }
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.leftMargin: 40
                            Layout.rightMargin: 40
                            height: 24
                            radius: 12
                            color: Theme.color.surfaceSunk
                            Rectangle {
                                height: parent.height
                                radius: 12
                                color: Theme.color.warn
                                width: page.controllerReady && home.maxShots > 0
                                       ? parent.width * Math.min(1, home.shotsUsed / home.maxShots) : 0
                                Behavior on width { NumberAnimation { duration: 200 } }
                            }
                        }
                        Text {
                            Layout.alignment: Qt.AlignHCenter
                            text: page.controllerReady ? home.phaseText : ""
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: 24
                        }
                        Item { Layout.fillHeight: true }
                        AppButton {
                            visible: app.testMode
                            Layout.alignment: Qt.AlignHCenter
                            kind: "secondary"
                            text: "Cancel inspection"
                            onClicked: home.cancelInspection()
                        }
                    }

                    // NOK: what is wrong
                    ListView {
                        id: resultsList
                        objectName: "homeResultsList"
                        visible: page.currentState === "nok"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        boundsBehavior: Flickable.StopAtBounds
                        interactive: contentHeight > height
                        spacing: 12
                        onVisibleChanged: if (visible) positionViewAtBeginning()
                        ScrollIndicator.vertical: ScrollIndicator { active: resultsList.interactive }
                        model: page.controllerReady ? home.resultLines : []
                        delegate: Rectangle {
                            required property var modelData
                            width: resultsList.width
                            height: lineText.implicitHeight + 28
                            radius: 14
                            color: Theme.color.nokSoft
                            border.width: 2
                            border.color: Theme.color.nok
                            RowLayout {
                                anchors.fill: parent
                                anchors.margins: 14
                                spacing: 14
                                AppIcon { name: "alert"; size: 34; color: Theme.color.nok }
                                Text {
                                    id: lineText
                                    Layout.fillWidth: true
                                    wrapMode: Text.WordWrap
                                    text: modelData.text
                                    color: Theme.color.text
                                    font.family: Theme.font.sans
                                    font.pixelSize: 28
                                    font.weight: Font.Bold
                                }
                            }
                        }
                    }

                    // fault
                    ColumnLayout {
                        visible: page.currentState === "fault"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 16
                        Item { Layout.fillHeight: true }
                        AppIcon { Layout.alignment: Qt.AlignHCenter; name: "alert"; size: 72; color: Theme.color.warn }
                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "Fault – please call the supervisor"
                            color: Theme.color.warn
                            font.family: Theme.font.sans
                            font.pixelSize: 38
                            font.weight: Font.Bold
                        }
                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "This is not an inspection result. No bag was assessed."
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: 20
                        }
                        Item { Layout.fillHeight: true }
                    }

                    // no bag chosen (the state after every start)
                    ColumnLayout {
                        objectName: "homeNoBagPrompt"
                        visible: page.currentState === "nobag"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 18
                        Item { Layout.fillHeight: true }
                        AppIcon { Layout.alignment: Qt.AlignHCenter; name: "grid"; size: 72; color: Theme.color.warn }
                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "Please select a bag"
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: 38
                            font.weight: Font.Bold
                        }
                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "Choose the bag type to inspect."
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: 22
                        }
                        AppButton {
                            Layout.alignment: Qt.AlignHCenter
                            kind: "primary"
                            size: "lg"
                            icon: "grid"
                            enabled: !page.controllerReady || !home.busy
                            text: "Select bag"
                            textPixelSize: 26
                            iconPixelSize: 30
                            height: 84
                            Layout.preferredHeight: 84
                            Layout.preferredWidth: 360
                            onClicked: bagPickerDialog.open()
                        }
                        Item { Layout.fillHeight: true }
                    }

                    // training has the GPU: nothing is inspected
                    ColumnLayout {
                        objectName: "homeTrainingPanel"
                        visible: page.currentState === "training"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 16
                        Item { Layout.fillHeight: true }
                        AppIcon { Layout.alignment: Qt.AlignHCenter; name: "bolt"; size: 72; color: Theme.color.warn }
                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "Inspection unavailable – training in progress"
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: 34
                            font.weight: Font.Bold
                        }
                        Text {
                            objectName: "homeTrainingStage"
                            visible: !!page.trainingInfo.stage
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            maximumLineCount: 3
                            elide: Text.ElideRight
                            text: "Stage: " + (page.trainingInfo.stage || "") + (page.trainingInfo.detail ? " – " + page.trainingInfo.detail : "")
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: 22
                            font.weight: Font.DemiBold
                        }
                        Rectangle {
                            visible: !!page.trainingInfo.stage
                            Layout.fillWidth: true
                            Layout.leftMargin: 40
                            Layout.rightMargin: 40
                            height: 18
                            radius: 9
                            color: Theme.color.surfaceSunk
                            Rectangle {
                                height: parent.height
                                radius: 9
                                color: Theme.color.warn
                                width: parent.width * Math.min(1, page.trainingInfo.progress || 0)
                            }
                        }
                        Text {
                            objectName: "homeTrainingEta"
                            visible: !!page.trainingInfo.stage
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            text: Math.round((page.trainingInfo.progress || 0) * 100) + " % · approx. " + (page.trainingInfo.eta || "-") + " left"
                            color: Theme.color.text
                            font.family: Theme.font.mono
                            font.pixelSize: 22
                        }
                        Text {
                            Layout.fillWidth: true
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "Keep the tray empty until training finishes."
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: 20
                        }
                        Item { Layout.fillHeight: true }
                    }

                    // blocked
                    ListView {
                        id: blockedList
                        objectName: "homeBlockedList"
                        visible: page.currentState === "blocked"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        boundsBehavior: Flickable.StopAtBounds
                        interactive: contentHeight > height
                        spacing: 10
                        onVisibleChanged: if (visible) positionViewAtBeginning()
                        ScrollIndicator.vertical: ScrollIndicator { active: blockedList.interactive }
                        header: Text {
                            width: blockedList.width
                            bottomPadding: 10
                            wrapMode: Text.WordWrap
                            text: "Train the model on the following parts before inspection."
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: 22
                            font.weight: Font.DemiBold
                        }
                        model: page.controllerReady ? home.blockedParts : []
                        delegate: Text {
                            required property var modelData
                            width: blockedList.width
                            wrapMode: Text.WordWrap
                            text: "• " + modelData
                            color: Theme.color.warn
                            font.family: Theme.font.sans
                            font.pixelSize: 20
                            font.weight: Font.Bold
                        }
                    }

                    GridView {
                        id: countsGrid
                        visible: page.currentState === "idle" || page.currentState === "ok" || page.currentState === "starting"
                                 || page.currentState === "remove" || page.currentState === "noplate"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        interactive: contentHeight > height  // no drag while every tile fits
                        bottomMargin: startButton.visible ? 90 : 0
                        model: page.displayCounts
                        cellWidth: width / 3
                        cellHeight: 176

                        delegate: Item {
                            required property var modelData
                            width: countsGrid.cellWidth
                            height: countsGrid.cellHeight

                            Rectangle {
                                anchors.fill: parent
                                anchors.margins: 6
                                radius: 16
                                color: modelData.match === true ? Theme.color.okSoft
                                      : modelData.match === false ? Theme.color.nokSoft
                                      : Theme.color.surfaceAlt
                                border.width: 2
                                border.color: modelData.match === true ? Theme.color.ok
                                            : modelData.match === false ? Theme.color.nok
                                            : Theme.color.borderStrong

                                ColumnLayout {
                                    anchors.fill: parent
                                    anchors.margins: 14
                                    spacing: 3
                                    Text {
                                        // Up to 24 characters: wraps into a second line in narrow tiles.
                                        Layout.fillWidth: true
                                        wrapMode: Text.WrapAtWordBoundaryOrAnywhere
                                        maximumLineCount: 2
                                        elide: Text.ElideRight
                                        text: modelData.part_number
                                        color: Theme.color.textMuted
                                        font.family: Theme.font.mono
                                        font.pixelSize: 18
                                        font.weight: Font.Bold
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        wrapMode: Text.WordWrap
                                        maximumLineCount: 3
                                        elide: Text.ElideRight
                                        text: modelData.description
                                        color: Theme.color.text
                                        font.family: Theme.font.sans
                                        font.pixelSize: 18
                                        font.weight: Font.DemiBold
                                    }
                                    Item { Layout.fillHeight: true }
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text {
                                            text: modelData.expected + " / " + modelData.actual
                                            color: modelData.match === false ? Theme.color.nok : Theme.color.text
                                            font.family: Theme.font.mono
                                            font.pixelSize: 30
                                            font.weight: Font.Bold
                                        }
                                        Item { Layout.fillWidth: true }
                                        AppIcon {
                                            visible: modelData.match === true || modelData.match === false
                                            name: modelData.match ? "checkCircle" : "alert"
                                            size: 34
                                            color: modelData.match ? Theme.color.ok : Theme.color.nok
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Manual start only with the fake backend or the dummy camera; the station starts by itself.
    AppButton {
        id: startButton
        visible: page.controllerReady && app.testMode && home.canStart
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.margins: 34
        kind: "primary"
        size: "lg"
        icon: "check"
        text: page.currentState === "idle" ? "Start inspection" : "Inspect again"
        textPixelSize: 26
        iconPixelSize: 30
        height: 84
        width: 360
        onClicked: home.startInspection()
    }

    PasswordDialog { id: passwordDialog; onAccepted: Router.go(Qt.resolvedUrl("SettingsPage.qml")) }
    // Shutdown runs in the background; Main.qml shows the shutdown screen.
    ShutdownDialog { id: shutdownDialog; onConfirmed: app.shutdown() }
    BagPickerDialog { id: bagPickerDialog; onSelected: function (bagId) { if (page.controllerReady) home.selectBag(bagId); } }
    Component.onCompleted: if (controllerReady) home.setActive(true)

    component HeaderButton: AppButton {
        property string label: ""
        property bool danger: false
        text: label
        width: danger ? 168 : 178
        height: 60
        kind: danger ? "danger" : "secondary"
        textPixelSize: 18
        iconPixelSize: 25
    }
}
