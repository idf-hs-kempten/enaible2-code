import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps
import "../../dialogs"

// Settings → Training: start for all untrained parts with enough captures, follow stages,
// cancel or resume. Inspection pauses while training uses the shared GPU.
Item {
    id: tab
    signal openTab(string id)
    readonly property var job: training.job

    RowLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 16

        // Left: parts + start
        Card {
            Layout.preferredWidth: 520
            Layout.fillHeight: true
            padding: 16
            ColumnLayout {
                anchors.fill: parent
                spacing: 8
                RowLayout {
                    Layout.fillWidth: true
                    Text { Layout.fillWidth: true; text: "READY FOR TRAINING"; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold; font.letterSpacing: 0.6 }
                    InfoButton {
                        objectName: "trainingInfoButton"
                        title: "How does training work?"
                        infoText: "Training takes several hours. You can check the estimated time remaining here or on the home screen. Inspection, teach-in and model changes are unavailable during training.\n\n"
                                  + "You can shut down the Jetson while the workstation continues training. Automatic workstation shutdown requires a configured power service.\n\n"
                                  + "After training, the station tests the new model before activating it. Quality warnings do not prevent activation. Review them under Models, where you can also restore the previous model."
                    }
                }
                Rectangle {
                    visible: !training.online
                    Layout.fillWidth: true
                    implicitHeight: off.implicitHeight + 20
                    radius: 10
                    color: Theme.color.nokSoft
                    Text { id: off; anchors.fill: parent; anchors.margins: 10; wrapMode: Text.WordWrap; text: training.offlineText; color: Theme.color.nok; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm; font.weight: Font.DemiBold }
                }
                // Only the parts list scrolls; the note and start button stay reachable.
                KeyboardScrollView {
                    id: partsScroll
                    objectName: "trainingPartsScroll"
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    contentHeight: partsColumn.implicitHeight
                    ColumnLayout {
                        id: partsColumn
                        width: partsScroll.availableWidth
                        spacing: 8
                        Repeater {
                            model: training.partsReady
                            delegate: Text {
                                required property var modelData
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                text: "✓ " + modelData.part_number + " " + modelData.description + " · " + modelData.images + " images · " + modelData.kind
                                color: Theme.color.text
                                font.family: Theme.font.sans
                                font.pixelSize: Theme.size.sm
                            }
                        }
                        Text {
                            visible: training.partsReady.length === 0
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            text: "No new or updated parts are ready for training."
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.sm
                        }
                        Repeater {
                            model: training.partsShort
                            delegate: Text {
                                required property var modelData
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                text: "⚠ " + modelData.part_number + " " + modelData.description + " · " + modelData.kind + " · "
                                    + (modelData.noDetections ? "no part detected in any capture – add images"
                                                              : "too few captures (" + modelData.images + " / " + modelData.needed + ") – add images")
                                color: Theme.color.warn
                                font.family: Theme.font.sans
                                font.pixelSize: Theme.size.sm
                            }
                        }
                        // Catalog parts never taught (no captures): not a warning, only counted.
                        Text {
                            visible: training.untaughtCount > 0
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            text: training.untaughtCount + (training.untaughtCount === 1 ? " part" : " parts") + " without images."
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.sm
                        }
                    }
                }
                Text { visible: training.message !== ""; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: training.message; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm }
                Text {
                    visible: training.capturesPending
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: "Wait for the station to finish checking and cleaning up images."
                    color: Theme.color.warn
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.sm
                }
                AppButton {
                    Layout.fillWidth: true
                    visible: training.canStart
                    kind: "primary"
                    size: "lg"
                    icon: "bolt"
                    text: "Start training"
                    onClicked: confirm.openWith("Start training now?",
                        "Training takes several hours. New or updated parts in this run: " + training.partsReady.length + ". "
                        + "Inspection, teach-in and model changes will be unavailable. "
                        + "The station will try to activate the new model automatically. You can restore the previous model under Models.",
                        "Start training", false, function () { training.start(); })
                }
            }
        }

        // Right: current / last job
        Card {
            Layout.fillWidth: true
            Layout.fillHeight: true
            padding: 16
            KeyboardScrollView {
                id: jobScroll
                objectName: "trainingJobScroll"
                anchors.fill: parent
                contentHeight: jobColumn.height

                ColumnLayout {
                    id: jobColumn
                    width: jobScroll.availableWidth
                    height: Math.max(implicitHeight, jobScroll.availableHeight)
                    spacing: 8
                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "CURRENT JOB"; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold; font.letterSpacing: 0.6 }
                        Item { Layout.fillWidth: true }
                        Badge { visible: !!tab.job.status; tone: tab.job.status === "succeeded" ? "ok" : tab.job.status === "running" ? "accent" : tab.job.status === "failed" ? "nok" : "warn"; text: tab.job.statusText || "" }
                    }
                    Text {
                        visible: !tab.job.id
                        text: "No training yet."
                        color: Theme.color.textMuted
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.base
                    }
                    Text { visible: !!tab.job.id; Layout.fillWidth: true; elide: Text.ElideRight; text: (tab.job.classes || []).join(" · "); color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm; font.weight: Font.DemiBold }
                    ColumnLayout {
                        visible: !!tab.job.id
                        Layout.fillWidth: true
                        Rectangle {
                            Layout.fillWidth: true
                            height: 12
                            radius: 6
                            color: Theme.color.surfaceSunk
                            Rectangle { height: parent.height; radius: 6; color: Theme.color.accent; width: parent.width * (tab.job.progress || 0) }
                        }
                        Text { Layout.fillWidth: true; horizontalAlignment: Text.AlignRight; wrapMode: Text.WordWrap; text: Math.round((tab.job.progress || 0) * 100) + " % · approx. " + (tab.job.eta || "-") + " left"; color: Theme.color.textMuted; font.family: Theme.font.mono; font.pixelSize: Theme.size.sm }
                    }
                    Text {
                        visible: !!tab.job.id && (!!tab.job.detail || !!tab.job.stageDetail)
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: (tab.job.stageTitle ? tab.job.stageTitle + ": " : "") + [tab.job.stageDetail, tab.job.detail].filter(function (t) { return !!t; }).join(" · ")
                        color: Theme.color.text
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.sm
                    }
                    Text { visible: !!tab.job.error; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: "Error: " + (tab.job.error || ""); color: Theme.color.nok; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm; font.weight: Font.DemiBold }
                    Flow {
                        Layout.fillWidth: true
                        spacing: 6
                        Repeater {
                            model: tab.job.stages || []
                            delegate: Badge {
                                required property var modelData
                                tone: modelData.status === "done" ? "ok" : modelData.status === "running" ? "accent" : modelData.status === "failed" ? "nok" : "neutral"
                                text: modelData.title
                            }
                        }
                    }
                    RowLayout {
                        spacing: 8
                        AppButton { visible: !!tab.job.cancellable; kind: "danger"; icon: "x"; text: "Cancel"
                            onClicked: confirm.openWith("Cancel training?", "You cannot resume a canceled job. Inspections will resume with the current model.", "Cancel training", true, function () { training.cancel(); }) }
                        AppButton { visible: !!tab.job.resumable; kind: "secondary"; icon: "refresh"; text: "Resume"; onClicked: training.resume() }
                        AppButton { visible: tab.job.status === "succeeded" && !!tab.job.candidateOpen; kind: "primary"; icon: "checkCircle"; text: "View candidate " + (tab.job.candidate || ""); onClicked: tab.openTab("models") }
                    }
                    Item { Layout.fillHeight: true }
                }
            }
        }
    }

    ConfirmDialog { id: confirm }
}
