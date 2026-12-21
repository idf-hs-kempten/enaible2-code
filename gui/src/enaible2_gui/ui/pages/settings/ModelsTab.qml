import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps
import "../../dialogs"

// Settings → Models: bundles with metrics, candidate vs active, class report, activate.
// Newest first; the number is the install order (generation), the time is the workstation's clock.
// The way back is the tile marked "Previous model" (`previous_id`), activated like any other.
Item {
    id: tab

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Text {
                Layout.fillWidth: true
                text: "Active: " + (models.active.number ? models.active.number + " · " : "") + (models.active.label || "-")
                color: Theme.color.text
                font.family: Theme.font.sans
                font.pixelSize: Theme.size.md
                font.weight: Font.Bold
                elide: Text.ElideRight
            }
            InfoButton {
                objectName: "modelsInfoButton"
                title: "Models"
                infoText: "After training, the station tries to activate the new model automatically. If the test image check fails, the current model stays active.\n\n"
                          + "<b>Active:</b> used for inspections.<br><b>Candidate:</b> trained and awaiting activation.<br>"
                          + "<b>Previously active:</b> available for reuse.<br><b>Invalid:</b> files are missing or damaged.<br>"
                          + "<b>Factory model:</b> starting point for training.<br><b>Previous model:</b> the last model used before the current one.\n\n"
                          + "Quality warnings do not prevent activation. To switch back, activate the model marked \"Previous model\".\n\n"
                          + "<b>Metrics</b> appear only for models evaluated on real bag images. Lower values are better. "
                          + "The false rejection rate is the percentage of correctly packed bags rejected. "
                          + "False accepts show how many faulty test cases passed. "
                          + "The upper bound estimates how high the false accept rate could be.\n\n"
                          + "If the active model fails to load, select another model to resume inspection."
            }
            AppButton { kind: "secondary"; icon: "refresh"; text: "Refresh"; onClicked: models.refresh() }
        }

        KeyboardScrollView {
            id: detailsScroll
            objectName: "modelDetailsScroll"
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(detailsColumn.implicitHeight, tab.height * 0.45)
            contentHeight: detailsColumn.implicitHeight
            visible: detailsColumn.implicitHeight > 0
            ColumnLayout {
                id: detailsColumn
                width: detailsScroll.availableWidth
                spacing: 12
                // Locked while training runs.
                LockNote { objectName: "modelsLockNote"; text: models.lockText || "" }

                // Inference fault (e.g. the model does not load): activation stays possible.
                Rectangle {
                    objectName: "modelsInferenceError"
                    visible: (models.inferenceError || "") !== ""
                    Layout.fillWidth: true
                    implicitHeight: errCol.implicitHeight + 24
                    radius: 10
                    color: Theme.color.nokSoft
                    border.width: 2
                    border.color: Theme.color.nok
                    ColumnLayout {
                        id: errCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.margins: 14
                        spacing: 4
                        Text { Layout.fillWidth: true; wrapMode: Text.WordWrap; text: "Inference fault – no inspection"; color: Theme.color.nok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                        Text { Layout.fillWidth: true; wrapMode: Text.WrapAtWordBoundaryOrAnywhere; text: models.inferenceError || ""; color: Theme.color.text; font.family: Theme.font.mono; font.pixelSize: Theme.size.sm }
                    }
                }

                // Automatic activation after the latest training: result and warnings; the
                // supervisor decides whether to switch back.
                Rectangle {
                    id: autoCard
                    objectName: "modelsAutoActivation"
                    readonly property var info: models.autoActivation || ({})
                    visible: !!info.jobId
                    Layout.fillWidth: true
                    implicitHeight: autoCol.implicitHeight + 24
                    radius: 10
                    color: info.activated && (info.warnings || []).length === 0 ? Theme.color.okSoft : Theme.color.warnSoft
                    border.width: 2
                    border.color: info.activated && (info.warnings || []).length === 0 ? Theme.color.ok : Theme.color.warn
                    ColumnLayout {
                        id: autoCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.margins: 14
                        spacing: 4
                        Text { Layout.fillWidth: true; wrapMode: Text.WordWrap; text: (autoCard.info.title || "") + " · after training " + (autoCard.info.jobId || ""); color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                        Text { Layout.fillWidth: true; wrapMode: Text.WordWrap; text: autoCard.info.detail || ""; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm }
                        Text {
                            visible: (autoCard.info.warnings || []).length > 0
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            text: "Training warnings:\n" + (autoCard.info.warnings || []).map(function (w) { return "• " + w; }).join("\n")
                            color: Theme.color.nok
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.sm
                        }
                    }
                }

                Rectangle {
                    visible: models.message !== ""
                    Layout.fillWidth: true
                    implicitHeight: msg.implicitHeight + 20
                    radius: 10
                    color: models.messageIsError ? Theme.color.nokSoft : Theme.color.okSoft
                    Text { id: msg; anchors.fill: parent; anchors.margins: 10; wrapMode: Text.WordWrap; text: models.message; color: models.messageIsError ? Theme.color.nok : Theme.color.ok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }
                }

                // Candidate vs active
                Card {
                    visible: models.comparison.length > 0
                    Layout.fillWidth: true
                    padding: 14
                    implicitHeight: cmp.implicitHeight + 28
                    ColumnLayout {
                        id: cmp
                        anchors.left: parent.left
                        anchors.right: parent.right
                        spacing: 4
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Text { text: "CANDIDATE VS. ACTIVE"; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold; font.letterSpacing: 0.6 }
                            Text { Layout.fillWidth: true; elide: Text.ElideRight; text: (models.candidate.number ? models.candidate.number + " · " : "") + (models.candidate.label || ""); color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm; font.weight: Font.DemiBold }
                            Badge { visible: (models.candidate.degradedCount || 0) > 0; tone: "nok"; text: models.candidate.degradedCount === 1 ? "1 class worse" : (models.candidate.degradedCount || 0) + " classes worse" }
                            AppButton { visible: !!models.candidate.hasReport; kind: "ghost"; size: "sm"; icon: "list"; text: "Report"; onClicked: report.openFor(models.candidate) }
                        }
                        KeyboardScrollView {
                            id: warningsScroll
                            objectName: "modelWarningsScroll"
                            visible: (models.candidate.warnings || []).length > 0
                            Layout.fillWidth: true
                            implicitHeight: Math.min(warningsText.implicitHeight, tab.height / 4)
                            contentHeight: warningsText.implicitHeight
                            Text {
                                id: warningsText
                                width: warningsScroll.availableWidth
                                wrapMode: Text.WordWrap
                                text: (models.candidate.warnings || []).map(function (w) { return "• " + w; }).join("\n")
                                color: Theme.color.nok
                                font.family: Theme.font.sans
                                font.pixelSize: Theme.size.sm
                            }
                        }
                        Flow {
                            Layout.fillWidth: true
                            spacing: 16
                            Repeater {
                                model: models.comparison
                                delegate: Text {
                                    required property var modelData
                                    text: (modelData.label || modelData.key) + ": " + modelData.candidate + " (active " + modelData.active + ")"
                                    color: Theme.color.text
                                    font.family: Theme.font.mono
                                    font.pixelSize: Theme.size.sm
                                }
                            }
                        }
                    }
                }

            }
        }

        // One rounded tile per model (the active one green), like the home screen's tiles.
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true
            ListView {
                id: list
                anchors.fill: parent
                clip: true
                spacing: 10
                model: models.bundles
                delegate: Rectangle {
                    required property var modelData
                    required property int index
                    width: list.width
                    implicitHeight: row.implicitHeight + 28
                    radius: Theme.radius.lg
                    color: modelData.active ? Theme.color.okSoft : Theme.color.surface
                    border.width: 2
                    border.color: modelData.active ? Theme.color.ok : Theme.color.border
                    RowLayout {
                        id: row
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 16
                        anchors.rightMargin: 16
                        spacing: 12
                        ColumnLayout {
                            Layout.fillWidth: true
                            Layout.minimumWidth: 0
                            spacing: 2
                            Flow {
                                Layout.fillWidth: true
                                spacing: 8
                                Text { visible: modelData.number !== ""; text: modelData.number; color: Theme.color.text; font.family: Theme.font.mono; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                                Text { width: Math.min(implicitWidth, parent.width); elide: Text.ElideRight; text: modelData.label; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                                Badge { tone: modelData.active ? "ok" : modelData.status === "candidate" ? "accent" : modelData.status === "invalid" ? "nok" : "neutral"; text: modelData.statusText }
                                Badge { visible: !!modelData.previous; objectName: "previousBadge"; tone: "accent"; text: "Previous model" }
                                Badge { visible: modelData.factory; tone: "neutral"; text: "Factory model" }
                                Badge { visible: modelData.degradedCount > 0; tone: "nok"; text: modelData.degradedCount === 1 ? "1 class worse" : modelData.degradedCount + " classes worse" }
                                Badge { visible: modelData.warnings.length > 0; tone: "nok"; text: modelData.warnings.length === 1 ? "1 warning" : modelData.warnings.length + " warnings" }
                            }
                            Text { Layout.fillWidth: true; wrapMode: Text.WrapAnywhere; text: modelData.id + (modelData.createdAt ? " · " + modelData.createdAt + " (workstation clock)" : "") + (modelData.newClasses.length ? " · new classes " + modelData.newClasses.join(", ") : ""); color: Theme.color.textMuted; font.family: Theme.font.mono; font.pixelSize: Theme.size.xs }
                            Text {
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                text: modelData.metrics.map(function (m) { return (m.label || m.key) + " " + m.value; }).join("  ·  ") + (modelData.error ? "  ·  Error: " + modelData.error : "")
                                color: Theme.color.textMuted
                                font.family: Theme.font.mono
                                font.pixelSize: Theme.size.xs
                            }
                        }
                        AppButton {
                            visible: modelData.hasReport
                            kind: "secondary"
                            icon: "list"
                            text: "Report"
                            onClicked: report.openFor(modelData)
                        }
                        AppButton {
                            visible: !modelData.active && modelData.status !== "invalid"
                            enabled: !models.busy && !models.trainingBlocked
                            kind: modelData.status === "candidate" ? "primary" : "secondary"
                            icon: "check"
                            text: "Activate"
                            onClicked: confirm.openWith("Activate model?",
                                "\"" + modelData.label + "\" will be activated and checked with the golden image. If the test fails, the current model stays active."
                                + (modelData.warnings.length > 0
                                   ? "\n\nTraining warnings:\n" + modelData.warnings.map(function (w) { return "• " + w; }).join("\n") + "\nYou can still activate it."
                                   : modelData.degradedCount > 0
                                   ? "\n\nWarning, detected worse than before: " + modelData.degradedNames.join(", ") + ". You can still activate it."
                                   : ""),
                                "Activate", false, function () { models.activate(modelData.id); })
                        }
                    }
                }
                Text {
                    anchors.centerIn: parent
                    visible: list.count === 0
                    text: "No models loaded. Check the connection to the inference service."
                    color: Theme.color.textMuted
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                }
            }
        }
    }

    ConfirmDialog { id: confirm }
    ClassReportDialog { id: report; objectName: "classReportDialog" }
}
