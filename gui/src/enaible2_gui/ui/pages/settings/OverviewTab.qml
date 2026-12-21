import QtQuick
import QtQuick.Layouts
import Bps

// Settings → Overview: health of every part of the station, active model, counts.
Item {
    id: tab
    // Pass explicitly: a Loader also has a "status" property.
    required property var statusController
    signal openTab(string id)

    readonly property var parts: catalog.parts
    readonly property var stats: [
        { label: "Bags", value: catalog.bags.length, icon: "bag", warn: false },
        { label: "Parts", value: parts.length, icon: "grid", warn: false },
        { label: "Trained", value: parts.filter(function (p) { return p.trained === true; }).length, icon: "checkCircle", warn: false },
        { label: "Not trained", value: parts.filter(function (p) { return p.trained === false; }).length, icon: "alert", warn: true }
    ]

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 16

        // Four equal tiles, content centred.
        GridLayout {
            Layout.fillWidth: true
            columns: 4
            columnSpacing: 16
            uniformCellWidths: true
            Repeater {
                model: tab.stats
                delegate: Card {
                    required property var modelData
                    Layout.fillWidth: true
                    Layout.preferredWidth: 1
                    implicitHeight: 112
                    padding: 12
                    color: modelData.warn && modelData.value > 0 ? Theme.color.warnSoft : Theme.color.surface
                    border.color: modelData.warn && modelData.value > 0 ? Theme.color.warn : Theme.color.border
                    RowLayout {
                        anchors.centerIn: parent
                        spacing: 16
                        Rectangle {
                            Layout.alignment: Qt.AlignVCenter
                            width: 56; height: 56; radius: 14
                            color: modelData.warn ? Theme.color.warnSoft : Theme.color.accentSoft
                            border.width: 2
                            border.color: modelData.warn ? Theme.color.warnBorder : Theme.color.accentBorder
                            AppIcon { anchors.centerIn: parent; name: modelData.icon; size: 30; color: modelData.warn ? Theme.color.warn : Theme.color.accent }
                        }
                        ColumnLayout {
                            Layout.alignment: Qt.AlignVCenter
                            spacing: 0
                            Text { text: modelData.value; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: 40; font.weight: Font.Bold }
                            Text { text: modelData.label; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.DemiBold }
                        }
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            // Health list
            Card {
                Layout.fillWidth: true
                Layout.fillHeight: true
                padding: 16
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 8
                    Text { text: "STATION HEALTH"; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold; font.letterSpacing: 0.6 }
                    KeyboardScrollView {
                        id: statusScroll
                        objectName: "stationStatusScroll"
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        contentHeight: statusRows.implicitHeight
                        ColumnLayout {
                            id: statusRows
                            width: statusScroll.availableWidth
                            spacing: 8
                            Repeater {
                                model: tab.statusController.items
                                delegate: Rectangle {
                                    required property var modelData
                                    Layout.fillWidth: true
                                    implicitHeight: 56
                                    radius: 10
                                    color: modelData.ok ? Theme.color.okSoft : modelData.warn ? Theme.color.warnSoft : Theme.color.nokSoft
                                    border.width: 1
                                    border.color: modelData.ok ? Theme.color.okBorder : modelData.warn ? Theme.color.warnBorder : Theme.color.nokBorder
                                    RowLayout {
                                        anchors.fill: parent
                                        anchors.margins: 10
                                        spacing: 12
                                        AppIcon { name: modelData.icon; size: 22; color: modelData.ok ? Theme.color.ok : modelData.warn ? Theme.color.warn : Theme.color.nok }
                                        Text { Layout.preferredWidth: 200; text: modelData.label; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                                        Text { Layout.fillWidth: true; elide: Text.ElideRight; text: modelData.detail; color: Theme.color.textMuted; font.family: Theme.font.mono; font.pixelSize: Theme.size.sm }
                                        Badge { tone: modelData.ok ? "ok" : modelData.warn ? "warn" : "nok"; text: modelData.ok ? "OK" : modelData.warn ? "Notice" : "Fault" }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Model + training summary
            Card {
                Layout.preferredWidth: 420
                Layout.fillHeight: true
                padding: 16
                ColumnLayout {
                    anchors.fill: parent
                    spacing: 10
                    Text { text: "ACTIVE MODEL"; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold; font.letterSpacing: 0.6 }
                    Text { Layout.fillWidth: true; elide: Text.ElideRight; text: tab.statusController.bundleId || "unknown"; color: Theme.color.text; font.family: Theme.font.mono; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                    Text { text: tab.statusController.modelClasses + " classes" + (tab.statusController.fromCache ? " · cached" : ""); color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm }
                    AppButton { kind: "secondary"; icon: "checkCircle"; text: "Manage models"; onClicked: tab.openTab("models") }
                    Rectangle { Layout.fillWidth: true; height: 1; color: Theme.color.divider }
                    Text { text: "TRAINING"; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold; font.letterSpacing: 0.6 }
                    Text {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: !training.online ? training.offlineText
                              : training.running ? "Training · " + Math.round((training.job.progress || 0) * 100) + " % · " + (training.job.eta || "-") + " left"
                              : training.partsReady.length > 0 ? training.partsReady.length + (training.partsReady.length === 1 ? " part" : " parts") + " ready for training"
                              : "No training pending"
                        color: Theme.color.text
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.base
                    }
                    AppButton { kind: "primary"; icon: "bolt"; text: "Go to training"; onClicked: tab.openTab("training") }
                    Item { Layout.fillHeight: true }
                    Text { text: "Release " + (app.releaseVersion || "unknown") + " · GUI version " + app.version; color: Theme.color.textSubtle; font.family: Theme.font.mono; font.pixelSize: Theme.size.xs }
                }
            }
        }
    }
}
