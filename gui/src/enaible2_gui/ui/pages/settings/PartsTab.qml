import QtQuick
import QtQuick.Layouts
import Bps
import "../../dialogs"

// Settings → Parts: searchable, paginated parts table.
Item {
    id: tab
    property string query: ""
    property int page: 0
    // 8 parts per page; the rows share the area evenly (none cut off).
    readonly property int pageSize: 8
    readonly property int rowHeight: Math.floor(rowsArea.height / pageSize)

    readonly property var filtered: {
        var q = query.toLowerCase();
        var all = catalog.parts;
        if (!q)
            return all;
        return all.filter(function (p) {
            return p.description.toLowerCase().indexOf(q) >= 0 || p.part_number.toLowerCase().indexOf(q) >= 0;
        });
    }
    readonly property int pageCount: Math.max(1, Math.ceil(filtered.length / pageSize))
    readonly property int pg: Math.min(page, pageCount - 1)
    readonly property var slice: filtered.slice(pg * pageSize, pg * pageSize + pageSize)

    // Column widths shared by header and rows. The picture is a lying cut-out (the part's
    // long axis horizontal, fixed scale) shown wide (2.5:1, cropped top and bottom only)
    // so screws fill the cell; it gets the most room.
    readonly property int imgH: rowHeight - 8
    readonly property int imgW: Math.round(imgH * 2.5)
    readonly property int wImg: imgW + 24
    readonly property int wNr: 200
    readonly property int wUpd: 120
    readonly property int wStatus: 150

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            SearchField {
                id: partSearch
                Layout.fillWidth: true
                placeholder: "Search parts (e.g. 100-001 or M3)…"
                onEdited: function (value) { tab.query = value; tab.page = 0; }
            }
            AppButton {
                objectName: "newPartButton"
                kind: "primary"
                icon: "plus"
                text: "New part"
                enabled: typeof capture === "undefined" || !capture.teachLocked
                onClicked: Router.go(Qt.resolvedUrl("../NewPartWizard.qml"))
            }
        }

        // Teach-in is locked while training runs.
        LockNote { objectName: "partsLockNote"; text: typeof capture !== "undefined" ? capture.lockText || "" : "" }

        // One white card: header, rows and pager share its surface, only thin lines between.
        Card {
            Layout.fillWidth: true
            Layout.fillHeight: true
            padding: 0

            ColumnLayout {
                anchors.fill: parent
                spacing: 0

                RowLayout {
                    Layout.fillWidth: true
                    Layout.leftMargin: 20
                    Layout.rightMargin: 20
                    Layout.preferredHeight: Theme.touch.btnLg
                    spacing: 0
                    ColHead { text: "Image"; Layout.preferredWidth: tab.wImg }
                    ColHead { text: "Part no."; Layout.preferredWidth: tab.wNr }
                    ColHead { text: "Description"; Layout.fillWidth: true }
                    ColHead { text: "Changed"; Layout.preferredWidth: tab.wUpd }
                    RowLayout {
                        Layout.preferredWidth: tab.wStatus
                        Layout.fillWidth: false
                        spacing: 0
                        ColHead { text: "Status" }
                        InfoButton {
                            objectName: "partsStatusInfoButton"
                            title: "Part status"
                            infoText: "<b>Trained:</b> The active model recognizes this part type.\n\n"
                                      + "<b>Not trained:</b> Select the part, tap \"Add images\", then go to Training and tap \"Start training\".\n\n"
                                      + "<b>Out of date:</b> Images have changed. Retrain the model to apply the changes.\n\n"
                                      + "<b>Unknown:</b> The station could not check the active model.\n\n"
                                      + "Inspection requires a model trained on every part type in the bag."
                        }
                        Item { Layout.fillWidth: true }
                    }
                }
                Line {}

                Item {
                    id: rowsArea
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    Column {
                        anchors.centerIn: parent
                        width: parent.width - 40
                        spacing: 16
                        visible: tab.filtered.length === 0
                        Text {
                            width: parent.width
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: tab.query !== "" ? "No parts match this search." : "No parts yet."
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.md
                        }
                        AppButton {
                            anchors.horizontalCenter: parent.horizontalCenter
                            visible: tab.query !== ""
                            text: "Clear search"
                            onClicked: partSearch.text = ""
                        }
                    }
                    Column {
                        width: parent.width
                        Repeater {
                            model: tab.slice
                            delegate: Item {
                                required property var modelData
                                required property int index
                                width: rowsArea.width
                                height: tab.rowHeight
                                Rectangle {
                                    anchors.fill: parent
                                    anchors.leftMargin: 8
                                    anchors.rightMargin: 8
                                    anchors.topMargin: 2
                                    anchors.bottomMargin: 2
                                    radius: 8
                                    color: rowMouse.pressed ? Theme.color.accentSoft : "transparent"
                                }
                                Rectangle {
                                    visible: index < tab.slice.length - 1
                                    anchors.bottom: parent.bottom
                                    anchors.left: parent.left
                                    anchors.right: parent.right
                                    anchors.leftMargin: 20
                                    anchors.rightMargin: 20
                                    height: 1
                                    color: Theme.color.divider
                                }
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 20
                                    anchors.rightMargin: 20
                                    spacing: 0
                                    Item {
                                        Layout.preferredWidth: tab.wImg
                                        Layout.fillHeight: true
                                        PartImage { anchors.verticalCenter: parent.verticalCenter; width: tab.imgW; height: tab.imgH; classNumber: modelData.id }
                                    }
                                    Cell { Layout.preferredWidth: tab.wNr; text: modelData.part_number; font.weight: Font.DemiBold }
                                    Cell { Layout.fillWidth: true; text: modelData.description }
                                    Cell { Layout.preferredWidth: tab.wUpd; text: modelData.updated }
                                    Item {
                                        Layout.preferredWidth: tab.wStatus
                                        Layout.fillHeight: true
                                        Badge {
                                            anchors.verticalCenter: parent.verticalCenter
                                            tone: modelData.retrainPending ? "warn" : modelData.trained === true ? "ok" : modelData.trained === false ? "warn" : "neutral"
                                            text: modelData.retrainPending ? "Out of date" : modelData.trained === true ? "Trained" : modelData.trained === false ? "Not trained" : "Unknown"
                                        }
                                    }
                                }
                                MouseArea {
                                    id: rowMouse
                                    anchors.fill: parent
                                    onClicked: partDetail.openFor(modelData.id)
                                }
                            }
                        }
                    }
                }

                Line {}
                Pager {
                    Layout.fillWidth: true
                    page: tab.pg
                    total: tab.filtered.length
                    pageSize: tab.pageSize
                    onGoTo: function (p) { tab.page = p; }
                }
            }
        }
    }

    PartDetailDialog { id: partDetail; objectName: "partDetail" }

    component ColHead: Text {
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
        font.weight: Font.Bold
        elide: Text.ElideRight
    }
    component Cell: Text {
        elide: Text.ElideRight
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.base
    }
    component Line: Rectangle {
        Layout.fillWidth: true
        Layout.leftMargin: 20
        Layout.rightMargin: 20
        implicitHeight: 1
        color: Theme.color.divider
    }
}
