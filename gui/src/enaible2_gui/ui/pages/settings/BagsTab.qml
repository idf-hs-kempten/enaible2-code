import QtQuick
import QtQuick.Layouts
import Bps
import "../../dialogs"

// Settings → Bags: searchable, paginated bags table.
Item {
    id: tab
    property string query: ""
    property int page: 0
    // 8 bags per page; the rows share the area evenly (none cut off).
    readonly property int pageSize: 8
    readonly property int rowHeight: Math.floor(rowsArea.height / pageSize)

    readonly property var filtered: {
        var q = query.toLowerCase();
        var all = catalog.bags;
        if (!q)
            return all;
        return all.filter(function (b) {
            return b.description.toLowerCase().indexOf(q) >= 0 || b.id.indexOf(q) >= 0
                    || ("p" + b.pNumber).indexOf(q) >= 0;
        });
    }
    readonly property int pageCount: Math.max(1, Math.ceil(filtered.length / pageSize))
    readonly property int pg: Math.min(page, pageCount - 1)
    readonly property var slice: filtered.slice(pg * pageSize, pg * pageSize + pageSize)

    readonly property int wP: 90
    readonly property int wId: 130
    readonly property int wParts: 190
    readonly property int wUpd: 120

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            SearchField {
                id: bagSearch
                Layout.fillWidth: true
                placeholder: "Search bags…"
                onEdited: function (value) { tab.query = value; tab.page = 0; }
            }
            AppButton {
                kind: "primary"
                icon: "plus"
                text: "New bag"
                onClicked: Router.go(Qt.resolvedUrl("../NewBagWizard.qml"))
            }
        }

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
                    Layout.preferredHeight: 48
                    spacing: 0
                    ColHead { text: "P no."; Layout.preferredWidth: tab.wP }
                    ColHead { text: "Article no."; Layout.preferredWidth: tab.wId }
                    ColHead { text: "Description"; Layout.fillWidth: true }
                    ColHead { text: "Contents"; Layout.preferredWidth: tab.wParts }
                    ColHead { text: "Changed"; Layout.preferredWidth: tab.wUpd }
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
                            text: tab.query !== "" ? "No bags match this search." : "No bags yet."
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.md
                        }
                        AppButton {
                            anchors.horizontalCenter: parent.horizontalCenter
                            visible: tab.query !== ""
                            text: "Clear search"
                            onClicked: bagSearch.text = ""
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
                                    Cell { Layout.preferredWidth: tab.wP; text: "P" + modelData.pNumber; font.weight: Font.Bold }
                                    Cell { Layout.preferredWidth: tab.wId; text: modelData.id }
                                    Cell { Layout.fillWidth: true; text: modelData.description }
                                    Cell { Layout.preferredWidth: tab.wParts; text: modelData.typeCount + (modelData.typeCount === 1 ? " type · " : " types · ") + modelData.totalQty + " pcs" }
                                    Cell { Layout.preferredWidth: tab.wUpd; text: modelData.updated }
                                }
                                MouseArea {
                                    id: rowMouse
                                    anchors.fill: parent
                                    onClicked: bagDetail.openFor(modelData.id)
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

    BagDetailDialog { id: bagDetail; objectName: "bagDetail" }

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
