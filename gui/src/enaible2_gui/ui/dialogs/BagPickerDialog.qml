import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps

// Fixed-size, touch-first P-number picker for the operator home screen.
AppModal {
    id: dlg
    title: "Select bag"
    subtitle: "Enter a P number or tap a tile."
    width: 960
    preferredHeight: 650
    fixedHeight: true
    cornerRadius: 24
    closeOnOutside: false
    prominentClose: true
    signal selected(string bagId)

    property string query: ""
    property int pageIndex: 0
    readonly property int pageSize: 12
    readonly property var filtered: {
        var q = query.trim();
        return catalog.bags.filter(function (bag) {
            return bag.pNumber !== null && bag.pNumber !== undefined
                    && (!q || String(bag.pNumber).indexOf(q) === 0);
        });
    }
    readonly property int pageCount: Math.max(1, Math.ceil(filtered.length / pageSize))
    readonly property int pg: Math.min(pageIndex, pageCount - 1)
    readonly property var slice: filtered.slice(pg * pageSize, pg * pageSize + pageSize)

    function resetSearch() {
        searchField.text = "";
        query = "";
        pageIndex = 0;
    }

    onOpened: {
        resetSearch();
    }
    onClosed: {
        resetSearch();
        Qt.inputMethod.hide();
    }

    SearchField {
        id: searchField
        Layout.fillWidth: true
        implicitHeight: 64
        placeholder: "Enter P number …"
        inputMethodHints: Qt.ImhDigitsOnly
        validator: RegularExpressionValidator { regularExpression: /[0-9]*/ }
        onEdited: function (value) {
            dlg.query = value;
            dlg.pageIndex = 0;
        }
        onAccepted: Qt.inputMethod.hide()
    }

    Rectangle {
        Layout.fillWidth: true
        Layout.fillHeight: true
        // Preserve touch targets when the keyboard reduces the popup viewport.
        // AppModal scrolls the content once this natural height no longer fits.
        implicitHeight: bagGrid.implicitHeight + 24
        Layout.minimumHeight: implicitHeight
        radius: 14
        color: Theme.color.surfaceAlt
        border.width: 1
        border.color: Theme.color.border

        GridLayout {
            id: bagGrid
            objectName: "bagPickerGrid"
            anchors.fill: parent
            anchors.margins: 12
            columns: 4
            rows: 3
            rowSpacing: 12
            columnSpacing: 12

            Repeater {
                model: dlg.pageSize
                delegate: Rectangle {
                    objectName: "bagPickerTile" + index
                    required property int index
                    readonly property var bagData: index < dlg.slice.length ? dlg.slice[index] : null
                    activeFocusOnTab: bagData !== null
                    Accessible.role: Accessible.Button
                    Accessible.name: bagData ? "Bag P" + bagData.pNumber : ""
                    Accessible.onPressAction: choose()
                    Keys.onReturnPressed: function (event) { if (!event.isAutoRepeat) choose(); }
                    Keys.onEnterPressed: function (event) { if (!event.isAutoRepeat) choose(); }
                    Keys.onSpacePressed: function (event) { if (!event.isAutoRepeat) choose(); }
                    function choose() {
                        if (!bagData) return;
                        dlg.selected(bagData.id);
                        Qt.inputMethod.hide();
                        dlg.close();
                    }
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.minimumHeight: 80
                    implicitHeight: 80
                    radius: 14
                    color: bagData ? (tileMouse.pressed ? Theme.color.accentSoft : Theme.color.surface) : "transparent"
                    border.width: bagData ? 2 : 0
                    border.color: activeFocus ? Theme.color.accent : bagData && bagData.inspectable === false ? Theme.color.warnBorder : Theme.color.accentBorder
                    readonly property bool untrained: bagData !== null && bagData.inspectable === false

                    Text {
                        anchors.bottom: parent.bottom
                        anchors.bottomMargin: 6
                        anchors.horizontalCenter: parent.horizontalCenter
                        visible: parent.untrained
                        text: "not trained"
                        color: Theme.color.warn
                        font.family: Theme.font.sans
                        font.pixelSize: 14
                        font.weight: Font.Bold
                    }

                    Text {
                        anchors.centerIn: parent
                        anchors.verticalCenterOffset: parent.untrained ? -8 : 0
                        visible: parent.bagData !== null
                        text: parent.bagData ? "P" + parent.bagData.pNumber : ""
                        color: Theme.color.text
                        font.family: Theme.font.mono
                        font.pixelSize: 32
                        font.weight: Font.Bold
                    }

                    MouseArea {
                        id: tileMouse
                        anchors.fill: parent
                        enabled: parent.bagData !== null
                        onClicked: parent.choose()
                    }
                }
            }
        }

        Text {
            visible: dlg.slice.length === 0
            anchors.centerIn: parent
            text: "No matching P number."
            color: Theme.color.textMuted
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.md
            font.weight: Font.DemiBold
        }
    }

    footer: [
        Text {
            text: dlg.filtered.length + (dlg.filtered.length === 1 ? " bag" : " bags") + " · page " + (dlg.pg + 1) + " / " + dlg.pageCount
            color: Theme.color.textMuted
            font.family: Theme.font.mono
            font.pixelSize: Theme.size.base
        },
        Item { Layout.fillWidth: true },
        AppButton {
            kind: "secondary"
            size: "lg"
            icon: "chevronLeft"
            text: "Back"
            enabled: dlg.pg > 0
            onClicked: dlg.pageIndex = dlg.pg - 1
        },
        AppButton {
            kind: "secondary"
            size: "lg"
            iconRight: "chevronRight"
            text: "Next"
            enabled: dlg.pg < dlg.pageCount - 1
            onClicked: dlg.pageIndex = dlg.pg + 1
        }
    ]
}
