import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps

// Detail view for one bag: badges and its contents.
AppModal {
    id: dlg
    width: 760

    property string bagId: ""
    readonly property var bag: catalog.revision >= 0 && bagId !== "" ? catalog.getBag(bagId) : ({})
    readonly property var parts: bag.parts ? bag.parts : []

    title: bag.description || ("Bag P" + (bag.pNumber || ""))
    subtitle: "P" + (bag.pNumber || "") + " · article number " + (bag.id || "")

    function openFor(id) {
        bagId = id;
        open();
    }

    Flow {
        Layout.fillWidth: true
        spacing: 10
        Badge { tone: "accent"; text: (dlg.bag.typeCount || 0) + " types" }
        Badge { tone: "neutral"; text: (dlg.bag.totalQty || 0) + " pieces total" }
        Badge { tone: "neutral"; mono: true; text: "Changed: " + (dlg.bag.updated || "") }
        Badge { visible: dlg.bag.inspectable === false; tone: "warn"; text: "Train all part types before inspection." }
    }

    Text {
        text: "Contents"
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.md
        font.weight: Font.Bold
    }

    // Only this list scrolls when a bag has many part types; title, badges and the
    // buttons stay in place.
    Rectangle {
        id: contentBox
        readonly property int rowH: 64
        readonly property int maxH: Math.max(rowH * 2, dlg.usableHeight - 330)
        Layout.fillWidth: true
        implicitHeight: Math.min(dlg.parts.length * rowH, maxH) + 4
        radius: Theme.radius.md
        color: Theme.color.surface
        border.width: 1
        border.color: Theme.color.divider

        ListView {
            id: contentList
            anchors.fill: parent
            anchors.margins: 2
            clip: true
            interactive: contentHeight > height
            boundsBehavior: Flickable.StopAtBounds
            model: dlg.parts
            ScrollIndicator.vertical: ScrollIndicator { active: contentList.interactive }
            delegate: Item {
                required property var modelData
                required property int index
                readonly property var part: catalog.revision >= 0 ? catalog.getPart(modelData.id) : ({})
                width: contentList.width
                height: contentBox.rowH
                Rectangle {
                    visible: index < dlg.parts.length - 1
                    anchors.bottom: parent.bottom
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    height: 1
                    color: Theme.color.divider
                }
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 20
                    anchors.topMargin: 8
                    anchors.bottomMargin: 8
                    spacing: 16
                    PartImage {
                        Layout.preferredWidth: Math.round(Layout.preferredHeight * 2.5)
                        Layout.preferredHeight: contentBox.rowH - 16
                        classNumber: Number(modelData.id)
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Text {
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            text: part.description || ""
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.base
                            font.weight: Font.DemiBold
                        }
                        Text {
                            Layout.fillWidth: true
                            elide: Text.ElideRight
                            text: part.part_number || ""
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.sm
                        }
                    }
                    Text {
                        text: modelData.qty + " pcs"
                        color: Theme.color.text
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.base
                        font.weight: Font.Bold
                    }
                }
            }
        }
    }

    footer: [
        AppButton { kind: "danger"; icon: "trash"; text: "Delete bag"; onClicked: confirmDelete.openWith("Delete bag?", "P" + (dlg.bag.pNumber || "") + " · " + (dlg.bag.description || "") + " will be deleted from the local catalog.", "Delete", true, function () { catalog.deleteBag(dlg.bagId); dlg.close(); }) },
        Item { Layout.fillWidth: true },
        AppButton { kind: "secondary"; text: "Close"; onClicked: dlg.close() },
        AppButton {
            kind: "primary"
            icon: "edit"
            text: "Edit"
            onClicked: {
                var id = dlg.bagId;
                dlg.close();
                Router.go(Qt.resolvedUrl("../pages/NewBagWizard.qml"), { editBagId: id });
            }
        }
    ]

    ConfirmDialog { id: confirmDelete }
}
