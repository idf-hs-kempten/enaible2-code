import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps

// "New bag": 3-step wizard: details → assign parts → confirm.
Item {
    id: wiz
    property string editBagId: ""
    readonly property bool editing: editBagId !== ""
    property int step: 0
    property string articleNumberText: ""
    property string pNumberText: ""
    property string bagDesc: ""
    property string query: ""
    property var selected: ({})   // class number -> qty
    readonly property var steps: ["Details", "Parts", "Confirm"]
    readonly property var originalBag: editing ? catalog.getBag(editBagId) : ({})
    // Article number and P number are the bag's keys: entered once, never changed.
    readonly property bool articleNumberValid: editing || catalog.isArticleNumberAvailable(articleNumberText)
    readonly property bool pNumberValid: editing
            || catalog.isPNumberAvailable(pNumberText)
    property string saveError: ""

    Component.onCompleted: {
        if (!editing)
            return;
        articleNumberText = originalBag.id;
        pNumberText = String(originalBag.pNumber);
        bagDesc = originalBag.description || "";
        var initial = {};
        var bagParts = originalBag.parts || [];
        for (var i = 0; i < bagParts.length; ++i)
            initial[bagParts[i].id] = bagParts[i].qty;
        selected = initial;
    }

    readonly property int total: {
        var t = 0;
        for (var k in selected)
            t += selected[k];
        return t;
    }
    readonly property int typeCount: Object.keys(selected).length

    function qtyOf(id) { return selected[id] || 0; }
    function setQty(id, q) {
        var s = {};
        for (var k in selected)
            s[k] = selected[k];
        if (q <= 0)
            delete s[id];
        else
            s[id] = q;
        selected = s;
    }
    function selectedList() {
        var out = [];
        for (var k in selected)
            out.push({ id: k, qty: selected[k] });
        return out;
    }
    function finish() {
        var ok;
        if (wiz.editing)
            ok = catalog.updateBag(wiz.editBagId, wiz.bagDesc, wiz.selected);
        else
            ok = catalog.createBag(wiz.articleNumberText, wiz.pNumberText, wiz.bagDesc, wiz.selected) !== "";
        if (ok)
            Router.back();
        else
            wiz.saveError = "The bag could not be saved. Please check your entries.";
    }

    // Header
    WizardHeader {
        id: header
        objectName: "bagWizardHeader"
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: wiz.editing ? "Edit bag" : "New bag"
        steps: wiz.steps
        current: wiz.step
        forwardEnabled: wiz.step === 0 ? wiz.articleNumberValid && wiz.pNumberValid : wiz.typeCount > 0
        onBack: {
            if (wiz.step === 0) Router.back();
            else wiz.step--;
        }
        onForward: {
            if (wiz.step === 2) wiz.finish();
            else wiz.step++;
        }
    }

    // Content
    StackLayout {
        id: content
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        currentIndex: wiz.step

        // Step 0: details
        KeyboardScrollView {
            contentWidth: availableWidth
            ColumnLayout {
                width: 720
                x: Math.max(0, (content.width - width) / 2)
                spacing: 16
                Item { implicitHeight: 16 }
                Text { text: wiz.editing ? "Edit bag details" : "Create bag"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.xl; font.weight: Font.Bold }
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: wiz.editing ? "Article number and P number identify the bag and cannot be changed."
                                      : "Article number and P number must be unique and cannot be changed later."
                    color: Theme.color.textMuted
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 16
                    Field {
                        label: "Article number"; required: !wiz.editing; Layout.fillWidth: true
                        hint: wiz.editing ? "" : "Digits only, up to 8."
                        AppTextField {
                            text: wiz.articleNumberText
                            placeholder: "e.g. 1001"
                            readOnly: wiz.editing
                            maximumLength: 8
                            inputMethodHints: Qt.ImhDigitsOnly
                            validator: RegularExpressionValidator { regularExpression: /[0-9]*/ }
                            onTextChanged: wiz.articleNumberText = text
                        }
                    }
                    Field {
                        label: "P number"; required: !wiz.editing; Layout.fillWidth: true
                        hint: wiz.editing ? "" : "Number from 1 to " + catalog.maxPNumber + "."
                        AppTextField {
                            text: wiz.pNumberText
                            placeholder: "e.g. 99"
                            maximumLength: 10
                            readOnly: wiz.editing
                            inputMethodHints: Qt.ImhDigitsOnly
                            validator: RegularExpressionValidator { regularExpression: /[0-9]*/ }
                            onTextChanged: wiz.pNumberText = text
                        }
                    }
                }
                Text {
                    visible: wiz.articleNumberText !== "" && !wiz.articleNumberValid
                    Layout.fillWidth: true
                    text: catalog.isArticleNumberValid(wiz.articleNumberText)
                          ? "This article number is already in use."
                          : "Enter up to 8 digits without a leading zero."
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.sm
                }
                Text {
                    visible: wiz.pNumberText !== "" && !wiz.pNumberValid
                    Layout.fillWidth: true
                    text: "Enter an unused P number from 1 to " + catalog.maxPNumber + "."
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.sm
                }
                Field {
                    label: "Description (optional)"; Layout.fillWidth: true
                    AppTextField { text: wiz.bagDesc; placeholder: "e.g. Screw kit M3 short"; onTextChanged: wiz.bagDesc = text }
                }
                Text {
                    visible: wiz.saveError !== ""
                    Layout.fillWidth: true
                    text: wiz.saveError
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.sm
                }
            }
        }

        // Step 1: assign parts
        // Same look as the parts list: one white card, thin lines, lying part pictures.
        Item {
            RowLayout {
                anchors.fill: parent
                anchors.margins: 20
                spacing: 20

                // Part search + list
                Card {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    padding: 0
                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 0
                        SearchField {
                            Layout.fillWidth: true
                            Layout.margins: 16
                            implicitHeight: 60
                            fontSize: Theme.size.md
                            placeholder: "Search and add parts (e.g. 100-001 or M3)…"
                            onEdited: function (value) { wiz.query = value; }
                        }
                        Line {}
                        ListView {
                            id: partsList
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds
                            ScrollIndicator.vertical: ScrollIndicator {}
                            model: {
                                var q = wiz.query.toLowerCase();
                                var all = catalog.parts;
                                if (!q)
                                    return all;
                                return all.filter(function (p) {
                                    return p.description.toLowerCase().indexOf(q) >= 0 || p.part_number.toLowerCase().indexOf(q) >= 0;
                                });
                            }
                            delegate: Item {
                                id: partRow
                                required property var modelData
                                required property int index
                                readonly property int qty: wiz.qtyOf(modelData.id)
                                width: partsList.width
                                height: 72
                                Rectangle {
                                    anchors.fill: parent
                                    anchors.leftMargin: 8
                                    anchors.rightMargin: 8
                                    anchors.topMargin: 3
                                    anchors.bottomMargin: 3
                                    radius: 8
                                    color: partRow.qty > 0 ? Theme.color.accentSoft : "transparent"
                                }
                                RowDivider { visible: partRow.index < partsList.count - 1 }
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 20
                                    anchors.rightMargin: 20
                                    anchors.topMargin: 10
                                    anchors.bottomMargin: 10
                                    spacing: 16
                                    PartImage {
                                        Layout.preferredHeight: 52
                                        Layout.preferredWidth: 130
                                        classNumber: Number(partRow.modelData.id)
                                    }
                                    PartText { Layout.fillWidth: true; part_number: partRow.modelData.part_number; description: partRow.modelData.description }
                                    // Stepper or add
                                    RowLayout {
                                        visible: partRow.qty > 0
                                        spacing: 8
                                        StepBtn { text: "−"; onClicked: wiz.setQty(partRow.modelData.id, partRow.qty - 1) }
                                        Text {
                                            text: partRow.qty
                                            Layout.minimumWidth: 40
                                            horizontalAlignment: Text.AlignHCenter
                                            color: Theme.color.text
                                            font.family: Theme.font.sans
                                            font.pixelSize: Theme.size.lg
                                            font.weight: Font.Bold
                                        }
                                        StepBtn { accent: true; text: "+"; onClicked: wiz.setQty(partRow.modelData.id, partRow.qty + 1) }
                                    }
                                    AppButton {
                                        visible: partRow.qty === 0
                                        kind: "secondary"
                                        icon: "plus"
                                        text: "Add"
                                        onClicked: wiz.setQty(partRow.modelData.id, 1)
                                    }
                                }
                            }
                        }
                    }
                }

                // Selected summary
                Card {
                    Layout.preferredWidth: 400
                    Layout.fillHeight: true
                    padding: 0
                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 0
                        ColumnLayout {
                            Layout.fillWidth: true
                            Layout.margins: 20
                            spacing: 4
                            Text { text: "Bag contents"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold }
                            Text { text: wiz.typeCount + (wiz.typeCount === 1 ? " type · " : " types · ") + wiz.total + " pcs"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base }
                        }
                        Line {}
                        Text {
                            visible: wiz.typeCount === 0
                            Layout.fillWidth: true
                            Layout.margins: 24
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.WordWrap
                            text: "No parts selected yet."
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.base
                        }
                        ListView {
                            id: chosenList
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            boundsBehavior: Flickable.StopAtBounds
                            ScrollIndicator.vertical: ScrollIndicator {}
                            visible: wiz.typeCount > 0
                            model: wiz.selectedList()
                            delegate: Item {
                                id: chosenRow
                                required property var modelData
                                required property int index
                                readonly property var part: catalog.revision >= 0 ? catalog.getPart(Number(modelData.id)) : ({})
                                width: chosenList.width
                                height: 64
                                RowDivider { visible: chosenRow.index < chosenList.count - 1 }
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 20
                                    anchors.rightMargin: 12
                                    spacing: 10
                                    PartText { Layout.fillWidth: true; part_number: chosenRow.part.part_number || ""; description: chosenRow.part.description || ""; small: true }
                                    Text { text: chosenRow.modelData.qty + " pcs"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                                    Rectangle {
                                        width: 44; height: 44; radius: 8
                                        color: rm.pressed ? Theme.color.nokSoft : "transparent"
                                        AppIcon { anchors.centerIn: parent; name: "x"; size: 22; color: Theme.color.nok }
                                        MouseArea { id: rm; anchors.fill: parent; onClicked: wiz.setQty(chosenRow.modelData.id, 0) }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Step 2: confirm
        KeyboardScrollView {
            contentWidth: availableWidth
            ColumnLayout {
                width: 860
                x: Math.max(0, (content.width - width) / 2)
                spacing: 16
                Item { implicitHeight: 8 }
                Text { text: "Review bag"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.xl; font.weight: Font.Bold }
                Text {
                    visible: wiz.saveError !== ""
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: wiz.saveError
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                }

                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: bagInfo.implicitHeight + 2 * padding
                    RowLayout {
                        id: bagInfo
                        anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "P" + (wiz.pNumberText || "-") + " · Article no. " + (wiz.articleNumberText || "-"); color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }
                            Text { Layout.fillWidth: true; wrapMode: Text.WrapAtWordBoundaryOrAnywhere; text: wiz.bagDesc.trim() || "No description"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.lg; font.weight: Font.Bold }
                        }
                        AppButton { kind: "secondary"; icon: "edit"; text: "Edit"; Layout.alignment: Qt.AlignTop; onClicked: wiz.step = 0 }
                    }
                }

                Card {
                    Layout.fillWidth: true
                    padding: 0
                    Layout.preferredHeight: confirmCol.implicitHeight + 8
                    ColumnLayout {
                        id: confirmCol
                        width: parent.width
                        spacing: 0
                        RowLayout {
                            Layout.fillWidth: true
                            Layout.leftMargin: 20
                            Layout.rightMargin: 20
                            Layout.preferredHeight: 68
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 0
                                Text { text: "Contents"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold }
                                Text { text: wiz.typeCount + (wiz.typeCount === 1 ? " type · " : " types · ") + wiz.total + " pcs"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base }
                            }
                            Item { Layout.fillWidth: true }
                            AppButton { kind: "secondary"; icon: "edit"; text: "Edit"; onClicked: wiz.step = 1 }
                        }
                        Line {}
                        Text {
                            visible: wiz.typeCount === 0
                            Layout.fillWidth: true
                            Layout.margins: 24
                            horizontalAlignment: Text.AlignHCenter
                            text: "No parts assigned"
                            color: Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.base
                        }
                        Repeater {
                            model: wiz.selectedList()
                            delegate: Item {
                                id: confirmRow
                                required property var modelData
                                required property int index
                                readonly property var part: catalog.revision >= 0 ? catalog.getPart(Number(modelData.id)) : ({})
                                Layout.fillWidth: true
                                implicitHeight: 76
                                RowDivider { visible: confirmRow.index < wiz.typeCount - 1 }
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 20
                                    anchors.rightMargin: 24
                                    anchors.topMargin: 10
                                    anchors.bottomMargin: 10
                                    spacing: 16
                                    PartImage {
                                        Layout.preferredHeight: 56
                                        Layout.preferredWidth: 140
                                        classNumber: Number(confirmRow.modelData.id)
                                    }
                                    PartText { Layout.fillWidth: true; part_number: confirmRow.part.part_number || ""; description: confirmRow.part.description || "" }
                                    Text { text: confirmRow.modelData.qty + " pcs"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                                }
                            }
                        }
                    }
                }
                Item { implicitHeight: 8 }
            }
        }
    }

    // Description over part number, both black (lists in this wizard).
    component PartText: ColumnLayout {
        property string part_number: ""
        property string description: ""
        property bool small: false
        spacing: 2
        Text { visible: parent.description !== ""; Layout.fillWidth: true; elide: Text.ElideRight; text: parent.description; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: parent.small ? Theme.size.sm : Theme.size.base; font.weight: Font.DemiBold }
        Text { Layout.fillWidth: true; elide: Text.ElideRight; text: parent.part_number; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm }
    }
    // Thin line between list rows, inset from the card's edges.
    component RowDivider: Rectangle {
        anchors.bottom: parent.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.leftMargin: 20
        anchors.rightMargin: 20
        height: 1
        color: Theme.color.divider
    }
    // Full-width line inside a ColumnLayout.
    component Line: Rectangle {
        Layout.fillWidth: true
        Layout.leftMargin: 20
        Layout.rightMargin: 20
        implicitHeight: 1
        color: Theme.color.divider
    }

    // Small square stepper button (− / +).
    component StepBtn: AppButton {
        property bool accent: false
        implicitWidth: 48
        implicitHeight: 48
        width: 48
        height: 48
        kind: accent ? "primary" : "secondary"
        textPixelSize: 24
        Accessible.name: text === "+" ? "Increase quantity" : "Decrease quantity"
    }
}
