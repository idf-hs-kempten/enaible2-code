import QtQuick
import QtQuick.Layouts

// Labelled form field: caption (+ optional required marker), the input slot, and an
// optional hint below. Place the input as the child; it fills the field width.
ColumnLayout {
    id: root
    property string label: ""
    property string hint: ""
    property bool required: false
    default property alias fieldData: slot.data

    spacing: 6

    RowLayout {
        spacing: 2
        Layout.fillWidth: true
        Text {
            text: root.label
            visible: root.label !== ""
            color: Theme.color.text
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.sm
            font.weight: Font.DemiBold
        }
        Text {
            visible: root.required
            text: "*"
            color: Theme.color.nok
            font.pixelSize: Theme.size.sm
            font.weight: Font.DemiBold
        }
    }

    Item {
        id: slot
        Layout.fillWidth: true
        implicitHeight: childrenRect.height
    }

    Text {
        visible: root.hint !== ""
        text: root.hint
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        color: Theme.color.textMuted
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }
}
