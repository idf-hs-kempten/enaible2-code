import QtQuick

// Text field with a leading search icon and a clear button (×) while it has text.
Item {
    id: root
    property alias text: field.text
    property alias inputMethodHints: field.inputMethodHints
    property alias validator: field.validator
    property alias fontSize: field.font.pixelSize
    property string placeholder: "Search…"
    signal edited(string value)
    signal accepted

    width: parent ? parent.width : 240
    implicitHeight: Theme.touch.btn

    AppTextField {
        id: field
        anchors.fill: parent
        leftPadding: 42
        rightPadding: clear.visible ? clear.width + 8 : 14
        placeholder: root.placeholder
        onTextChanged: root.edited(text)
        onAccepted: root.accepted()
    }
    AppIcon {
        name: "search"
        size: 20
        color: Theme.color.textMuted
        anchors.left: parent.left
        anchors.leftMargin: 14
        anchors.verticalCenter: parent.verticalCenter
    }
    // Inside the field's area: the keyboard filter treats a tap here as a tap on the
    // input, so clearing keeps the on-screen keyboard open.
    AppButton {
        id: clear
        objectName: "searchClear"
        visible: field.text !== ""
        anchors.right: parent.right
        anchors.rightMargin: 4
        anchors.verticalCenter: parent.verticalCenter
        width: Math.max(Theme.touch.min, parent.height - 8)
        height: width
        kind: "ghost"
        icon: "x"
        iconPixelSize: 24
        keepKeyboardOpen: true
        Accessible.name: "Clear search"
        onClicked: field.text = ""
    }
}
