import QtQuick
import QtQuick.Controls.Basic

// Multi-line text input.
TextArea {
    id: ta
    property string placeholder: ""
    property int rows: 3

    width: parent ? parent.width : 240
    implicitHeight: rows * 22 + 28
    padding: 14
    wrapMode: TextArea.Wrap
    placeholderText: placeholder
    placeholderTextColor: Theme.color.textSubtle
    color: Theme.color.text
    font.family: Theme.font.sans
    font.pixelSize: Theme.size.base
    selectByMouse: true
    KeyboardInputHandler {}

    background: Rectangle {
        radius: 10
        color: Theme.color.surface
        border.width: 2
        border.color: ta.activeFocus ? Theme.color.accent : Theme.color.borderStrong
        Behavior on border.color {
            ColorAnimation { duration: 120 }
        }
    }
}
