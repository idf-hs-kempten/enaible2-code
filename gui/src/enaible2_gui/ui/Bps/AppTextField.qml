import QtQuick
import QtQuick.Controls.Basic

// Single-line text input. Focusing it raises the on-screen keyboard (when enabled).
TextField {
    id: tf
    property string placeholder: ""
    property bool password: false

    width: parent ? parent.width : 240
    implicitHeight: Theme.touch.btn
    leftPadding: 14
    rightPadding: 14
    verticalAlignment: TextInput.AlignVCenter
    placeholderText: placeholder
    placeholderTextColor: Theme.color.textSubtle
    color: Theme.color.text
    font.family: Theme.font.sans
    font.pixelSize: Theme.size.base
    selectByMouse: true
    echoMode: password ? TextInput.Password : TextInput.Normal
    KeyboardInputHandler {}

    background: Rectangle {
        radius: 10
        color: Theme.color.surface
        border.width: 2
        border.color: tf.activeFocus ? Theme.color.accent : Theme.color.borderStrong
        Behavior on border.color {
            ColorAnimation { duration: 120 }
        }
    }
}
