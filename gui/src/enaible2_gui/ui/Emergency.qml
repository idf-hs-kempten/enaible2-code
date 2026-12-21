import QtQuick
import QtQuick.Controls.Basic

// Emergency screen: the UI could not start. Independent of the Bps components
// so it still loads when they are the cause. The traffic light shows orange.
ApplicationWindow {
    id: window
    visible: true
    title: "Bag inspection – fault"
    color: "#fff7ed"
    width: 1366
    height: 768
    visibility: Window.FullScreen

    Column {
        anchors.centerIn: parent
        width: parent.width - 160
        spacing: 28

        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: "FAULT"
            color: "#c2410c"
            font.pixelSize: 64
            font.bold: true
        }
        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            text: "The inspection station cannot start. Please call a technician."
            color: "#1f2937"
            font.pixelSize: 30
        }
        Text {
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            maximumLineCount: 6
            elide: Text.ElideRight
            text: typeof emergency !== "undefined" ? emergency.detail : ""
            color: "#4b5563"
            font.family: "monospace"
            font.pixelSize: 15
        }
        Button {
            anchors.horizontalCenter: parent.horizontalCenter
            text: "Retry"
            font.pixelSize: 24
            padding: 18
            onClicked: if (typeof emergency !== "undefined") emergency.retry()
        }
    }
}
