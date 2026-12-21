import QtQuick
import QtQuick.Layouts

// (i) next to a heading: opens a dialog with an explanation that does not need to stay on
// the page. Same size everywhere (56 px, icon 32 px).
//
//   InfoButton { title: "…"; infoText: "<b>Term:</b> paragraph.\n\nParagraph." }  (StyledText)
AppButton {
    id: root
    property string title: ""
    property string infoText: ""
    readonly property string dialogName: objectName ? objectName + "Dialog" : ""
    Accessible.name: title || "Information"

    kind: "ghost"
    size: "lg"
    icon: "info"
    iconPixelSize: 32
    onClicked: dlg.open()

    AppModal {
        id: dlg
        objectName: root.dialogName
        width: 600
        title: root.title
        Text {
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            textFormat: Text.StyledText
            text: root.infoText.replace(/\n/g, "<br>")
            color: Theme.color.text
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.base
            lineHeight: 1.15
        }
        footer: [
            Item { Layout.fillWidth: true },
            AppButton { kind: "primary"; size: "lg"; text: "OK"; onClicked: dlg.close() }
        ]
    }
}
