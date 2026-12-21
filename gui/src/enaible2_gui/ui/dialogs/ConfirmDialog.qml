import QtQuick
import QtQuick.Layouts
import Bps

// Generic confirmation (delete, activate, rollback). openWith(title, text, action, danger).
AppModal {
    id: dlg
    width: 520
    property string text: ""
    property string confirmText: "Confirm"
    property bool danger: true
    property var action: null
    dangerHeader: danger
    signal confirmed

    function openWith(title, text, confirmText, danger, action) {
        dlg.title = title;
        dlg.text = text;
        dlg.confirmText = confirmText || "Confirm";
        dlg.danger = danger === undefined ? true : danger;
        dlg.action = action || null;
        open();
    }

    Text {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: dlg.text
        color: Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.base
    }

    footer: [
        Item { Layout.fillWidth: true },
        AppButton { kind: "secondary"; size: "lg"; text: "Cancel"; onClicked: dlg.close() },
        AppButton {
            kind: dlg.danger ? "dangerSolid" : "primary"
            size: "lg"
            text: dlg.confirmText
            onClicked: {
                var a = dlg.action;
                dlg.close();
                if (a) a();
                dlg.confirmed();
            }
        }
    ]
}
