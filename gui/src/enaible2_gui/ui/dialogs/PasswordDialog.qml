import QtQuick
import QtQuick.Layouts
import Bps

// Password gate for the settings area. Emits accepted() on the correct password.
AppModal {
    id: dlg
    title: "Settings locked"
    subtitle: "Enter the password to continue."
    width: 460
    bodyVerticalPadding: 12
    bodySpacing: 4
    signal accepted

    property string error: ""
    property bool checking: false
    property int passwordRequest: -1

    onOpened: {
        dlg.passwordRequest = -1;
        dlg.checking = false;
        pwField.text = "";
        dlg.error = "";
        pwField.forceActiveFocus();
    }

    onClosed: {
        dlg.passwordRequest = -1;
        dlg.checking = false;
        // Popup restores the previous focus after onClosed; dismiss after that.
        Qt.callLater(function () {
            if (!dlg.opened) {
                if (dlg.hostWindow)
                    dlg.hostWindow.contentItem.forceActiveFocus();
                Qt.inputMethod.hide();
            }
        });
    }

    function tryUnlock() {
        if (dlg.checking || !dlg.opened)
            return;
        dlg.error = "";
        dlg.checking = true;
        dlg.passwordRequest = app.checkPasswordAsync(pwField.text);
    }

    Connections {
        target: typeof app !== "undefined" ? app : null
        ignoreUnknownSignals: true
        function onPasswordChecked(request, accepted) {
            if (!dlg.opened || !dlg.checking || request !== dlg.passwordRequest)
                return;
            dlg.checking = false;
            dlg.passwordRequest = -1;
            if (accepted) {
                dlg.close();
                dlg.accepted();
            } else {
                dlg.error = "Wrong password. Please try again.";
                pwField.text = "";
                pwField.forceActiveFocus();
            }
        }
    }

    Field {
        label: "Password"
        required: true
        Layout.fillWidth: true
        AppTextField {
            id: pwField
            objectName: "settingsPasswordInput"
            password: true
            // Keep focus and the keyboard while the submitted value is checked.
            placeholder: "••••••••"
            onAccepted: dlg.tryUnlock()
        }
    }

    Text {
        // Reserve the feedback line so a failed attempt cannot move the dialog.
        text: dlg.error || " "
        wrapMode: Text.WordWrap
        Layout.fillWidth: true
        color: Theme.color.nok
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }

    footer: [
        AppButton {
            objectName: "settingsCancelButton"
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            kind: "secondary"
            text: "Cancel"
            onClicked: dlg.close()
        },
        AppButton {
            objectName: "settingsUnlockButton"
            Layout.fillWidth: true
            Layout.preferredWidth: 1
            keepKeyboardOpen: true
            kind: "primary"
            icon: "lock"
            enabled: !dlg.checking
            text: dlg.checking ? "Checking …" : "Unlock"
            onClicked: dlg.tryUnlock()
        }
    ]
}
