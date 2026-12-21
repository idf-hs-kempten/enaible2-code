// Copyright (C) 2016 The Qt Company Ltd.
// SPDX-License-Identifier: LicenseRef-Qt-Commercial OR GPL-3.0-only
// Based on Qt's layouts/fallback/numbers.qml. Modified for enaible2 in October and November
// 2026: number pad only, decimal key only where the field takes decimals.

import QtQuick
import QtQuick.Layouts
import QtQuick.VirtualKeyboard
import QtQuick.VirtualKeyboard.Components
import QtQuick.VirtualKeyboard.Plugins

KeyboardLayout {
    objectName: "numericKeyboardLayout"
    inputMethod: PlainInputMethod {}
    inputMode: InputEngine.InputMode.Numeric
    readonly property bool decimals: !(InputContext.inputMethodHints & Qt.ImhDigitsOnly)

    KeyboardRow {
        Layout.fillWidth: false
        Layout.fillHeight: true
        Layout.alignment: Qt.AlignHCenter

        KeyboardColumn {
            Layout.fillWidth: false
            Layout.fillHeight: true
            Layout.preferredWidth: parent.height * 0.75
            KeyboardRow {
                NumberKey { key: Qt.Key_7; text: "7" }
                NumberKey { key: Qt.Key_8; text: "8" }
                NumberKey { key: Qt.Key_9; text: "9" }
            }
            KeyboardRow {
                NumberKey { key: Qt.Key_4; text: "4" }
                NumberKey { key: Qt.Key_5; text: "5" }
                NumberKey { key: Qt.Key_6; text: "6" }
            }
            KeyboardRow {
                NumberKey { key: Qt.Key_1; text: "1" }
                NumberKey { key: Qt.Key_2; text: "2" }
                NumberKey { key: Qt.Key_3; text: "3" }
            }
            KeyboardRow {
                NumberKey { key: Qt.Key_0; text: "0"; weight: decimals ? 2 : 3 }
                NumberKey { key: Qt.Key_Period; text: "."; visible: decimals }
            }
        }
        KeyboardColumn {
            Layout.fillWidth: false
            Layout.fillHeight: true
            Layout.preferredWidth: parent.height * 0.25
            KeyboardRow {
                Layout.preferredHeight: parent.height * 0.25
                BackspaceKey {}
            }
            KeyboardRow {
                Layout.preferredHeight: parent.height * 0.25
                HideKeyboardKey {}
            }
            KeyboardRow {
                Layout.preferredHeight: parent.height * 0.5
                EnterKey {}
            }
        }
    }
}
