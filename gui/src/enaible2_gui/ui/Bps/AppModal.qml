import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// Centered modal dialog matching the design: header (title/subtitle + close), a padded
// body (default children, stacked) and an optional footer button row.
//
//   AppModal {
//       title: "…"
//       Field { ... }                       // body children
//       footer: [ AppButton{}, AppButton{} ]
//   }
Popup {
    id: root
    property string title: ""
    property string subtitle: ""
    property bool dangerHeader: false
    property bool closeOnOutside: true
    property bool prominentClose: false
    property bool fixedHeight: false
    property real preferredHeight: 0
    property int bodyVerticalPadding: 24
    property int bodySpacing: 12
    readonly property var hostWindow: ApplicationWindow.window
    readonly property real usableHeight: parent ? Math.max(1, parent.height - (hostWindow && hostWindow.keyboardInset !== undefined ? hostWindow.keyboardInset : 0) - 24) : implicitHeight
    property int cornerRadius: Theme.radius.xl
    default property alias content: bodyCol.data
    property alias footer: footerRow.data

    modal: true
    focus: true
    popupType: Popup.Item
    dim: true
    closePolicy: Popup.CloseOnEscape | (root.closeOnOutside ? Popup.CloseOnPressOutside : Popup.NoAutoClose)
    parent: Overlay.overlay
    x: parent ? Math.round((parent.width - width) / 2) : 0
    y: parent ? Math.max(12, Math.round((usableHeight + 24 - height) / 2)) : 0
    implicitHeight: dialogColumn.implicitHeight
    height: Math.min(preferredHeight > 0 ? preferredHeight : implicitHeight, usableHeight)
    padding: 0
    width: 520

    Overlay.modal: Rectangle {
        color: Theme.color.scrim
    }

    background: Rectangle {
        color: Theme.color.surface
        radius: root.cornerRadius
        border.width: 1
        border.color: Theme.color.border
    }

    contentItem: KeyboardScrollView {
        id: dialogScroll
        avoidKeyboard: false
        contentHeight: dialogColumn.height

        ColumnLayout {
            id: dialogColumn
            width: dialogScroll.availableWidth
            height: Math.max(implicitHeight, dialogScroll.availableHeight)
            spacing: 0

            // Header
            Rectangle {
                Layout.fillWidth: true
                color: root.dangerHeader ? Theme.color.nokSoft : Theme.color.surface
                radius: root.cornerRadius
                implicitHeight: headerRow.implicitHeight + 40

                Rectangle {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    height: root.cornerRadius
                    color: parent.color
                }

                RowLayout {
                    id: headerRow
                    anchors.fill: parent
                    anchors.margins: 20
                    anchors.leftMargin: 24
                    anchors.rightMargin: 20
                    spacing: 12

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Text {
                            text: root.title
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            color: root.dangerHeader ? Theme.color.nok : Theme.color.text
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.lg
                            font.weight: Font.DemiBold
                        }
                        Text {
                            visible: root.subtitle !== ""
                            text: root.subtitle
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            color: Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.sm
                        }
                    }

                    AppButton {
                        Layout.preferredWidth: root.prominentClose ? 56 : 48
                        Layout.preferredHeight: root.prominentClose ? 56 : 48
                        kind: root.prominentClose ? "danger" : "ghost"
                        icon: "x"
                        iconPixelSize: root.prominentClose ? 28 : 24
                        Accessible.name: "Close dialog"
                        Layout.alignment: Qt.AlignTop
                        onClicked: root.close()
                    }
                }

                Rectangle {
                    anchors.bottom: parent.bottom
                    width: parent.width
                    height: 1
                    color: Theme.color.divider
                }
            }

            // Body
            ColumnLayout {
                id: bodyCol
                visible: children.length > 0
                Layout.fillWidth: true
                Layout.fillHeight: root.fixedHeight
                Layout.margins: 24
                Layout.topMargin: root.bodyVerticalPadding
                Layout.bottomMargin: root.bodyVerticalPadding
                spacing: root.bodySpacing
            }

            // Footer
            Rectangle {
                Layout.fillWidth: true
                visible: footerRow.children.length > 0
                color: Theme.color.surfaceAlt
                radius: root.cornerRadius
                implicitHeight: visible ? footerRow.implicitHeight + 32 : 0

                Rectangle {
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    height: root.cornerRadius
                    color: parent.color
                }

                Rectangle {
                    anchors.top: parent.top
                    width: parent.width
                    height: 1
                    color: Theme.color.divider
                }
                RowLayout {
                    id: footerRow
                    anchors.fill: parent
                    anchors.margins: 16
                    anchors.leftMargin: 24
                    anchors.rightMargin: 24
                    spacing: 12
                }
            }
        }
    }
}
