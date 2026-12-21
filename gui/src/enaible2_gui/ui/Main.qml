import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps

// Root window. Fixed to the station's native 1366x768; fullscreen on the device,
// a fixed-size window for development. Hosts the StackView router and the on-screen
// keyboard, which slides up when a field is focused (and the keyboard is enabled).
ApplicationWindow {
    id: window
    visible: true
    title: app.title
    color: Theme.color.bg
    font.family: Theme.font.sans

    width: app.screenWidth
    height: app.screenHeight
    minimumWidth: app.fullscreen ? 0 : app.screenWidth
    maximumWidth: app.fullscreen ? 100000 : app.screenWidth
    minimumHeight: app.fullscreen ? 0 : app.screenHeight
    maximumHeight: app.fullscreen ? 100000 : app.screenHeight
    // No window-manager title bar to reveal by swiping down from the top edge.
    flags: app.fullscreen ? Qt.Window | Qt.FramelessWindowHint : Qt.Window
    visibility: app.fullscreen ? Window.FullScreen : Window.Windowed
    // Recover from leaving fullscreen; keyboard maintenance may still minimize
    // or switch apps. The GNOME touch guard blocks shell gestures separately.
    onVisibilityChanged: function(visibility) {
        if (app.fullscreen && (visibility === Window.Windowed || visibility === Window.Maximized)) {
            Qt.callLater(function () {
                if (app.fullscreen && (window.visibility === Window.Windowed || window.visibility === Window.Maximized))
                    window.showFullScreen();
            });
        }
    }
    // BPS_SMOKE: app.py pushes every page once to surface QML errors offscreen.
    function smokeVisit(url, props) {
        rootStack.push(url, props || {});
    }

    // The keyboard's target height, not its animated edge: forms lay out once per
    // show/hide and scroll in parallel to the slide (per-frame relayout of every
    // KeyboardScrollView made the keyboard feel sluggish on the Jetson).
    readonly property real keyboardInset: inputPanel.shown ? inputPanel.height : 0

    // Notices from startup (invalid gui.toml, rebuilt catalog) and from the workstation
    // (NoticeController: versions, touch guard, new model after training, inference
    // warnings) in one window. "OK" acknowledges all shown; a new notice reopens it.
    AppModal {
        id: noticeDialog
        objectName: "noticeDialog"
        readonly property var stationItems: typeof stationNotices !== "undefined" && stationNotices ? stationNotices.items : []
        readonly property var startItems: app.notices.length > 0
            ? [{ key: "", tone: "warn", title: "Notice at startup", text: app.notices.join("\n"), lines: [] }]
            : []
        readonly property var items: startItems.concat(stationItems)
        readonly property bool pending: items.length > 0
        title: items.length === 1 ? items[0].title : "Notices"
        closeOnOutside: false
        width: 680
        onPendingChanged: pending ? open() : close()
        onClosed: if (pending) Qt.callLater(open)
        Component.onCompleted: if (pending) open()

        function acknowledge() {
            const keys = stationItems.map(function (item) { return item.key; });
            if (app.notices.length > 0)
                app.dismissNotices();
            for (let i = 0; i < keys.length; i++)
                stationNotices.dismiss(keys[i]);
        }

        Repeater {
            model: noticeDialog.items
            delegate: Rectangle {
                id: notice
                required property var modelData
                Layout.fillWidth: true
                implicitHeight: noticeColumn.implicitHeight + 24
                radius: Theme.radius.md
                color: modelData.tone === "ok" ? Theme.color.okSoft : Theme.color.warnSoft
                border.color: modelData.tone === "ok" ? Theme.color.ok : Theme.color.warn
                border.width: 2

                Column {
                    id: noticeColumn
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    spacing: 4
                    Text {
                        width: parent.width
                        visible: noticeDialog.items.length > 1
                        wrapMode: Text.WordWrap
                        text: notice.modelData.title
                        color: Theme.color.text
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.base
                        font.weight: Font.Bold
                    }
                    Text {
                        width: parent.width
                        wrapMode: Text.WordWrap
                        text: notice.modelData.text
                              + (notice.modelData.lines.length > 0
                                 ? "\n" + notice.modelData.lines.map(function (w) { return "• " + w; }).join("\n") : "")
                        color: Theme.color.text
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.base
                    }
                }
            }
        }

        footer: [
            AppButton {
                objectName: "noticeDialogConfirm"
                kind: "primary"
                text: "OK"
                onClicked: noticeDialog.acknowledge()
            }
        ]
    }

    StackView {
        id: rootStack
        objectName: "rootStack"
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.bottom: parent.bottom

        // Instant transitions keep a touch HMI feeling responsive (and avoid a blank
        // first frame before a fade completes).
        pushEnter: Transition {}
        pushExit: Transition {}
        popEnter: Transition {}
        popExit: Transition {}

        Component.onCompleted: {
            Router.stack = rootStack;
            rootStack.push(Qt.resolvedUrl(app.startPage));
        }
    }

    // Nobody may take a simulated verdict for a real one: on every page, for as long as the
    // application runs. It fills the bottom page margin, so it covers no control.
    Rectangle {
        objectName: "simulationBanner"
        visible: typeof app !== "undefined" && (app.simulation || "") !== ""
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        z: 50
        height: 16
        color: Theme.color.warn
        Text {
            anchors.centerIn: parent
            text: typeof app !== "undefined" ? app.simulation || "" : ""
            color: "white"
            font.family: Theme.font.sans
            font.pixelSize: 13
            font.weight: Font.Bold
        }
    }

    // "Shutting down …" above everything, or the message that the Jetson did not power off
    // (operation behind it has already resumed).
    Rectangle {
        id: powerScreen
        objectName: "powerOffScreen"
        readonly property bool failed: typeof app !== "undefined" && (app.powerOffError || "") !== ""
        visible: typeof app !== "undefined" && (app.poweringOff === true || failed)
        anchors.fill: parent
        z: 100
        color: failed ? Theme.color.bg : "#111418"
        MouseArea { anchors.fill: parent }  // blocks everything behind it
        ColumnLayout {
            anchors.centerIn: parent
            width: Math.min(parent.width - 80, 900)
            spacing: 22
            AppIcon { Layout.alignment: Qt.AlignHCenter; name: powerScreen.failed ? "alert" : "power"; size: 84; color: powerScreen.failed ? Theme.color.nok : "white" }
            Text {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: powerScreen.failed ? "Shutdown failed" : "Shutting down …"
                color: powerScreen.failed ? Theme.color.nok : "white"
                font.family: Theme.font.sans
                font.pixelSize: 44
                font.weight: Font.Bold
            }
            Text {
                objectName: "powerOffDetail"
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignHCenter
                wrapMode: Text.WordWrap
                text: powerScreen.failed ? app.powerOffError : (typeof app !== "undefined" ? app.powerOffDetail || "" : "")
                color: powerScreen.failed ? Theme.color.text : "white"
                font.family: Theme.font.sans
                font.pixelSize: 24
            }
            AppButton {
                visible: powerScreen.failed
                Layout.alignment: Qt.AlignHCenter
                kind: "primary"
                size: "lg"
                text: "Back to operation"
                onClicked: app.dismissPowerOffError()
            }
        }
    }

    // Forms and dialogs follow the keyboard's animated top edge independently.
    KeyboardDock {
        id: inputPanel
        objectName: "virtualKeyboardDock"
        // A sibling above the popup overlay: only the keyboard's own bounds
        // handle input, without activating the full-window popup event layer.
        parent: Overlay.overlay.parent
        z: Overlay.overlay.z + 1
        anchors.left: parent.left
        anchors.right: parent.right
        keyboardEnabled: keyboard.enabled
    }

}
