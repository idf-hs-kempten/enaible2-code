import QtQuick
import QtQuick.Controls.Basic

// Reserve only this form's obscured area and reveal its actual focused field.
ScrollView {
    id: view
    readonly property var hostWindow: ApplicationWindow.window
    readonly property real keyboardInset: hostWindow && hostWindow.keyboardInset !== undefined
        ? hostWindow.keyboardInset : 0
    property bool avoidKeyboard: true
    clip: true
    contentWidth: availableWidth
    // The keyboard reserve must not enlarge a StackLayout child's size hint.
    implicitHeight: implicitContentHeight + topPadding
    bottomPadding: avoidKeyboard && keyboardInset > 0
        ? Math.min(height, Math.max(0, mapToItem(null, 0, height).y
            - (hostWindow.height - keyboardInset))) : 0

    function revealInput() {
        if (!visible || !hostWindow || keyboardInset <= 0)
            return;
        var field = hostWindow.activeFocusItem;
        var flick = contentItem;
        if (!field || typeof field.text !== "string" || !flick || !flick.contentItem)
            return;
        var ancestor = field;
        while (ancestor && ancestor !== flick.contentItem)
            ancestor = ancestor.parent;
        if (!ancestor || flick.dragging || flick.flicking)
            return;
        var rect = Qt.rect(0, 0, field.width, field.height);
        if (field.height > flick.height - 32 && field.cursorRectangle !== undefined)
            rect = field.cursorRectangle;
        var top = field.mapToItem(flick.contentItem, rect.x, rect.y).y - 16;
        var bottom = top + rect.height + 32;
        var target = flick.contentY;
        if (bottom > target + flick.height)
            target = bottom - flick.height;
        if (top < target)
            target = top;
        target = Math.max(0, Math.min(target, Math.max(0, flick.contentHeight - flick.height)));
        if (Math.abs(target - flick.contentY) > 1) {
            scrollAnimation.stop();
            scrollAnimation.to = target;
            scrollAnimation.start();
        }
    }

    onAvailableHeightChanged: revealTimer.restart()
    onContentHeightChanged: revealTimer.restart()
    onVisibleChanged: revealTimer.restart()
    onKeyboardInsetChanged: revealTimer.restart()
    property Timer revealTimer: Timer {
        interval: 30
        onTriggered: view.revealInput()
    }
    property NumberAnimation scrollAnimation: NumberAnimation {
        target: view.contentItem
        property: "contentY"
        duration: 180
        easing.type: Easing.OutCubic
    }
    property Connections focusConnection: Connections {
        target: view.hostWindow
        function onActiveFocusItemChanged() { view.revealTimer.restart(); }
    }
    property Connections cursorConnection: Connections {
        target: Qt.inputMethod
        function onCursorRectangleChanged() { view.revealTimer.restart(); }
    }
    property Connections dragConnection: Connections {
        target: view.contentItem
        ignoreUnknownSignals: true
        function onDraggingChanged() {
            if (view.contentItem.dragging)
                view.scrollAnimation.stop();
        }
    }
}
