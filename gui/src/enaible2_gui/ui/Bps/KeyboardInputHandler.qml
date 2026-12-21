import QtQuick

// Passive tap observation preserves text selection and scrolling. The field
// requests its keyboard after Qt has delivered focus and the completed tap.
TapHandler {
    id: handler
    gesturePolicy: TapHandler.DragThreshold

    function requestKeyboard() {
        Qt.callLater(function() {
            if (handler.parent.activeFocus && !handler.parent.readOnly
                    && typeof keyboard !== "undefined")
                keyboard.showFor(handler.parent);
        });
    }

    onTapped: {
        if (!parent.readOnly) {
            parent.forceActiveFocus(Qt.MouseFocusReason);
            requestKeyboard();
        }
    }

    property Connections focusConnection: Connections {
        target: handler.parent
        function onActiveFocusChanged() {
            if (handler.parent.activeFocus)
                handler.requestKeyboard();
        }
    }
}
