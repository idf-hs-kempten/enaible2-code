pragma Singleton
import QtQuick

// Lightweight navigation facade over the root StackView.
// Main.qml assigns `stack`; pages call Router.go(Qt.resolvedUrl("Foo.qml"), {props}).
QtObject {
    property var stack: null

    function go(url, props) {
        if (stack)
            stack.push(url, props || {});
    }

    function back() {
        if (stack && stack.depth > 1)
            stack.pop();
    }

    function home() {
        if (stack)
            stack.pop(null);
    }
}
