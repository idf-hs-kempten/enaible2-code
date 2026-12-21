import QtQuick

// White rounded surface with a hairline border. Children are laid out inside the
// padded content area (default property), so `Card { ColumnLayout { anchors.fill: parent } }`
// works as expected.
Rectangle {
    id: root
    default property alias content: container.data
    property int padding: 20
    property bool interactive: false
    signal clicked

    color: Theme.color.surface
    border.width: 2
    border.color: Theme.color.border
    radius: Theme.radius.lg

    Item {
        id: container
        anchors.fill: parent
        anchors.margins: root.padding
    }

    // On top so an interactive card captures taps; disabled (and thus transparent to
    // events) when the card is not interactive, letting child controls work normally.
    MouseArea {
        anchors.fill: parent
        enabled: root.interactive
        onClicked: root.clicked()
    }
}
