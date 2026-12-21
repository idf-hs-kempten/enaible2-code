import QtQuick

// Thumbnail of a part: a stored teaching image (fixed-scale cut-out from the workstation,
// `partImages.listThumb`) or, without one, a neutral image icon, never a fake picture.
Rectangle {
    id: root
    property int classNumber: -1
    property string source: ""          // explicit image; else the part's list thumbnail
    property string label: ""
    readonly property string shown: source !== "" ? source
        : (classNumber >= 0 && typeof partImages !== "undefined" && partImages.thumbsRevision >= 0
           ? partImages.listThumb(classNumber) : "")

    radius: 8
    color: Theme.color.surface
    border.width: 1
    border.color: Theme.color.divider
    clip: true

    Image {
        id: img
        anchors.fill: parent
        anchors.margins: 1
        visible: root.shown !== "" && status === Image.Ready
        source: root.shown
        fillMode: Image.PreserveAspectCrop
        asynchronous: true
        cache: true
        sourceSize.width: 2 * width
        sourceSize.height: 2 * height
    }
    AppIcon {
        anchors.centerIn: parent
        visible: !img.visible
        name: "image"
        size: Math.max(16, Math.min(root.width, root.height) * 0.4)
        color: Theme.color.textMuted
    }
    Rectangle {
        visible: root.label !== ""
        anchors.left: parent.left
        anchors.bottom: parent.bottom
        anchors.margins: 6
        radius: 6
        color: "#000000"
        width: labelText.implicitWidth + 12
        height: labelText.implicitHeight + 4
        Text {
            id: labelText
            anchors.centerIn: parent
            text: root.label
            color: "white"
            font.family: Theme.font.mono
            font.pixelSize: Theme.size.xs
            font.weight: Font.DemiBold
        }
    }
}
