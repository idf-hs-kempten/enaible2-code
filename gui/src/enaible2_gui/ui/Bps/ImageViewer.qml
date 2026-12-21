import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts

// Full-screen image viewer: tap a thumbnail to check the mask closely. Double tap or
// pinch zooms, arrows step through the set. Optional delete action (one image only).
// Only `source` is shown, never a stand-in: until it is there (and decoded) the image
// before stays, or black with a busy sign right after opening (no flicker).
// `previewFailed` on an image: it could not be loaded.
//
//   ImageViewer { id: viewer; canDelete: true; onDeleteRequested: function (i, img) { … } }
//   viewer.openAt([{ source: "file://…", label: "Image 3", detail: "1 detected" }], 0)
Popup {
    id: root
    property var images: []
    property int index: 0
    property bool canDelete: false
    property string deleteText: "Delete image"
    property real zoom: 1.0
    readonly property var current: images.length > 0 && index >= 0 && index < images.length ? images[index] : ({})
    signal deleteRequested(int index, var image)
    signal showing(int index)   // the image now on screen (load its full version)

    // Two layers: the one on screen (`frontA` → picA) and the one loading behind it.
    property bool frontA: true
    property bool frontValid: false     // false right after opening: nothing of this set yet
    property bool loadError: false
    readonly property string wanted: opened ? (current.source || "") : ""
    readonly property Image front: frontA ? picA : picB
    readonly property Image back: frontA ? picB : picA
    readonly property bool failed: !!current.previewFailed || loadError
    readonly property bool ready: opened && !failed && frontValid && front.status === Image.Ready
        && wanted !== "" && front.source.toString() === wanted
    readonly property bool busy: opened && !failed && !ready

    function openAt(list, i) {
        images = list || [];
        index = Math.max(0, Math.min(i, images.length - 1));
        zoom = 1.0;
        frontValid = false;
        open();
    }
    // Keeps a binding on `images` (lists that fill in while the viewer is open).
    function openIndex(i) {
        index = Math.max(0, Math.min(i, images.length - 1));
        zoom = 1.0;
        frontValid = false;
        open();
    }
    function load(src) {
        loadError = false;
        if (src === "")
            return;
        if (front.source.toString() === src && front.status === Image.Ready)
            frontValid = true;          // opened again on the same image
        else if (back.source.toString() === src && back.status === Image.Ready)
            swap();
        else
            back.source = src;
    }
    function swap() {
        frontA = !frontA;
        frontValid = true;
    }
    function settled(pic) {
        if (wanted === "" || pic.source.toString() !== wanted)
            return;
        if (pic.status === Image.Ready) {
            if (pic === front)
                frontValid = true;
            else
                swap();
        } else if (pic.status === Image.Error) {
            loadError = true;
        }
    }
    onWantedChanged: load(wanted)
    function step(delta) {
        if (images.length === 0)
            return;
        index = (index + delta + images.length) % images.length;
        zoom = 1.0;
    }
    function setZoom(z, cx, cy) {
        var old = zoom;
        zoom = Math.max(1.0, Math.min(5.0, z));
        // Keep the point under the finger in place.
        var px = flick.contentX + cx, py = flick.contentY + cy;
        flick.contentX = Math.max(0, px * zoom / old - cx);
        flick.contentY = Math.max(0, py * zoom / old - cy);
        flick.returnToBounds();
    }

    parent: Overlay.overlay
    x: 0
    y: 0
    width: parent ? parent.width : 1366
    height: parent ? parent.height : 768
    modal: true
    focus: true
    dim: false
    padding: 0
    closePolicy: Popup.CloseOnEscape
    popupType: Popup.Item
    onImagesChanged: {
        if (opened && images.length === 0)
            close();
        else if (index >= images.length)
            index = images.length - 1;
    }
    onIndexChanged: if (opened) showing(index)
    onOpened: showing(index)

    background: Rectangle { color: Theme.color.cameraPanel }

    contentItem: Item {
        Flickable {
            id: flick
            anchors.fill: parent
            anchors.topMargin: 88
            anchors.bottomMargin: 16
            clip: true
            contentWidth: width * root.zoom
            contentHeight: height * root.zoom
            interactive: root.zoom > 1.0
            boundsBehavior: Flickable.StopAtBounds

            Image {
                id: picA
                objectName: root.frontA ? "viewerImage" : "viewerImageBack"
                width: flick.contentWidth
                height: flick.contentHeight
                fillMode: Image.PreserveAspectFit
                asynchronous: true
                cache: false
                visible: root.frontA && root.frontValid && !root.failed
                opacity: root.busy ? 0.3 : 1
                onStatusChanged: root.settled(picA)
            }
            Image {
                id: picB
                objectName: root.frontA ? "viewerImageBack" : "viewerImage"
                width: flick.contentWidth
                height: flick.contentHeight
                fillMode: Image.PreserveAspectFit
                asynchronous: true
                cache: false
                visible: !root.frontA && root.frontValid && !root.failed
                opacity: root.busy ? 0.3 : 1
                onStatusChanged: root.settled(picB)
            }

            PinchArea {
                anchors.fill: parent
                property real startZoom: 1.0
                onPinchStarted: startZoom = root.zoom
                onPinchUpdated: function (pinch) {
                    root.setZoom(startZoom * pinch.scale, pinch.center.x - flick.contentX, pinch.center.y - flick.contentY);
                }
                MouseArea {
                    anchors.fill: parent
                    onDoubleClicked: function (mouse) {
                        var cx = mouse.x - flick.contentX, cy = mouse.y - flick.contentY;
                        if (root.zoom > 1.0) {
                            root.zoom = 1.0;
                            flick.contentX = 0;
                            flick.contentY = 0;
                        } else {
                            root.setZoom(2.5, cx, cy);
                        }
                    }
                }
            }
        }

        BusyIndicator {
            objectName: "viewerBusy"
            anchors.centerIn: flick
            running: root.busy
        }
        Text {
            anchors.horizontalCenter: flick.horizontalCenter
            y: flick.y + flick.height / 2 + 40
            width: Math.min(flick.width - 180, 700)
            horizontalAlignment: Text.AlignHCenter
            wrapMode: Text.WordWrap
            visible: root.busy
            text: "Loading image …" + (root.frontValid ? "\nThe previous image is dimmed." : "")
            color: "white"
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.md
        }
        Text {
            objectName: "viewerFailed"
            anchors.centerIn: flick
            visible: root.opened && root.failed
            text: "Image not available"
            color: "white"
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.lg
            font.weight: Font.Bold
        }

        // Top bar: label, zoom hint, actions, close
        Rectangle {
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            height: 80
            color: "#000000"
            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 20
                anchors.rightMargin: 16
                spacing: 16
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    Text {
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                        text: (root.current.label || "") + (root.images.length > 1 ? "  ·  " + (root.index + 1) + " / " + root.images.length : "")
                        color: "white"
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.lg
                        font.weight: Font.Bold
                    }
                    Text {
                        Layout.fillWidth: true
                        elide: Text.ElideRight
                        text: (root.current.detail ? root.current.detail + "  ·  " : "") + "Double-tap or pinch to zoom"
                        color: "white"
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.sm
                    }
                }
                AppButton {
                    objectName: "viewerDelete"
                    visible: root.canDelete
                    enabled: root.ready
                    kind: "dangerSolid"
                    icon: "trash"
                    text: root.deleteText
                    onClicked: if (root.ready && root.canDelete) root.deleteRequested(root.index, root.current)
                }
                AppButton {
                    objectName: "viewerClose"
                    kind: "secondary"
                    icon: "x"
                    text: "Close"
                    onClicked: root.close()
                }
            }
        }

        // Previous / next
        Repeater {
            model: root.images.length > 1 ? [-1, 1] : []
            delegate: Rectangle {
                required property int modelData
                anchors.verticalCenter: flick.verticalCenter
                anchors.left: modelData < 0 ? parent.left : undefined
                anchors.right: modelData > 0 ? parent.right : undefined
                anchors.margins: 16
                width: 72
                height: 120
                radius: 16
                color: arrowMouse.pressed ? "#FFFFFF" : Qt.rgba(1, 1, 1, 0.85)
                border.width: 2
                border.color: "#000000"
                AppIcon {
                    anchors.centerIn: parent
                    name: parent.modelData < 0 ? "chevronLeft" : "chevronRight"
                    size: 40
                    color: "#000000"
                }
                MouseArea {
                    id: arrowMouse
                    anchors.fill: parent
                    onClicked: root.step(parent.modelData)
                }
            }
        }
    }
}
