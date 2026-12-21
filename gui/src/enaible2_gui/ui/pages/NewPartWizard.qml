import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import Bps
import "../dialogs"

// "Teach new part": the class number is reserved first (internal, never shown), then guided capture with
// automatic shaking (StationConfig.teach), mask previews from the server, confirm or discard every image.
Item {
    id: wiz
    property int step: 0
    property string part_number: ""
    property string partDesc: ""
    property int addPartId: -1            // class number set: add images to this existing part
    readonly property bool adding: addPartId >= 0
    property string error: ""

    Component.onCompleted: {
        if (wiz.adding) {
            wiz.error = capture.beginAdd(wiz.addPartId);
            wiz.step = 2;
        }
    }
    property int liveTick: 0
    readonly property var steps: ["Details", "Guide", "Capture", "Finish"]

    function leave() {
        if (capture.active && (capture.taken > 0 || capture.running)) {
            confirm.openWith("Cancel teach-in?",
                capture.running
                    ? (wiz.adding
                        ? "The running capture stops and the new captures will be deleted. The part's " + capture.existingImages + " existing images are kept."
                        : "The running capture stops and all captures of this teach-in will be deleted on the workstation.")
                : wiz.adding
                    ? "The " + capture.taken + " new captures will be deleted. The part's " + capture.existingImages + " existing images are kept."
                    : "The " + capture.taken + " captures so far will be deleted on the workstation.",
                "Cancel and delete", true, function () { capture.abort(); Router.back(); });
        } else {
            if (capture.active)
                capture.abort();
            Router.back();
        }
    }

    function viewerImages() {
        return capture.placementCaptures.slice().sort(function (a, b) { return a.index - b.index; }).map(function (c) {
            return { id: c.id, source: c.preview, label: "Image " + (c.index + 1),
                     detail: c.detections + " detected · " + (c.confirmed ? "confirmed" : "not confirmed yet") };
        });
    }
    function showLarge(id) {
        var list = viewerImages();
        var at = 0;
        for (var i = 0; i < list.length; i++)
            if (list[i].id === id)
                at = i;
        viewer.openAt(list, at);
    }

    function previous() {
        // During a series Back means leaving (with confirmation), never a step back
        // while the camera and the uploads are still running.
        if (capture.running || wiz.step === (wiz.adding ? 2 : 0))
            wiz.leave();
        else
            wiz.step--;
    }

    function beginCapture() {
        wiz.error = capture.begin(wiz.part_number, wiz.partDesc);
        if (wiz.error === "")
            wiz.step = 1;
    }

    function next() {
        if (wiz.step === 0) {
            var oldNumber = capture.part_number.trim().replace(/\s+/g, " ").toLowerCase();
            var newNumber = wiz.part_number.trim().replace(/\s+/g, " ").toLowerCase();
            if (capture.active && (capture.taken > 0 || capture.running) && oldNumber !== newNumber) {
                confirm.openWith("Change part number?",
                    "The captures so far will be deleted. Teach-in starts over for the new part number.",
                    "Change and delete", true, function () { wiz.beginCapture(); });
            } else {
                wiz.beginCapture();
            }
        } else if (wiz.step === 1) {
            wiz.step = 2;
        } else if (wiz.step === 2) {
            if (capture.allDone && (!wiz.adding || capture.taken > 0))
                wiz.step = 3;
            else if (capture.placementDone && !capture.isLastPlacement)
                capture.nextPlacement();
        } else if (wiz.step === 3) {
            if (capture.finish() >= 0)
                Router.back();
        }
    }

    Timer {
        interval: 250
        repeat: true
        running: wiz.step === 2 && wiz.visible && capture.hardwareReady
        onTriggered: wiz.liveTick++
    }

    // Header
    WizardHeader {
        id: header
        objectName: "partWizardHeader"
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        title: (wiz.adding ? "Add images" : "Teach new part") + (capture.active ? " · " + capture.part_number : "")
        steps: wiz.steps
        current: wiz.step
        firstStep: wiz.adding ? 2 : 0
        showSteps: !wiz.adding
        forwardEnabled: wiz.step === 0 ? catalog.isPartNumberAvailable(wiz.part_number, -1) && !capture.teachLocked
            : wiz.step === 1 ? capture.readyToCapture
            : wiz.step === 2 ? ((capture.allDone && (!wiz.adding || capture.taken > 0))
                || (capture.placementDone && !capture.isLastPlacement))
            : capture.allDone
        onBack: wiz.previous()
        onForward: wiz.next()
    }

    // Locked while training runs, also when training starts in the middle of a teach-in.
    LockNote {
        id: lockNote
        objectName: "teachLockNote"
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.margins: visible ? 12 : 0
        text: capture.lockText || ""
    }

    StackLayout {
        id: content
        anchors.top: lockNote.bottom
        anchors.topMargin: lockNote.visible ? 12 : 0
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        currentIndex: wiz.step

        // Step 0: details
        KeyboardScrollView {
            contentWidth: availableWidth
            ColumnLayout {
                width: 720
                x: Math.max(0, (content.width - width) / 2)
                spacing: 16
                Item { implicitHeight: 16 }
                Text { text: "Create part"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.xl; font.weight: Font.Bold }
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: "The part number must be unique. A description is optional."
                    color: Theme.color.textMuted
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                }
                Field {
                    label: "Part number"; required: true; Layout.fillWidth: true
                    hint: "As on the bill of materials, e.g. \"100-001\"; at most 24 characters."
                    AppTextField { text: wiz.part_number; placeholder: "e.g. 100-001"; maximumLength: 24; onTextChanged: wiz.part_number = text }
                }
                Text {
                    visible: wiz.part_number.trim() !== "" && !catalog.isPartNumberAvailable(wiz.part_number, -1)
                    Layout.fillWidth: true
                    text: "This part number is already in the catalog."
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.sm
                }
                Field {
                    label: "Description (optional)"; Layout.fillWidth: true
                    AppTextField { text: wiz.partDesc; placeholder: "e.g. M3x6 cylinder head screw"; onTextChanged: wiz.partDesc = text }
                }
                Text { visible: wiz.error !== ""; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: wiz.error; color: Theme.color.nok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }
            }
        }

        // Step 1: guide
        KeyboardScrollView {
            id: guideScroll
            contentWidth: availableWidth
            ColumnLayout {
                width: Math.min(900, guideScroll.availableWidth - 40)
                x: Math.max(0, (guideScroll.availableWidth - width) / 2)
                spacing: 16
                Item { implicitHeight: 16 }
                Text { Layout.fillWidth: true; wrapMode: Text.WordWrap; text: "How to teach a part"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.xl; font.weight: Font.Bold }
                GridLayout {
                    Layout.fillWidth: true
                    columns: 2
                    uniformCellWidths: true
                    columnSpacing: 14
                    rowSpacing: 14
                    Repeater {
                        model: [
                            { n: 1, title: "Prepare parts", text: "Pick " + capture.exemplars + " different samples of the same part." },
                            { n: 2, title: "One part per bag", text: "Put each sample into a bag of its own." },
                            { n: 3, title: "Place the bag", text: "Lay the bag flat. For the next placement, flip or turn it." },
                            { n: 4, title: "Capture and review", text: "Start capturing. Review each image and confirm or discard it." }
                        ]
                        delegate: Card {
                            required property var modelData
                            required property int index
                            objectName: "teachGuideCard" + index
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            Layout.fillHeight: true
                            Layout.preferredHeight: guideCardContent.implicitHeight + 2 * padding
                            padding: 18
                            ColumnLayout {
                                id: guideCardContent
                                anchors.top: parent.top
                                anchors.left: parent.left
                                anchors.right: parent.right
                                spacing: 8
                                Rectangle {
                                    width: 36; height: 36; radius: 18; color: Theme.color.accent
                                    Text { anchors.centerIn: parent; text: modelData.n; color: "white"; font.pixelSize: Theme.size.md; font.weight: Font.Bold }
                                }
                                Text { Layout.fillWidth: true; wrapMode: Text.WordWrap; text: modelData.title; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.md; font.weight: Font.Bold }
                                Text { Layout.fillWidth: true; wrapMode: Text.WordWrap; text: modelData.text; color: Theme.color.textMuted; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm }
                            }
                        }
                    }
                }
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: capture.placements + " placements per sample · " + capture.imagesPerPlacement
                        + " images per placement · " + capture.imagesTotal + " images in total"
                    color: Theme.color.textMuted
                    font.family: Theme.font.mono
                    font.pixelSize: Theme.size.sm
                }
                Text {
                    visible: capture.error !== "" || wiz.error !== ""
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: wiz.error !== "" ? wiz.error : capture.error
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                    font.weight: Font.DemiBold
                }
            }
        }

        // Step 2: capture
        // After each series every image is reviewed large with its mask and confirmed or
        // discarded; only confirmed images count.
        Item {
            id: shoot
            readonly property bool reviewing: capture.reviewing
            readonly property var shown: reviewing ? capture.reviewItem : (!capture.running && !!capture.last.preview ? capture.last : ({}))
            readonly property bool previewReady: !!shown.preview && shownImage.status === Image.Ready
                && shownImage.source.toString() === shown.preview

            RowLayout {
                anchors.fill: parent
                anchors.margins: 20
                spacing: 20

                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    radius: Theme.radius.lg
                    color: Theme.color.cameraPanel
                    border.width: shoot.reviewing ? 4 : 2
                    border.color: shoot.reviewing ? Theme.color.accent : Theme.color.borderStrong
                    clip: true

                    Image {
                        anchors.fill: parent
                        anchors.margins: 4
                        visible: !shoot.reviewing && !shoot.shown.preview && capture.hardwareReady
                        fillMode: Image.PreserveAspectFit
                        cache: false
                        asynchronous: false
                        source: visible ? "image://camera/live?" + wiz.liveTick : ""
                    }
                    Image {
                        id: shownImage
                        anchors.fill: parent
                        anchors.margins: 4
                        visible: !!shoot.shown.preview
                        fillMode: Image.PreserveAspectFit
                        cache: false
                        asynchronous: true
                        source: shoot.shown.preview || ""
                    }
                    Text {
                        anchors.centerIn: parent
                        width: parent.width - 64
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        visible: shoot.reviewing && !shoot.previewReady || !shoot.reviewing && !capture.hardwareReady
                        text: shoot.reviewing
                            ? (capture.reviewItem.previewLoading || shownImage.status === Image.Loading
                               ? "Loading mask preview …" : "Mask preview not available. Reload it or discard the image.")
                            : capture.hardwareError
                        color: "white"
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.lg
                    }
                    MouseArea {
                        anchors.fill: parent
                        enabled: !!shoot.shown.preview
                        onClicked: wiz.showLarge(shoot.shown.id)
                    }
                    RowLayout {
                        anchors.left: parent.left
                        anchors.top: parent.top
                        anchors.margins: 16
                        spacing: 8
                        Badge { visible: !wiz.adding; tone: "accent"; text: "Sample " + capture.exemplar + " / " + capture.exemplars }
                        Badge { visible: !wiz.adding; tone: "accent"; text: "Placement " + capture.placement + " / " + capture.placements }
                        Badge { visible: !wiz.adding; tone: "neutral"; text: "Confirmed " + capture.confirmedTotal + " of " + capture.imagesTotal }
                        Badge { visible: wiz.adding; tone: "accent"; text: "Round " + capture.placement }
                        Badge {
                            visible: wiz.adding
                            tone: capture.partImagesTotal >= capture.imagesTotal ? "ok" : "warn"
                            text: "Part: " + capture.partImagesTotal + " images (min. " + capture.imagesTotal + ")"
                        }
                        Badge { visible: !!shoot.shown.preview; tone: shoot.shown.detections > 0 ? "ok" : "nok"; text: "Mask · " + (shoot.shown.detections || 0) + " detected" }
                    }
                    Rectangle {
                        visible: !!shoot.shown.preview
                        anchors.right: parent.right
                        anchors.bottom: parent.bottom
                        anchors.margins: 16
                        width: zoomRow.implicitWidth + 28
                        height: 48
                        radius: 12
                        color: "white"
                        border.width: 2
                        border.color: "#000000"
                        Row {
                            id: zoomRow
                            anchors.centerIn: parent
                            spacing: 8
                            AppIcon { anchors.verticalCenter: parent.verticalCenter; name: "search"; size: 22; color: "#000000" }
                            Text { anchors.verticalCenter: parent.verticalCenter; text: "Tap to enlarge"; color: "#000000"; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.Bold }
                        }
                    }
                }

                ColumnLayout {
                    Layout.preferredWidth: 420
                    Layout.maximumWidth: 420
                    Layout.fillHeight: true
                    spacing: 12

                    Card {
                        Layout.fillWidth: true
                        Layout.preferredHeight: instr.implicitHeight + 2 * padding
                        padding: 16
                        color: shoot.reviewing ? Theme.color.accentSoft : Theme.color.surface
                        border.color: shoot.reviewing ? Theme.color.accent : Theme.color.border
                        ColumnLayout {
                            id: instr
                            anchors.top: parent.top; anchors.left: parent.left; anchors.right: parent.right
                            spacing: 8
                            Text { objectName: "teachInstruction"; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: capture.instruction; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.lg; font.weight: Font.Bold }
                            Text {
                                objectName: "reviewStatus"
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                text: shoot.reviewing ? "Image " + capture.reviewItem.position + " of " + capture.reviewItem.of + " · " + capture.reviewItem.open + " left to review"
                                      : wiz.adding ? "Existing " + capture.existingImages + " + new " + capture.confirmedTotal + " = " + capture.partImagesTotal + " images (min. " + capture.imagesTotal + " for training)"
                                      : "This placement: " + capture.placementConfirmed + " / " + capture.imagesPerPlacement + " images confirmed"
                                color: Theme.color.text
                                font.family: Theme.font.sans
                                font.pixelSize: Theme.size.base
                            }
                            Rectangle {
                                Layout.fillWidth: true; height: 10; radius: 5; color: Theme.color.surfaceSunk
                                border.width: 1; border.color: Theme.color.border
                                Rectangle { height: parent.height; radius: 5; color: Theme.color.ok; width: parent.width * Math.min(1, (wiz.adding ? capture.partImagesTotal : capture.confirmedTotal) / Math.max(1, capture.imagesTotal)) }
                            }
                        }
                    }

                    // review: one image at a time
                    Text {
                        visible: shoot.reviewing && capture.reviewItem.detections === 0
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: "No part detected – please discard this image."
                        color: Theme.color.nok
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.md
                        font.weight: Font.Bold
                    }
                    RowLayout {
                        visible: shoot.reviewing
                        Layout.fillWidth: true
                        spacing: 12
                        AppButton {
                            objectName: "reviewDiscard"
                            enabled: !capture.discarding
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            kind: "dangerSolid"
                            size: "lg"
                            icon: "trash"
                            text: "Discard"
                            onClicked: capture.discard(capture.reviewItem.id)
                        }
                        AppButton {
                            objectName: "reviewConfirm"
                            enabled: !capture.discarding && shoot.previewReady && !capture.reviewItem.previewLoading
                            Layout.fillWidth: true
                            Layout.preferredWidth: 1
                            kind: "primary"
                            size: "lg"
                            icon: "check"
                            text: "Confirm"
                            onClicked: capture.confirm(capture.reviewItem.id)
                        }
                    }
                    AppButton {
                        objectName: "reviewRetryPreview"
                        visible: shoot.reviewing && !shoot.previewReady
                        enabled: !capture.discarding && !capture.reviewItem.previewLoading && shownImage.status !== Image.Loading
                        Layout.fillWidth: true
                        icon: "refresh"
                        text: capture.reviewItem.previewLoading ? "Loading preview …" : "Reload preview"
                        onClicked: capture.retryPreview(capture.reviewItem.id)
                    }

                    AppButton {
                        visible: !capture.placementDone && !capture.running && !shoot.reviewing
                        enabled: capture.readyToCapture
                        Layout.fillWidth: true
                        kind: "primary"
                        size: "lg"
                        icon: "camera"
                        text: capture.placementCount === 0 ? "Start capture" : "Capture missing images"
                        onClicked: capture.capturePlacement()
                    }
                    Text {
                        visible: capture.discarding
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: "Discarding image. If the connection fails, deletion is retried automatically."
                        color: Theme.color.textMuted
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.sm
                    }
                    Text {
                        visible: capture.running
                        Layout.fillWidth: true
                        text: capture.phase === "shake" ? "Shaking …" : capture.phase === "settle" ? "Settling …" : capture.phase === "still" ? "Still image …" : "Uploading …"
                        color: Theme.color.warn
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.lg
                        font.weight: Font.Bold
                    }
                    Text { visible: capture.error !== ""; Layout.fillWidth: true; wrapMode: Text.WordWrap; text: capture.error; color: Theme.color.nok; font.family: Theme.font.sans; font.pixelSize: Theme.size.base; font.weight: Font.DemiBold }

                    // Images of this placement; tap to enlarge. The model is only the count: a new
                    // list on every change would reload all files, also one being deleted.
                    ListView {
                        readonly property var shots: capture.placementCaptures
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true
                        spacing: 6
                        model: shots.length
                        delegate: Rectangle {
                            required property int index
                            readonly property var shot: ListView.view && ListView.view.shots[index] || ({})
                            readonly property bool current: shoot.reviewing && capture.reviewItem.id === shot.id
                            width: ListView.view ? ListView.view.width : 0
                            height: 72
                            radius: 10
                            color: shot.detections > 0 ? Theme.color.surface : Theme.color.nokSoft
                            border.width: current ? 3 : 1
                            border.color: current ? Theme.color.accent : Theme.color.border
                            RowLayout {
                                anchors.fill: parent
                                anchors.margins: 6
                                spacing: 10
                                Image {
                                    Layout.preferredWidth: 96
                                    Layout.fillHeight: true
                                    fillMode: Image.PreserveAspectCrop
                                    asynchronous: true
                                    source: shot.discarding ? "" : (shot.preview || "")
                                    cache: false
                                    MouseArea { anchors.fill: parent; onClicked: wiz.showLarge(shot.id) }
                                }
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 2
                                    Text { Layout.fillWidth: true; elide: Text.ElideRight; text: "Image " + (shot.index + 1) + " · " + shot.detections + " detected"; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm; font.weight: Font.DemiBold }
                                    Badge { tone: shot.confirmed ? "ok" : "warn"; text: shot.confirmed ? "Confirmed" : "To review" }
                                }
                                AppButton { size: "sm"; kind: "danger"; icon: "trash"; text: "Discard"; visible: !capture.running; onClicked: capture.discard(shot.id) }
                            }
                        }
                    }

                    AppButton {
                        visible: wiz.adding && capture.placementDone
                        Layout.fillWidth: true
                        kind: "primary"
                        size: "lg"
                        iconRight: "chevronRight"
                        text: "Capture more images"
                        onClicked: capture.nextPlacement()
                    }
                }
            }
        }

        // Step 3: finish
        KeyboardScrollView {
            contentWidth: availableWidth
            ColumnLayout {
                width: 720
                x: Math.max(0, (content.width - width) / 2)
                spacing: 16
                Item { implicitHeight: 16 }
                Text {
                    visible: capture.error !== ""
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    text: capture.error
                    color: Theme.color.nok
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                }
                Rectangle {
                    Layout.fillWidth: true
                    radius: Theme.radius.lg
                    color: Theme.color.okSoft
                    border.width: 1
                    border.color: Theme.color.okBorder
                    implicitHeight: doneRow.implicitHeight + 40
                    RowLayout {
                        id: doneRow
                        anchors.fill: parent
                        anchors.margins: 20
                        spacing: 16
                        Rectangle {
                            width: 56; height: 56; radius: 28; color: Theme.color.ok
                            AppIcon { anchors.centerIn: parent; name: "check"; size: 28; color: "white" }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: wiz.adding ? "Review new images" : "Review part"; color: Theme.color.ok; font.family: Theme.font.sans; font.pixelSize: Theme.size.lg; font.weight: Font.Bold }
                            Text {
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                color: Theme.color.textMuted
                                font.family: Theme.font.sans
                                font.pixelSize: Theme.size.sm
                                objectName: "captureSummary"
                                readonly property int missing: capture.imagesTotal - capture.partImagesTotal
                                text: capture.part_number + " " + capture.description + " · "
                                      + (wiz.adding ? "New images: " + capture.taken + " · " : "")
                                      + "Total images: " + capture.partImagesTotal + ". "
                                      + (missing > 0
                                         ? "Add " + missing + (missing === 1 ? " more image" : " more images") + " before training."
                                         : "Tap Save, then start training under Settings → Training.")
                            }
                        }
                    }
                }
            }
        }
    }

    ImageViewer { id: viewer }
    ConfirmDialog { id: confirm }
}
