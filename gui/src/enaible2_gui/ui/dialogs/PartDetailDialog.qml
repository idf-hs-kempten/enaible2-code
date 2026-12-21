import QtQuick
import QtQuick.Layouts
import Bps

// Detail view for one part: status badges and its stored training images (real pictures
// from the workstation). Tap an image to enlarge it; single images can be deleted there.
AppModal {
    id: dlg
    width: 1040

    property int partId: -1               // class number (internal, not shown)
    property int imgPage: 0
    property bool editing: false
    property string editPartNumber: ""
    property string editDescription: ""
    readonly property var part: catalog.revision >= 0 && partId >= 0 ? catalog.getPart(partId) : ({})
    // Workstation count once the list is in (single deletes change it), the catalog's before.
    readonly property bool listed: partImages.classNumber === partId && !partImages.loading && partImages.error === ""
    // Factory sprites (a part without captures) are shown, but are no training images.
    readonly property bool factory: listed && partImages.factory
    readonly property int images: listed ? (factory ? 0 : partImages.items.length) : (part.images || 0)
    readonly property int shown: listed ? partImages.items.length : images
    readonly property int pageSize: 8
    // Minimum for training ([teach] images_total).
    readonly property int minImages: typeof capture !== "undefined" ? capture.imagesTotal : 0
    readonly property int pageCount: Math.max(1, Math.ceil(shown / pageSize))
    readonly property int pg: Math.min(imgPage, pageCount - 1)
    readonly property int count: Math.max(0, Math.min(pageSize, shown - pg * pageSize))
    // The full images of the page on screen are loaded ahead, so the large view opens on them.
    readonly property var pageIds: {
        var ids = [];
        for (var i = 0; i < count; i++) {
            var item = partImages.items[pg * pageSize + i];
            if (item)
                ids.push(item.id);
        }
        return ids;
    }
    onPageIdsChanged: if (listed && pageIds.length > 0) partImages.prefetchPreviews(pageIds)

    title: part.description || part.part_number || "Part"
    subtitle: part.description ? (part.part_number || "") : ""

    // Deleting removes the captures on the workstation first (otherwise every training would
    // learn the part again); the dialog closes only after that.
    Connections {
        target: catalog
        function onDeleted(id) { if (id === dlg.partId) dlg.close(); }
    }

    onClosed: partImages.clear()

    function openFor(id) {
        partImages.load(id);
        partId = id;
        imgPage = 0;
        editing = false;
        editPartNumber = catalog.getPart(id).part_number || "";
        editDescription = catalog.getPart(id).description || "";
        open();
    }

    Text {
        visible: catalog.deleteError !== "" || catalog.deleting
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: catalog.deleting ? "Deleting captures on the workstation …" : catalog.deleteError
        color: catalog.deleting ? Theme.color.textMuted : Theme.color.nok
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }

    LockNote { visible: !dlg.editing && text !== ""; text: typeof capture !== "undefined" ? capture.lockText || "" : "" }

    Flow {
        visible: !dlg.editing
        Layout.fillWidth: true
        spacing: 10
        Badge { tone: dlg.part.trained === true ? "ok" : dlg.part.trained === false ? "warn" : "neutral"; text: dlg.part.trained === true ? "Trained (in active model)" : dlg.part.trained === false ? "Not trained" : "Model state unknown" }
        Badge { visible: dlg.part.retrainPending === true; tone: "warn"; text: "Out of date – retraining needed" }
        Badge { tone: dlg.images >= dlg.minImages ? "neutral" : "warn"; text: dlg.images + " images" + (dlg.images >= dlg.minImages ? "" : " (min. " + dlg.minImages + ")") }
        Badge { tone: "neutral"; text: (dlg.part.instances || 0) + " instances" }
        Badge { tone: "neutral"; mono: true; text: "Changed: " + (dlg.part.updated || "") }
    }

    Field {
        visible: dlg.editing
        Layout.fillWidth: true
        label: "Part number"
        required: true
        hint: "Up to 24 characters; must be unique."
        AppTextField {
            text: dlg.editPartNumber
            maximumLength: 24
            onTextChanged: dlg.editPartNumber = text
        }
    }

    Text {
        visible: dlg.editing && dlg.editPartNumber.trim() !== "" && !catalog.isPartNumberAvailable(dlg.editPartNumber, dlg.partId)
        Layout.fillWidth: true
        text: "This part number is already in the catalog."
        color: Theme.color.nok
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }

    Field {
        visible: dlg.editing
        Layout.fillWidth: true
        label: "Description (optional)"
        AppTextField {
            text: dlg.editDescription
            onTextChanged: dlg.editDescription = text
        }
    }

    RowLayout {
        visible: !dlg.editing
        Layout.fillWidth: true
        Text {
            text: dlg.factory ? "FACTORY IMAGES" : "CAPTURED IMAGES"
            color: Theme.color.textMuted
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.sm
            font.weight: Font.Bold
            font.letterSpacing: 1.2
        }
        Item { Layout.fillWidth: true }
        Text {
            text: "Page " + (dlg.pg + 1) + " / " + dlg.pageCount
            color: Theme.color.textMuted
            font.family: Theme.font.mono
            font.pixelSize: Theme.size.sm
        }
        AppButton { kind: "secondary"; size: "sm"; icon: "chevronLeft"; enabled: dlg.pg > 0; onClicked: dlg.imgPage = dlg.pg - 1 }
        AppButton { kind: "secondary"; size: "sm"; icon: "chevronRight"; enabled: dlg.pg < dlg.pageCount - 1; onClicked: dlg.imgPage = dlg.pg + 1 }
    }

    Text {
        visible: !dlg.editing && (partImages.loading && partImages.items.length === 0 || partImages.error !== "" || dlg.listed && (dlg.shown === 0 || dlg.factory))
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        text: partImages.error !== "" ? partImages.error
              : partImages.loading ? "Loading images …"
              : dlg.factory ? "No images captured at this station yet – showing images from the factory library."
              : "No images on the workstation."
        color: partImages.error !== "" ? Theme.color.nok : Theme.color.text
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.base
    }

    GridLayout {
        objectName: "partPhotoGrid"
        visible: !dlg.editing && partImages.items.length > 0
        Layout.fillWidth: true
        columns: 4
        uniformCellWidths: true
        rowSpacing: 10
        columnSpacing: 10
        Repeater {
            // Keep all eight slots so a partial last page cannot resize the dialog.
            model: dlg.pageSize
            delegate: Item {
                id: photoSlot
                required property int index
                readonly property int at: dlg.pg * dlg.pageSize + index
                readonly property var item: partImages.items[at] || ({})
                Layout.fillWidth: true
                implicitHeight: Math.round(width * 9 / 16)   // lying cut-outs, 16:9
                PartImage {
                    anchors.fill: parent
                    visible: photoSlot.index < dlg.count
                    source: photoSlot.item.thumb || ""
                    // Nothing detected: red. No usable cut-out (two parts, uncertain …): orange
                    // with the reason; training skips this image.
                    readonly property bool unused: photoSlot.item.detections !== 0 && (photoSlot.item.note || "") !== ""
                    label: "#" + ("0" + (photoSlot.at + 1)).slice(-2)
                           + (photoSlot.item.factory ? " · factory image" : photoSlot.item.detections === 0 ? " · nothing detected" : unused ? " · " + photoSlot.item.note : "")
                    border.color: photoSlot.item.detections === 0 ? Theme.color.nok : unused ? Theme.color.warn : Theme.color.border
                    border.width: photoSlot.item.detections === 0 || unused ? 3 : 1
                    MouseArea { anchors.fill: parent; onClicked: viewer.openIndex(photoSlot.at) }
                }
            }
        }
    }

    ImageViewer {
        id: viewer
        objectName: "partViewer"
        images: partImages.items
        canDelete: !partImages.deleting && !partImages.factory
        deleteText: "Delete this image"
        onShowing: function (i) {
            var items = partImages.items, n = items.length;
            if (!items[i])
                return;
            partImages.fetchPreview(items[i].id);
            // Then the neighbours, so stepping finds them ready.
            partImages.prefetchPreviews([items[(i + 1) % n].id, items[(i + n - 1) % n].id]);
        }
        onDeleteRequested: function (i, img) {
            confirmDelete.openWith("Delete image?",
                "Delete this image (" + (img.label || "") + ") from the workstation? The part will stay in the catalog. "
                + "Retrain the model to apply the change."
                + (dlg.images - 1 < dlg.minImages ? " Add more images before retraining. You will have " + (dlg.images - 1) + " of the required " + dlg.minImages + "." : ""),
                "Delete image", true, function () { partImages.deleteImage(img.id); })
        }
    }

    footer: [
        AppButton { visible: !dlg.editing; enabled: !catalog.deleting; kind: "danger"; icon: "trash"; text: "Delete part"; onClicked: confirmDelete.openWith("Delete part?", (dlg.part.part_number || "") + " " + (dlg.part.description || "") + " will be deleted from the catalog, together with its training images on the workstation. Bags containing this part can no longer be inspected.", "Delete", true, function () { catalog.deletePart(dlg.partId); }) },
        Item { Layout.fillWidth: true },
        AppButton {
            // More images for this part; the stored ones stay (no re-teach that deletes them).
            visible: !dlg.editing
            enabled: typeof capture === "undefined" || !capture.teachLocked
            kind: "secondary"
            icon: "camera"
            text: "Add images"
            onClicked: {
                var id = dlg.partId;
                dlg.close();
                Router.go(Qt.resolvedUrl("../pages/NewPartWizard.qml"), { addPartId: id });
            }
        },
        AppButton { visible: !dlg.editing; kind: "secondary"; text: "Close"; onClicked: dlg.close() },
        AppButton { visible: !dlg.editing; kind: "primary"; icon: "edit"; text: "Edit"; onClicked: dlg.editing = true },
        AppButton { visible: dlg.editing; kind: "secondary"; text: "Cancel"; onClicked: { dlg.editPartNumber = dlg.part.part_number || ""; dlg.editDescription = dlg.part.description || ""; dlg.editing = false; } },
        AppButton { visible: dlg.editing; enabled: catalog.isPartNumberAvailable(dlg.editPartNumber, dlg.partId); kind: "primary"; icon: "check"; text: "Save"; onClicked: { if (catalog.updatePart(dlg.partId, dlg.editPartNumber, dlg.editDescription)) dlg.editing = false; } }
    ]

    ConfirmDialog { id: confirmDelete }
}
