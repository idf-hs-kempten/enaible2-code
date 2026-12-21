import QtQuick
import QtQuick.Layouts

// Pagination footer (range text + prev/next). The owner holds `page`; Pager emits goTo.
Rectangle {
    id: root
    property int page: 0
    property int total: 0
    property int pageSize: 7
    readonly property int pageCount: Math.max(1, Math.ceil(total / pageSize))
    signal goTo(int p)

    implicitHeight: 60
    color: "transparent"   // sits on its card; the owner draws a line above

    TextMetrics {
        id: pageLabelMetrics
        font: pageLabel.font
        text: "Page " + root.pageCount + " / " + root.pageCount
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 20
        anchors.rightMargin: 12
        spacing: 10

        Text {
            text: root.total === 0
                  ? "0"
                  : (root.page * root.pageSize + 1) + "–" + Math.min(root.total, (root.page + 1) * root.pageSize) + " of " + root.total
            color: Theme.color.text
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.sm
        }
        Item { Layout.fillWidth: true }

        AppButton {
            kind: "secondary"
            size: "sm"
            icon: "chevronLeft"
            text: "Back"
            enabled: root.page > 0
            onClicked: root.goTo(root.page - 1)
        }
        Text {
            id: pageLabel
            text: "Page " + (root.page + 1) + " / " + root.pageCount
            color: Theme.color.text
            font.family: Theme.font.mono
            font.pixelSize: Theme.size.sm
            horizontalAlignment: Text.AlignHCenter
            // Tabular digits and room for the last page keep both buttons stationary.
            Layout.minimumWidth: Math.max(84, Math.ceil(pageLabelMetrics.width))
            Layout.preferredWidth: Layout.minimumWidth
        }
        AppButton {
            kind: "secondary"
            size: "sm"
            iconRight: "chevronRight"
            text: "Next"
            enabled: root.page < root.pageCount - 1
            onClicked: root.goTo(root.page + 1)
        }
    }
}
