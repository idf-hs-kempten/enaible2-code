import QtQuick
import QtQuick.Layouts
import Bps

// Class report of a trained bundle (metrics["class_report"], parsed by the models
// controller): classes that got worse, better or are new, and the most frequent
// confusions. A warning only; activation stays possible.
AppModal {
    id: dlg
    width: 760

    property var bundle: ({})
    readonly property var report: bundle.report || ({})
    readonly property var worse: report.worse || []
    readonly property var better: report.better || []
    readonly property var confusions: report.confusions || []

    title: "Class report · " + (bundle.label || "")
    subtitle: "Recognition rate per class, candidate vs. previous model" + (report.baseBundle ? " (" + report.baseBundle + ")" : "")
              + (report.sets ? " · data: " + report.sets : "")

    function openFor(b) {
        bundle = b || {};
        open();
    }

    component SectionTitle: Text {
        color: Theme.color.textMuted
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
        font.weight: Font.Bold
        font.letterSpacing: 1.2
    }

    component ClassTable: Rectangle {
        id: table
        property var rows: []
        property bool bad: false
        Layout.fillWidth: true
        radius: 10
        color: Theme.color.surface
        border.width: 1
        border.color: bad ? Theme.color.nokBorder : Theme.color.border
        clip: true
        implicitHeight: tableCol.implicitHeight
        ColumnLayout {
            id: tableCol
            width: parent.width
            spacing: 0
            Repeater {
                model: table.rows
                delegate: Rectangle {
                    required property var modelData
                    required property int index
                    Layout.fillWidth: true
                    implicitHeight: 44
                    color: table.bad ? Theme.color.nokSoft : "transparent"
                    Rectangle {
                        visible: index < table.rows.length - 1
                        anchors.bottom: parent.bottom
                        width: parent.width
                        height: 1
                        color: Theme.color.divider
                    }
                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 14
                        anchors.rightMargin: 14
                        spacing: 12
                        Text { Layout.preferredWidth: 190; elide: Text.ElideRight; text: modelData.part_number || ("Class " + modelData.classId); color: Theme.color.text; font.family: Theme.font.mono; font.pixelSize: Theme.size.sm; font.weight: Font.Bold }
                        Text { Layout.fillWidth: true; elide: Text.ElideRight; text: modelData.description || ""; color: Theme.color.text; font.family: Theme.font.sans; font.pixelSize: Theme.size.sm }
                        Badge { visible: modelData.isNew; tone: "accent"; text: "New" }
                        Text {
                            text: modelData.isNew ? modelData.after : modelData.before + " → " + modelData.after
                            color: table.bad ? Theme.color.nok : Theme.color.text
                            font.family: Theme.font.mono
                            font.pixelSize: Theme.size.sm
                            font.weight: Font.DemiBold
                        }
                        Text { Layout.preferredWidth: 70; horizontalAlignment: Text.AlignRight; text: modelData.delta; color: table.bad ? Theme.color.nok : Theme.color.textMuted; font.family: Theme.font.mono; font.pixelSize: Theme.size.xs }
                    }
                }
            }
        }
    }

    SectionTitle { text: "GOT WORSE"; color: dlg.worse.length ? Theme.color.nok : Theme.color.textMuted }
    Text {
        visible: dlg.worse.length === 0
        text: "No class got noticeably worse."
        color: Theme.color.textMuted
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }
    ClassTable { visible: dlg.worse.length > 0; rows: dlg.worse; bad: true }

    SectionTitle { text: "GOT BETTER / NEW" }
    Text {
        visible: dlg.better.length === 0
        text: "None."
        color: Theme.color.textMuted
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }
    ClassTable { visible: dlg.better.length > 0; rows: dlg.better }

    SectionTitle { text: "MOST FREQUENT CONFUSIONS" }
    Text {
        visible: dlg.confusions.length === 0
        text: "No confusions reported."
        color: Theme.color.textMuted
        font.family: Theme.font.sans
        font.pixelSize: Theme.size.sm
    }
    Repeater {
        model: dlg.confusions
        delegate: Text {
            required property var modelData
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            text: modelData.text + (modelData.share ? ", " + modelData.share : "") + (modelData.count ? " (" + modelData.count + "×)" : "")
            color: Theme.color.text
            font.family: Theme.font.sans
            font.pixelSize: Theme.size.sm
        }
    }

    footer: [
        Item { Layout.fillWidth: true },
        AppButton { kind: "secondary"; text: "Close"; onClicked: dlg.close() }
    ]
}
