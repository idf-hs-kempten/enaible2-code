import QtQuick
import QtQuick.Layouts
import Bps

// Staff area (password-protected). Manage parts & bags and train the model.
Item {
    id: page
    property int tabIndex: 0
    readonly property var statusController: status

    readonly property var tabs: [
        { id: "overview", label: "Overview", icon: "home" },
        { id: "parts", label: "Parts", icon: "grid" },
        { id: "bags", label: "Bags", icon: "bag" },
        { id: "models", label: "Models", icon: "checkCircle" },
        { id: "training", label: "Training", icon: "bolt" },
        { id: "system", label: "System", icon: "cpu" }
    ]
    readonly property var tabFiles: ["OverviewTab.qml", "PartsTab.qml", "BagsTab.qml",
                                    "ModelsTab.qml", "TrainingTab.qml", "SystemTab.qml"]

    function loadTab(index) {
        var loader = tabLoaders.itemAt(index);
        if (loader && !loader.active)
            loader.active = true;
    }

    function prepareNextTab() {
        if (!page.visible)
            return;
        // Prepare one tab at a time, yielding to rendering and user input between tabs.
        for (var i = 0; i < tabLoaders.count; ++i)
            if (tabLoaders.itemAt(i).status === Loader.Loading)
                return;
        for (var j = 1; j < tabLoaders.count; ++j) {
            if (!tabLoaders.itemAt(j).active) {
                page.loadTab(j);
                return;
            }
        }
    }

    function goToTab(id) {
        for (var i = 0; i < tabs.length; i++)
            if (tabs[i].id === id)
                tabIndex = i;
    }

    onTabIndexChanged: {
        page.loadTab(tabIndex);
        var id = tabs[tabIndex].id;
        if (typeof training !== "undefined") training.setActive(id === "training" || id === "overview");
        if (id === "models" && typeof models !== "undefined") models.refresh();
    }
    onVisibleChanged: {
        if (visible) preloadTimer.restart();
        else preloadTimer.stop();
    }
    Component.onCompleted: {
        page.loadTab(tabIndex);
        preloadTimer.restart();
        if (typeof training !== "undefined") training.setActive(true);
    }
    Component.onDestruction: if (typeof training !== "undefined") training.setActive(false)

    Timer {
        id: preloadTimer
        interval: 75
        onTriggered: page.prepareNextTab()
    }

    // Back navigation and tabs share one header, leaving more room for content.
    Rectangle {
        id: tabBar
        objectName: "settingsHeader"
        anchors.top: parent.top
        anchors.left: parent.left
        anchors.right: parent.right
        height: 72
        color: Theme.color.surface

        Rectangle {
            anchors.bottom: parent.bottom
            width: parent.width
            height: 2
            color: Theme.color.border
        }

        AppButton {
            id: backButton
            objectName: "settingsBackButton"
            anchors.left: parent.left
            anchors.leftMargin: 16
            anchors.verticalCenter: parent.verticalCenter
            width: 56
            height: 56
            icon: "chevronLeft"
            iconPixelSize: 26
            Accessible.name: "Back to operation"
            onClicked: Router.back()
        }

        Row {
            anchors.left: backButton.right
            anchors.leftMargin: 12
            height: parent.height
            spacing: 8
            Repeater {
                model: page.tabs
                delegate: Item {
                    id: tabItem
                    objectName: "settingsHeaderTab" + index
                    required property var modelData
                    required property int index
                    readonly property bool active: index === page.tabIndex
                    activeFocusOnTab: true
                    Accessible.role: Accessible.PageTab
                    Accessible.name: modelData.label
                    Accessible.onPressAction: page.tabIndex = tabItem.index
                    Keys.onReturnPressed: page.tabIndex = tabItem.index
                    Keys.onEnterPressed: page.tabIndex = tabItem.index
                    Keys.onSpacePressed: function (event) { if (!event.isAutoRepeat) page.tabIndex = tabItem.index; }
                    width: tabRow.implicitWidth + 44
                    height: tabBar.height

                    // Reserve both font weights so selecting a tab cannot shift the row.
                    TextMetrics {
                        id: inactiveLabelMetrics
                        text: tabItem.modelData.label
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.md
                        font.weight: Font.DemiBold
                    }
                    TextMetrics {
                        id: activeLabelMetrics
                        text: tabItem.modelData.label
                        font.family: Theme.font.sans
                        font.pixelSize: Theme.size.md
                        font.weight: Font.Bold
                    }

                    Row {
                        id: tabRow
                        anchors.centerIn: parent
                        spacing: 8
                        AppIcon {
                            anchors.verticalCenter: parent.verticalCenter
                            name: tabItem.modelData.icon
                            size: 22
                            color: tabItem.active ? Theme.color.accent : Theme.color.textMuted
                        }
                        Text {
                            anchors.verticalCenter: parent.verticalCenter
                            width: Math.ceil(Math.max(inactiveLabelMetrics.width, activeLabelMetrics.width))
                            text: tabItem.modelData.label
                            color: tabItem.active ? Theme.color.accent : Theme.color.textMuted
                            font.family: Theme.font.sans
                            font.pixelSize: Theme.size.md
                            font.weight: tabItem.active ? Font.Bold : Font.DemiBold
                        }
                    }
                    Rectangle {
                        anchors.bottom: parent.bottom
                        anchors.horizontalCenter: parent.horizontalCenter
                        width: parent.width
                        height: 4
                        color: tabItem.active || tabItem.activeFocus ? Theme.color.accent : "transparent"
                    }
                    MouseArea {
                        anchors.fill: parent
                        onClicked: page.tabIndex = tabItem.index
                    }
                }
            }
        }
    }

    StackLayout {
        anchors.top: tabBar.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        currentIndex: page.tabIndex

        Repeater {
            id: tabLoaders
            model: page.tabFiles
            delegate: Loader {
                id: tabLoader
                required property int index
                required property string modelData
                objectName: "settingsTab" + index
                Layout.minimumWidth: 0
                Layout.minimumHeight: 0
                active: index === 0
                asynchronous: index !== 0
                Component.onCompleted: setSource(Qt.resolvedUrl("settings/" + modelData),
                    index === 0 ? { statusController: page.statusController } : {})
                onStatusChanged: {
                    if (status === Loader.Ready || status === Loader.Error)
                        preloadTimer.restart();
                }

                Text {
                    anchors.centerIn: parent
                    visible: tabLoader.status === Loader.Loading
                    text: "Loading …"
                    color: Theme.color.textMuted
                    font.family: Theme.font.sans
                    font.pixelSize: Theme.size.base
                }
                Connections {
                    target: tabLoader.item
                    ignoreUnknownSignals: true
                    function onOpenTab(id) { page.goToTab(id); }
                }
            }
        }
    }
}
