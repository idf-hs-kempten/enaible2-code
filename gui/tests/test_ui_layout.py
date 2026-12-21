from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QMetaObject, QObject, QPointF, Qt, QUrl
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest

from conftest import SYSTEM_TRIGGER_STUB, process_until
from enaible2_gui.fonts import register_fonts

UI = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"


@pytest.fixture
def layout_ui(qapp):
    register_fonts()
    loaded = []

    def load(subject, context=None, settle_ms=50):
        engine = QQmlApplicationEngine()
        engine.addImportPath(str(UI))
        warnings = []
        engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
        objects = {}
        for name, body in (context or {}).items():
            component = QQmlComponent(engine)
            component.setData(("import QtQuick\nQtObject {" + body + "}").encode(), QUrl())
            obj = component.create()
            assert obj is not None, [e.toString() for e in component.errors()]
            obj.setParent(engine)
            engine.rootContext().setContextProperty(name, obj)
            objects[name] = obj
        harness = f"""
import QtQuick
import QtQuick.Controls.Basic
import Bps
import "pages/settings" as Settings
import "pages" as Pages
import "dialogs" as Dialogs
ApplicationWindow {{
    visible: true; width: 1366; height: 768
    property real keyboardInset: 0
    {subject}
}}
"""
        engine.loadData(harness.encode(), QUrl.fromLocalFile(str(UI / "layout-test.qml")))
        assert engine.rootObjects(), warnings
        window = engine.rootObjects()[0]
        loaded.append((engine, window))
        if settle_ms:
            QTest.qWait(settle_ms)
        return window, window.findChild(QObject, "subject"), objects, warnings

    yield load
    for engine, window in loaded:
        window.close()
        shiboken6.delete(engine)


def _walk(item):
    yield item
    for child in item.childItems():
        yield from _walk(child)


def _text(item, value):
    return next(child for child in _walk(item) if child.property("text") == value)


def _bounds(item):
    top_left = item.mapToScene(QPointF(0, 0))
    return top_left.x(), top_left.y(), item.width(), item.height()


def test_buttons_support_tab_return_and_space_without_activating_disabled_actions(layout_ui):
    window, form, _, warnings = layout_ui("""
Column {
    objectName: "subject"; x: 20; y: 20; spacing: 16
    AppTextField { objectName: "input"; width: 300 }
    AppButton { objectName: "action"; text: "Run"; property int clicks: 0; onClicked: clicks++ }
}""")
    field = form.findChild(QQuickItem, "input")
    button = form.findChild(QQuickItem, "action")
    field.forceActiveFocus()
    QTest.keyClick(window, Qt.Key_Tab)
    assert button.hasActiveFocus()
    QTest.keyClick(window, Qt.Key_Return)
    QTest.keyClick(window, Qt.Key_Space)
    assert button.property("clicks") == 2
    button.setProperty("enabled", False)
    QTest.keyClick(window, Qt.Key_Return)
    QTest.keyClick(window, Qt.Key_Space)
    assert button.property("clicks") == 2
    assert warnings == []


def test_overview_can_scroll_to_every_station_warning(layout_ui):
    window, tab, objects, warnings = layout_ui(
        'Settings.OverviewTab { objectName: "subject"; anchors.fill: parent; anchors.topMargin: 72; statusController: stationStatus }',
        {
            "stationStatus": 'property var items: []; property string bundleId: "B1"; property int modelClasses: 78; property bool fromCache: false',
            "catalog": "property var parts: []; property var bags: []",
            "training": TRAINING + "\nproperty bool running: false",
            "app": 'property string version: "test"; property string releaseVersion: "test"',
        },
    )
    objects["stationStatus"].setProperty(
        "items",
        [dict(label=f"Notice {i}", detail="Diagnosis", ok=False, warn=True, icon="alert") for i in range(20)],
    )
    QTest.qWait(50)
    scroll = tab.findChild(QQuickItem, "stationStatusScroll")
    flick = scroll.property("contentItem")
    assert flick.property("contentHeight") > flick.height()
    flick.setProperty("contentY", flick.property("contentHeight") - flick.height())
    QTest.qWait(30)
    last = _text(tab, "Notice 19")
    assert _bounds(last)[1] >= _bounds(scroll)[1]
    assert _bounds(last)[1] + last.height() <= window.height()
    assert warnings == []


@pytest.mark.parametrize("parts", [True, False])
def test_empty_search_explains_no_matches_and_can_be_reset(layout_ui, parts):
    subject = "PartsTab" if parts else "BagsTab"
    window, tab, _, warnings = layout_ui(
        f'Settings.{subject} {{ objectName: "subject"; anchors.fill: parent }}',
        {
            "catalog": """
signal deleted(int id)
property var parts: [{id: 1, part_number: "100-001", description: "Part", updated: "", trained: true}]
property var bags: [{id: "123", pNumber: 1, description: "Bag", typeCount: 1, totalQty: 1, updated: ""}]
property int revision: 0
property bool deleting: false
property string deleteError: ""
function isPartNumberAvailable(part_number, id) {return true}
""",
            "partImages": """
property int classNumber: -1
property bool loading: false
property bool deleting: false
property bool factory: false
property string error: ""
property var items: []
function prefetchPreviews(ids) {}
function clear() {}
""",
        },
    )
    search = next(item for item in _walk(tab) if item.metaObject().className().startswith("SearchField"))
    search.setProperty("text", "ZZZZ_NO_RESULT")
    QTest.qWait(30)
    label = "No parts match this search." if parts else "No bags match this search."
    assert _text(tab, label).isVisible()
    reset = _text(tab, "Clear search")
    QTest.mouseClick(
        window, Qt.LeftButton, pos=reset.mapToScene(QPointF(reset.width() / 2, reset.height() / 2)).toPoint()
    )
    assert search.property("text") == "" and tab.property("query") == ""
    assert not reset.isVisible()
    assert warnings == []


def test_pager_buttons_do_not_move_between_pages(layout_ui):
    _, pager, _, warnings = layout_ui(
        'Pager { objectName: "subject"; x: 20; y: 690; width: 1326; total: 1100; pageSize: 8 }'
    )
    previous = _text(pager, "Back")
    following = _text(pager, "Next")
    initial = (_bounds(previous), _bounds(following))
    for page in (1, 8, 9, 10, 98, 99, 100, 137, 0):
        pager.setProperty("page", page)
        QTest.qWait(10)
        assert (_bounds(previous), _bounds(following)) == initial
    assert warnings == []


@pytest.mark.parametrize("description", ["", "Long description " * 30, "ABCDEFGHIJKLMNOP" * 25])
def test_bag_confirmation_description_stays_inside_its_card(layout_ui, description):
    window, wizard, _, warnings = layout_ui(
        'Pages.NewBagWizard { objectName: "subject"; anchors.fill: parent; step: 2 }',
        {
            "catalog": """
property var parts: []
property int maxPNumber: 2147483647
function isArticleNumberAvailable(value) {return true}
function isArticleNumberValid(value) {return true}
function isPNumberAvailable(value) {return true}
""",
        },
    )
    wizard.setProperty("articleNumberText", "99887766")
    wizard.setProperty("pNumberText", "2147483647")
    wizard.setProperty("bagDesc", description)
    text = next(
        item
        for item in _walk(wizard)
        if item.isVisible() and item.property("text") == (description.strip() or "No description")
    )
    edit = next(
        item
        for item in _walk(wizard)
        if item.isVisible()
        and item.metaObject().className().startswith("AppButton")
        and item.property("text") == "Edit"
    )
    assert process_until(lambda: text.width() > 0 and text.property("contentWidth") <= text.width() + 1)
    x, y, width, height = _bounds(text)
    assert x >= 0 and x + width <= _bounds(edit)[0]
    assert y >= 0 and y + height <= window.height()
    QTest.mouseClick(
        window, Qt.LeftButton, pos=edit.mapToScene(QPointF(edit.width() / 2, edit.height() / 2)).toPoint()
    )
    assert wizard.property("step") == 0
    assert wizard.property("bagDesc") == description
    assert warnings == []


def test_model_recovery_actions_stay_reachable_with_combined_long_messages(layout_ui):
    window, tab, objects, warnings = layout_ui(
        'Settings.ModelsTab { objectName: "subject"; anchors.fill: parent; anchors.topMargin: 72 }',
        {
            "models": """
property var active: ({})
property var candidate: ({})
property var bundles: []
property var comparison: []
property bool busy: false
property bool teachLocked: false
property string message: ""
property bool messageIsError: false
property string inferenceError: ""
property string lockText: ""
property var autoActivation: ({})
function refresh() {}
"""
        },
    )
    models = objects["models"]
    bundle = dict(
        id="B2",
        label="Previous model",
        number="No. 2",
        active=False,
        status="retired",
        statusText="Previously active",
        factory=False,
        previous=True,
        hasReport=True,
        degradedCount=2,
        warnings=["Warning " * 15] * 8,
        metrics=[],
        newClasses=[],
        createdAt="",
        error="",
    )
    models.setProperty("bundles", [bundle])
    models.setProperty("candidate", bundle)
    models.setProperty("comparison", [dict(key="Metric", candidate="1", active="2")])
    models.setProperty("inferenceError", "Model file not readable. " * 25)
    models.setProperty(
        "autoActivation",
        dict(
            jobId="j" * 32,
            activated=False,
            title="Activation failed",
            detail="Error details. " * 60,
            warnings=bundle["warnings"],
        ),
    )
    models.setProperty("message", "Additional error message. " * 30)
    QTest.qWait(100)
    action = _text(tab, "Activate")
    x, y, width, height = _bounds(action)
    assert action.isVisible() and height >= 44
    assert x >= 0 and x + width <= window.width()
    assert y >= 72 and y + height <= window.height()
    details = tab.findChild(QQuickItem, "modelDetailsScroll")
    assert details.property("contentHeight") > details.height()
    assert warnings == []


def test_settings_prepares_tabs_incrementally_and_keeps_their_state(layout_ui):
    window, page, objects, warnings = layout_ui(
        'Pages.SettingsPage { objectName: "subject"; anchors.fill: parent }',
        {
            "catalog": """
signal deleted(int id)
property var parts: []
property var bags: []
property int revision: 0
property bool deleting: false
property string deleteError: ""
function isPartNumberAvailable(part_number, id) {return true}
""",
            "training": TRAINING + "\nproperty bool running: false\nfunction setActive(active) {}",
            "status": """
property var items: [{label: "Camera", detail: "Connected", icon: "camera", ok: true}]
property string bundleId: "B1"
property int modelClasses: 83
property bool fromCache: false
""",
            "models": """
property var active: ({})
property var candidate: ({})
property var bundles: []
property var comparison: []
property string message: ""
property bool messageIsError: false
property bool busy: false
property int refreshes: 0
function refresh() {refreshes++}
""",
            "system": 'property string message: ""; property bool messageIsError: false; '
            + SYSTEM_TRIGGER_STUB,
            "app": 'property string version: "test"; property string releaseVersion: "1.2.0"',
            "partImages": """
property int classNumber: -1
property var items: []
property bool loading: false
property bool deleting: false
property string error: ""
property bool factory: false
function clear() {}
function prefetchPreviews(ids) {}
function fetchPreview(id) {}
""",
        },
        settle_ms=0,
    )
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    loaders = [named[f"settingsTab{i}"] for i in range(6)]
    header = named["settingsHeader"]
    header_tabs = [named[f"settingsHeaderTab{i}"] for i in range(6)]
    assert _bounds(header) == (0, 0, window.width(), 72)
    assert _bounds(named["settingsBackButton"])[0:2] == (16, 8)
    assert _bounds(header_tabs[0])[0] >= 84
    assert _bounds(header_tabs[-1])[0] + header_tabs[-1].width() <= window.width()
    header_geometry = [_bounds(tab) for tab in header_tabs]
    assert not any(
        item.property("text") in ("Settings", "Manage parts & bags, train and activate models")
        for item in _walk(header)
    )
    assert loaders[0].property("item") is not None
    overview = loaders[0].property("item")
    assert _text(overview, "Camera")
    assert _text(overview, "Connected")
    assert _text(overview, "B1")
    assert _text(overview, "83 classes")
    assert _text(overview, "Release 1.2.0 · GUI version test")
    objects["status"].setProperty("bundleId", "B2")
    objects["status"].setProperty("modelClasses", 84)
    assert _text(overview, "B2")
    assert _text(overview, "84 classes")
    assert not any(loader.property("active") for loader in loaders[1:])
    # A quick tap requests that tab immediately, ahead of the normal preload order.
    page.setProperty("tabIndex", 5)
    assert loaders[5].property("active")
    assert not loaders[1].property("active")
    assert process_until(lambda: all(loader.property("item") is not None for loader in loaders))
    parts = loaders[1].property("item")
    parts.setProperty("query", "100-123")
    geometry = None
    for index in (1, 0, 4, 5, 3, 1):
        tab = header_tabs[index]
        point = tab.mapToScene(QPointF(tab.width() / 2, tab.height() / 2)).toPoint()
        QTest.mouseClick(window, Qt.LeftButton, pos=point)
        QTest.qWait(20)
        assert page.property("tabIndex") == index
        assert [_bounds(tab) for tab in header_tabs] == header_geometry
        item = loaders[index].property("item")
        current = (item.width(), item.height())
        geometry = geometry or current
        assert current == geometry == (window.width(), window.height() - 72)
        assert item.mapToScene(QPointF(0, 0)).y() == 72
    assert loaders[1].property("item") == parts
    assert parts.property("query") == "100-123"
    assert objects["models"].property("refreshes") == 1
    # The overview's shortcut still navigates through the loader boundary.
    overview = loaders[0].property("item")
    overview.openTab.emit("training")
    assert page.property("tabIndex") == 4
    header_tabs[5].forceActiveFocus()
    QTest.keyClick(window, Qt.Key_Return)
    assert page.property("tabIndex") == 5
    assert warnings == []


TRAINING = """
property var job: ({})
property var partsReady: []
property var partsShort: []
property int untaughtCount: 3
property bool online: true
property bool canStart: true
property bool capturesPending: false
property string offlineText: "Offline"
property string message: ""
"""


def test_training_lists_scroll_without_hiding_start_button(layout_ui):
    window, tab, objects, warnings = layout_ui(
        'Settings.TrainingTab { objectName: "subject"; anchors.fill: parent; anchors.topMargin: 136 }',
        {"training": TRAINING},
    )
    training = objects["training"]
    button = _text(tab, "Start training")
    initial_button = _bounds(button)
    training.setProperty(
        "partsReady",
        [
            dict(
                part_number=f"100-{i:03d}",
                description="A part with a rather long description for the station",
                images=24,
                kind="new",
            )
            for i in range(30)
        ],
    )
    QTest.qWait(30)
    assert _bounds(button) == initial_button
    x, y, width, height = _bounds(button)
    assert x >= 0 and x + width <= window.width()
    assert y >= 136 and y + height <= window.height()
    scroll = tab.findChild(QQuickItem, "trainingPartsScroll")
    flick = scroll.property("contentItem")
    assert flick.property("contentHeight") > flick.height()
    flick.setProperty("contentY", flick.property("contentHeight") - flick.height())
    QTest.qWait(20)
    last = _text(scroll, "✓ 100-029 A part with a rather long description for the station · 24 images · new")
    assert _bounds(last)[1] + last.height() <= _bounds(scroll)[1] + scroll.height() + 1

    job = dict(
        id="job1", status="running", statusText="Running", classes=[1, 2], progress=0.09, eta="10 h 20 min"
    )
    training.setProperty("job", job)
    QTest.qWait(20)
    progress_text = _text(tab, "9 % · approx. 10 h 20 min left")
    track = next(child for child in progress_text.parentItem().childItems() if child.height() == 12)
    initial_track = _bounds(track)
    for progress, eta in ((0.1, "9 h 59 min"), (0.99, "1 min"), (1.0, "-")):
        training.setProperty("job", dict(job, progress=progress, eta=eta))
        QTest.qWait(10)
        assert _bounds(track) == initial_track

    training.setProperty("job", dict(job, detail="Long training details. " * 300, cancellable=True))
    QTest.qWait(20)
    scroll = tab.findChild(QQuickItem, "trainingJobScroll")
    flick = scroll.property("contentItem")
    assert flick.property("contentHeight") > flick.height()
    flick.setProperty("contentY", flick.property("contentHeight") - flick.height())
    QTest.qWait(20)
    cancel = _text(scroll, "Cancel")
    assert _bounds(cancel)[1] >= _bounds(scroll)[1]
    assert _bounds(cancel)[1] + cancel.height() <= _bounds(scroll)[1] + scroll.height() + 1
    assert warnings == []


def test_info_button_opens_its_dialog_and_fits_the_heading(layout_ui):
    window, tab, _objects, warnings = layout_ui(
        'Settings.TrainingTab { objectName: "subject"; anchors.fill: parent; anchors.topMargin: 136 }',
        {"training": TRAINING},
    )
    button = tab.findChild(QQuickItem, "trainingInfoButton")
    x, y, w, h = _bounds(button)
    assert h == 56 and x + w <= 16 + 520 and y >= 136
    dialog = window.findChild(QObject, "trainingInfoButtonDialog")
    assert dialog is not None
    assert not dialog.property("visible")
    QTest.mouseClick(window, Qt.LeftButton, pos=QPointF(x + w / 2, y + h / 2).toPoint())
    assert process_until(lambda: dialog.property("visible"), 2)
    assert dialog.property("title") == "How does training work?"
    assert warnings == []


def test_model_badges_and_long_names_leave_actions_on_screen(layout_ui):
    window, tab, objects, warnings = layout_ui(
        'Settings.ModelsTab { objectName: "subject"; anchors.fill: parent; anchors.topMargin: 136 }',
        {
            "models": """
property var active: ({})
property var candidate: ({})
property var bundles: []
property var comparison: []
property bool busy: false
property string message: ""
property bool messageIsError: false
"""
        },
    )
    bundle = dict(
        id="bundle1",
        number="No. 123",
        label="A model with a very long name for part inspection " * 4,
        status="candidate",
        statusText="Candidate",
        active=False,
        factory=True,
        degradedCount=12,
        warnings=["Warning"] * 3,
        newClasses=list(range(20)),
        createdAt="2025-01-15 12:00",
        metrics=[],
        error="",
        hasReport=True,
    )
    models = objects["models"]
    models.setProperty("bundles", [bundle])
    models.setProperty("candidate", bundle)
    models.setProperty("comparison", [dict(key="Accuracy", candidate="95 %", active="92 %")])
    QTest.qWait(50)
    activate = _text(tab, "Activate")
    x, y, width, height = _bounds(activate)
    assert x >= 0 and x + width <= window.width()
    assert y >= 136 and y + height <= window.height()
    flow = _text(tab, "3 warnings").parentItem()
    assert len({child.y() for child in flow.childItems() if child.isVisible()}) > 1
    for item in _walk(tab):
        if item.property("text") == "Report" and item.isVisible():
            x, _, width, _ = _bounds(item)
            assert x >= 0 and x + width <= window.width()
    assert warnings == []


HOME = """
property string state: "nok"
property var selectedBag: ({id: "123", pNumber: 12, description: "Test bag"})
property var counts: []
property var resultLines: []
property var blockedParts: []
property var connection: ({state: "online", label: "Connected"})
property bool busy: false
property bool canStart: false
property string trafficState: "nok"
property string statusTitle: "BAG NOT OK"
property string faultDetail: ""
property string statusNote: ""
property int shotsUsed: 0
property int maxShots: 3
property string phaseText: ""
function setActive(active) {}
"""


@pytest.mark.parametrize(
    ("state", "list_name", "data_property"),
    [("nok", "homeResultsList", "resultLines"), ("blocked", "homeBlockedList", "blockedParts")],
)
def test_home_long_lists_remain_inside_panel_and_scroll_to_last_item(
    layout_ui, state, list_name, data_property
):
    window, page, objects, warnings = layout_ui(
        'Pages.HomePage { objectName: "subject"; anchors.fill: parent }',
        {"home": HOME, "app": "property bool testMode: false", "catalog": "property var bags: []"},
    )
    home = objects["home"]
    labels = [f"100-{i:03d} M3x6 cylinder head screw with a longer description" for i in range(25)]
    home.setProperty(
        data_property, [dict(text=f"missing: 1× {label}") for label in labels] if state == "nok" else labels
    )
    home.setProperty("state", state)
    QTest.qWait(50)
    view = page.findChild(QQuickItem, list_name)
    x, y, width, height = _bounds(view)
    assert height > 0 and y + height <= window.height()
    assert x + width <= window.width()
    assert view.property("interactive")
    assert view.property("contentHeight") > height
    QMetaObject.invokeMethod(view, "positionViewAtEnd")
    QTest.qWait(50)
    last_text = f"missing: 1× {labels[-1]}" if state == "nok" else f"• {labels[-1]}"
    last = _text(view, last_text)
    assert _bounds(last)[1] >= y
    assert _bounds(last)[1] + last.height() <= y + height + 1
    home.setProperty("state", "idle")
    QTest.qWait(20)
    home.setProperty("state", state)
    QTest.qWait(50)
    first_text = f"missing: 1× {labels[0]}" if state == "nok" else f"• {labels[0]}"
    first = _text(view, first_text)
    assert _bounds(first)[1] >= y
    assert _bounds(first)[1] + first.height() <= y + height + 1
    assert warnings == []


def test_home_without_bag_shows_prompt_inside_panel(layout_ui):
    window, page, objects, warnings = layout_ui(
        'Pages.HomePage { objectName: "subject"; anchors.fill: parent }',
        {"home": HOME, "app": "property bool testMode: false", "catalog": "property var bags: []"},
    )
    home = objects["home"]
    home.setProperty("selectedBag", {})
    home.setProperty("trafficState", "warn")
    home.setProperty("statusTitle", "PLEASE SELECT A BAG")
    home.setProperty("state", "nobag")
    QTest.qWait(50)
    prompt = page.findChild(QQuickItem, "homeNoBagPrompt")
    assert prompt.isVisible()
    for text in ("Please select a bag", "Select bag", "NO BAG SELECTED", "No bag selected"):
        x, y, width, height = _bounds(_text(page, text))
        assert x >= 0 and x + width <= window.width() and y + height <= window.height()
    assert warnings == []


def test_home_remove_bag_note_stays_inside_status_panel(layout_ui):
    window, page, objects, warnings = layout_ui(
        'Pages.HomePage { objectName: "subject"; anchors.fill: parent }',
        {"home": HOME, "app": "property bool testMode: false", "catalog": "property var bags: []"},
    )
    home = objects["home"]
    home.setProperty("trafficState", "warn")
    home.setProperty("statusTitle", "REMOVE BAG")
    home.setProperty(
        "statusNote",
        "Remove the bag. If this message stays on screen when the tray is empty, clean the plate.",
    )
    home.setProperty("state", "remove")
    QTest.qWait(50)
    note = page.findChild(QQuickItem, "homeStatusNote")
    assert note.isVisible()
    for item in (note, _text(page, "REMOVE BAG")):
        x, y, width, height = _bounds(item)
        assert x >= 0 and x + width <= window.width() and y + height <= window.height()
    assert warnings == []


def test_part_photo_pages_keep_thumbnail_dialog_and_footer_geometry(layout_ui):
    window, dialog, objects, warnings = layout_ui(
        'Dialogs.PartDetailDialog { objectName: "subject"; partId: 1 }',
        {
            "catalog": """
signal deleted(int id)
property int revision: 0
property bool deleting: false
property string deleteError: ""
function getPart(id) {return {part_number: "100-123", description: "Test part", trained: true, images: 9}}
function isPartNumberAvailable(part_number, id) {return true}
""",
            "partImages": """
property int classNumber: 1
property bool loading: false
property bool deleting: false
property string error: ""
property var items: []
property bool factory: false
function clear() {}
function prefetchPreviews(ids) {}
function fetchPreview(id) {}
""",
        },
    )
    images = objects["partImages"]
    QMetaObject.invokeMethod(dialog, "open")
    for count in (9, 11, 12, 15, 17, 1):
        images.setProperty("items", [dict(id=str(i), thumb="", detections=1) for i in range(count)])
        dialog.setProperty("imgPage", 0)
        QTest.qWait(40)
        grid = window.findChild(QQuickItem, "partPhotoGrid")
        slots = [child for child in grid.childItems() if child.property("at") is not None]
        initial_slots = [_bounds(slot) for slot in slots]
        assert len(slots) == 8
        initial_popup = (dialog.property("y"), dialog.property("height"))
        close = _text(dialog.property("contentItem"), "Close")
        initial_footer = _bounds(close)
        dialog.setProperty("imgPage", (count - 1) // 8)
        QTest.qWait(40)
        assert [_bounds(slot) for slot in slots] == initial_slots
        assert (dialog.property("y"), dialog.property("height")) == initial_popup
        assert _bounds(close) == initial_footer
        assert initial_footer[1] + close.height() <= window.height()
        photos = [
            child for slot in slots for child in slot.childItems() if child.property("label") is not None
        ]
        assert sum(photo.isVisible() for photo in photos) == (count - 1) % 8 + 1
    assert warnings == []


def test_model_warning_scroll_keeps_model_actions_visible(layout_ui):
    window, tab, objects, warnings = layout_ui(
        'Settings.ModelsTab { objectName: "subject"; anchors.fill: parent; anchors.topMargin: 136 }',
        {
            "models": """
property var active: ({})
property var candidate: ({})
property var bundles: []
property var comparison: []
property bool busy: false
property string message: ""
property bool messageIsError: false
"""
        },
    )
    bundle = dict(
        id="bundle1",
        number="No. 2",
        label="Candidate",
        status="candidate",
        statusText="Candidate",
        active=False,
        factory=False,
        degradedCount=0,
        warnings=[],
        newClasses=[],
        createdAt="",
        metrics=[],
        error="",
        hasReport=True,
    )
    models = objects["models"]
    models.setProperty("bundles", [bundle])
    models.setProperty("comparison", [dict(key="Accuracy", candidate="95 %", active="92 %")])
    for count in (1, 30, 100):
        texts = [f"Warning {i}: some classes could not be evaluated reliably." for i in range(count)]
        models.setProperty("candidate", dict(bundle, warnings=texts))
        QTest.qWait(40)
        scroll = tab.findChild(QQuickItem, "modelWarningsScroll")
        assert 0 < scroll.height() <= tab.height() / 4 + 1
        activate = _text(tab, "Activate")
        _, y, _, height = _bounds(activate)
        assert y >= _bounds(scroll)[1] + scroll.height()
        assert y + height <= window.height()
        flick = scroll.property("contentItem")
        if count > 1:
            assert flick.property("contentHeight") > flick.height()
        flick.setProperty("contentY", max(0, flick.property("contentHeight") - flick.height()))
        QTest.qWait(20)
        text = _text(scroll, "\n".join("• " + line for line in texts))
        assert _bounds(text)[1] + text.height() <= _bounds(scroll)[1] + scroll.height() + 1
    assert warnings == []
