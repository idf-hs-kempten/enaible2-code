from pathlib import Path

import pytest
import shiboken6
from enaible2_core.station.config import TeachSettings
from PySide6.QtCore import Q_ARG, QMetaObject, QObject, QPointF, Qt, QUrl
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtTest import QTest

from conftest import process_until, review_all
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.controllers import CaptureController, CatalogController
from enaible2_gui.fonts import register_fonts
from enaible2_gui.qt.camera_image import CameraImageProvider
from test_settings_wizard import station as station

UI = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"


@pytest.fixture
def wizard_ui(station, tmp_path):
    register_fonts()
    repo = SqliteRepository(tmp_path / "wizard.db")
    catalog = CatalogController(repo, station.state)
    capture = CaptureController(station, catalog)
    engine = QQmlApplicationEngine()
    engine.addImportPath(str(UI))
    engine.addImageProvider("camera", CameraImageProvider(station.hardware.bus))
    engine.rootContext().setContextProperty("catalog", catalog)
    engine.rootContext().setContextProperty("capture", capture)
    warnings = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.loadData(
        b"""
import QtQuick
import QtQuick.Controls.Basic
import Bps
ApplicationWindow {
    visible: true; width: 1366; height: 768
    property real keyboardInset: 0
    StackView { id: stack; objectName: "stack"; anchors.fill: parent
        initialItem: Rectangle { color: Theme.color.bg }
        pushEnter: Transition {} pushExit: Transition {}
        popEnter: Transition {} popExit: Transition {}
        Component.onCompleted: Router.stack = stack
    }
    function openWizard(name, props) { stack.push(Qt.resolvedUrl("pages/" + name + ".qml"), props); }
}
""",
        QUrl.fromLocalFile(str(UI / "wizard-navigation-test.qml")),
    )
    assert engine.rootObjects(), warnings
    window = engine.rootObjects()[0]
    stack = window.findChild(QObject, "stack")

    def load(name, props=None):
        assert QMetaObject.invokeMethod(
            window, "openWizard", Q_ARG("QVariant", name), Q_ARG("QVariant", props or {})
        )
        QTest.qWait(50)
        assert stack.property("depth") == 2, warnings
        return window, stack, stack.property("currentItem"), capture, repo

    yield load
    if capture.active:
        capture.abort()
    window.close()
    shiboken6.delete(engine)
    shiboken6.delete(catalog)
    repo._conn.close()
    assert warnings == []


def _walk(item):
    yield item
    for child in item.childItems():
        yield from _walk(child)


def _click(window, item):
    point = item.mapToScene(QPointF(item.width() / 2, item.height() / 2)).toPoint()
    QTest.mouseClick(window, Qt.LeftButton, pos=point)
    QTest.qWait(20)


def _bounds(item):
    point = item.mapToScene(QPointF(0, 0))
    return point.x(), point.y(), item.width(), item.height()


def test_review_requires_decoded_preview_and_can_reload_it(wizard_ui, station, monkeypatch):
    window, _, page, capture, _ = wizard_ui("NewPartWizard")
    page.setProperty("part_number", "100-904")
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    _click(window, named["wizardNext"])
    _click(window, named["wizardNext"])
    get_bytes = station.client.get_bytes

    def unavailable(_):
        raise OSError("preview unavailable")

    monkeypatch.setattr(station.client, "get_bytes", unavailable)
    capture.capturePlacement()
    assert process_until(lambda: capture.reviewing)
    QTest.qWait(30)
    confirm = named["reviewConfirm"]
    retry = named["reviewRetryPreview"]
    assert not confirm.property("enabled") and retry.isVisible()
    _click(window, confirm)
    assert capture.confirmedTotal == 0
    monkeypatch.setattr(station.client, "get_bytes", get_bytes)
    _click(window, retry)
    assert process_until(lambda: confirm.property("enabled"))
    _click(window, confirm)
    assert capture.confirmedTotal == 1


def test_teaching_navigation_keeps_images_and_saves_without_description(wizard_ui):
    window, stack, page, capture, repo = wizard_ui("NewPartWizard")
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    back, following = named["wizardBack"], named["wizardNext"]
    baseline = _bounds(back), _bounds(following)
    assert baseline == ((24, 8, 180, 56), (1162, 8, 180, 56))
    assert back.property("text") == "Cancel" and not following.property("enabled")
    page.setProperty("part_number", "100-900")
    assert following.property("enabled")
    _click(window, following)
    assert page.property("step") == 1 and capture.active
    assert capture.description == ""
    number = capture.classNumber
    cards = [named[f"teachGuideCard{i}"] for i in range(4)]
    for card in cards:
        x, y, width, height = _bounds(card)
        assert x >= 0 and y >= 72 and x + width <= window.width()
        assert y + height <= window.height()
        for text in _walk(card):
            if isinstance(text.property("text"), str) and text.isVisible():
                tx, ty, tw, th = _bounds(text)
                assert tx >= x and ty >= y
                assert tx + tw <= x + width + 1 and ty + th <= y + height + 1
    texts = [item.property("text") for item in _walk(cards[1])]
    assert "Put each sample into a bag of its own." in texts
    window.setProperty("keyboardInset", 346)
    assert (_bounds(back), _bounds(following)) == baseline
    window.setProperty("keyboardInset", 0)
    _click(window, following)
    assert page.property("step") == 2 and not following.property("enabled")
    capture.capturePlacement()
    # Back stays usable during a series, but only leaves after a confirmation.
    assert capture.running and back.property("enabled")
    _click(window, back)
    leave = next(obj for obj in window.findChildren(QObject) if obj.property("title") == "Cancel teach-in?")
    assert leave.property("opened") and page.property("step") == 2 and capture.active
    keep = next(
        item
        for item in _walk(leave.property("contentItem"))
        if item.property("text") == "Cancel" and item.metaObject().className().startswith("AppButton")
    )
    _click(window, keep)
    assert page.property("step") == 2 and capture.active and capture.classNumber == number
    assert process_until(lambda: not capture.running)
    assert back.property("enabled") and back.property("opacity") == 1.0
    assert capture.reviewing
    review_id = capture.reviewItem["id"]
    _click(window, back)
    assert page.property("step") == 1 and following.property("enabled")
    _click(window, following)
    assert page.property("step") == 2 and capture.reviewItem["id"] == review_id
    review_all(capture)
    assert capture.placementDone and following.property("enabled")
    taken = capture.taken
    _click(window, back)
    _click(window, back)
    assert page.property("step") == 0 and back.property("text") == "Cancel"
    assert capture.taken == taken and capture.classNumber == number
    # A changed part number must not silently discard the session when returning to the details.
    page.setProperty("part_number", "100-901")
    _click(window, following)
    dialog = next(
        obj for obj in window.findChildren(QObject) if obj.property("title") == "Change part number?"
    )
    assert dialog.property("opened") and capture.classNumber == number
    cancel = next(
        item
        for item in _walk(dialog.property("contentItem"))
        if item.property("text") == "Cancel" and item.metaObject().className().startswith("AppButton")
    )
    _click(window, cancel)
    page.setProperty("part_number", "100-900")
    _click(window, following)
    _click(window, following)
    assert page.property("step") == 2 and capture.taken == taken
    while not capture.allDone:
        _click(window, following)
        capture.capturePlacement()
        review_all(capture)
    _click(window, following)
    assert page.property("step") == 3
    assert back.property("text") == "Back" and following.property("text") == "Save"
    _click(window, back)
    assert page.property("step") == 2 and capture.allDone
    _click(window, following)
    assert (_bounds(back), _bounds(following)) == baseline
    _click(window, following)
    assert stack.property("depth") == 1
    part = repo.get_part(number)
    assert part.part_number == "100-900" and part.description == "" and part.images == 12


@pytest.mark.parametrize("editing", [False, True])
def test_bag_top_navigation_preserves_selection_and_saves(wizard_ui, editing):
    props = {"editBagId": "1001"} if editing else {}
    window, stack, page, _, repo = wizard_ui("NewBagWizard", props)
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    back, following = named["wizardBack"], named["wizardNext"]
    baseline = _bounds(back), _bounds(following)
    assert back.property("text") == "Cancel" and following.property("text") == "Next"
    if not editing:
        assert not following.property("enabled")
        page.setProperty("articleNumberText", "12345678")
        page.setProperty("pNumberText", "999")
    page.setProperty("bagDesc", "")
    _click(window, following)
    assert page.property("step") == 1 and back.property("text") == "Back"
    page.setProperty("selected", {"0": 2})
    _click(window, following)
    assert page.property("step") == 2 and following.property("text") == "Save"
    _click(window, back)
    assert page.property("step") == 1 and page.property("total") == 2
    _click(window, back)
    assert page.property("step") == 0 and back.property("text") == "Cancel"
    window.setProperty("keyboardInset", 346)
    assert (_bounds(back), _bounds(following)) == baseline
    _click(window, following)
    _click(window, following)
    _click(window, following)
    assert stack.property("depth") == 1
    bag = repo.get_bag("1001" if editing else "12345678")
    assert bag.description == "" and bag.parts[0].class_number == 0 and bag.parts[0].qty == 2
    assert bag.p_number == (1 if editing else 999)


@pytest.mark.parametrize("adding", [False, True])
def test_pending_confirmed_discard_blocks_advancing_until_image_is_replaced(wizard_ui, station, adding):
    old = set(station.fake.add_captures(0, 4, prefix="saved")) if adding else set()
    props = {"addPartId": 0} if adding else {}
    window, stack, page, capture, repo = wizard_ui("NewPartWizard", props)
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    following, back = named["wizardNext"], named["wizardBack"]
    more = next(item for item in _walk(page) if item.property("text") == "Capture more images")
    if not adding:
        page.setProperty("part_number", "100-902")
        _click(window, following)
        _click(window, following)
    assert process_until(lambda: capture.readyToCapture)
    number = capture.classNumber
    capture.capturePlacement()
    review_all(capture)
    assert capture.placementDone and following.property("enabled")
    current = capture.exemplar, capture.placement
    unwanted = capture.placementCaptures[0]["id"]
    station.fake.down = True
    try:
        capture.discard(unwanted)
        assert not capture.placementDone
        assert not following.property("enabled") and back.property("enabled")
        assert not more.isVisible()
        capture.nextPlacement()  # Controller guard also rejects calls outside the UI.
        _click(window, following)
        assert (capture.exemplar, capture.placement) == current and page.property("step") == 2
    finally:
        station.fake.down = False
        capture._cleanup._wake.set()
    assert process_until(lambda: capture.placementCount == capture.imagesPerPlacement - 1)
    assert not capture.placementDone and not more.isVisible()
    # Adding images may finish with a partial series once deletion has completed.
    assert following.property("enabled") == adding
    capture.capturePlacement()
    review_all(capture)
    assert capture.placementDone and following.property("enabled")
    assert more.isVisible() == adding
    while not capture.allDone:
        _click(window, following)
        capture.capturePlacement()
        review_all(capture)
    _click(window, following)
    assert page.property("step") == 3
    summary = named["captureSummary"].property("text")
    if adding:
        assert f"Add {capture.imagesTotal - capture.partImagesTotal} more images before training." in summary
        assert "start training" not in summary
    else:
        assert "start training under Settings → Training" in summary
    _click(window, following)
    assert stack.property("depth") == 1
    assert repo.get_part(number).images == (len(old) + 3 if adding else capture.teach.images_total)
    assert unwanted not in station.fake.captures and old <= set(station.fake.captures)


@pytest.mark.parametrize("adding", [False, True])
@pytest.mark.parametrize("discard", [False, True])
def test_review_counter_does_not_move_actions(wizard_ui, station, adding, discard):
    station.fake.config = station.fake.config.model_copy(
        update={"teach": TeachSettings(exemplars=2, placements=2, shake_cycles=1, images_during_shake=5)}
    )
    station.monitor.refresh(catalog=False, captures=False)
    assert process_until(lambda: station.state.station_config.teach.images_per_placement == 7)
    props = {"addPartId": 0} if adding else {}
    window, _, page, capture, _ = wizard_ui("NewPartWizard", props)
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    if not adding:
        page.setProperty("part_number", "100-903")
        _click(window, named["wizardNext"])
        _click(window, named["wizardNext"])
    assert process_until(lambda: capture.readyToCapture)
    capture.capturePlacement()
    assert process_until(lambda: not capture.running)
    assert capture.placementCount == 7 and capture.reviewing
    QTest.qWait(20)
    status = named["reviewStatus"]
    actions = named["reviewConfirm"], named["reviewDiscard"]
    # Captures may finish before Qt has laid out the first review frame.
    assert process_until(lambda: all(button.width() >= 44 for button in actions))
    baseline = tuple(_bounds(button) for button in actions)
    while capture.reviewing:
        action = actions[1 if discard else 0]
        # Preview decoding and deletion finish asynchronously; click only once the
        # action for the current image is enabled, rather than assuming 20 ms suffices.
        assert process_until(lambda action=action: action.property("enabled"))
        assert tuple(_bounds(button) for button in actions) == baseline
        assert status.property("lineCount") == 1
        assert status.height() >= status.property("contentHeight")
        previous_id = capture.reviewItem["id"]
        _click(window, action)
        assert process_until(lambda previous_id=previous_id: capture.reviewItem.get("id") != previous_id)
        QTest.qWait(20)


def test_back_during_a_series_aborts_after_confirmation(wizard_ui, station):
    window, stack, page, capture, _ = wizard_ui("NewPartWizard")
    named = {item.objectName(): item for item in _walk(page) if item.objectName()}
    back, following = named["wizardBack"], named["wizardNext"]
    page.setProperty("part_number", "100-905")
    _click(window, following)
    _click(window, following)
    assert page.property("step") == 2
    station.fake.down = True  # the workstation is gone: the uploads hang in their retries
    capture.capturePlacement()
    assert capture.running and back.property("enabled")
    _click(window, back)
    leave = next(obj for obj in window.findChildren(QObject) if obj.property("title") == "Cancel teach-in?")
    assert leave.property("opened") and capture.running
    discard = next(
        item for item in _walk(leave.property("contentItem")) if item.property("text") == "Cancel and delete"
    )
    _click(window, discard)
    assert stack.property("depth") == 1
    assert not capture.active and not capture.running
