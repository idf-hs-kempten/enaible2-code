import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from enaible2_gui.hardware.camera import CameraParams, DummyCamera
from enaible2_gui.hardware.frames import Frame, FrameBus
from enaible2_gui.hardware.trigger import (
    Calibration,
    Thresholds,
    TriggerError,
    TriggerLogic,
    TriggerStore,
    TriggerWorker,
    calibrate,
    measure,
    plate_median,
    small_green,
)


def plate(level=215, shape=(1536, 2048)):
    img = np.full((*shape, 3), 40, dtype=np.uint8)
    h, w = shape
    img[h // 6 : h * 5 // 6, w // 6 : w * 5 // 6] = level
    return img


def test_calibration_finds_plate_size_and_level():
    rgb = plate()
    cal = calibrate(rgb, "2024-05-02T12:00:00")
    assert cal.level == 215 and cal.threshold == 107
    assert cal.shape == (1536, 2048)
    assert cal.plate == (pytest.approx(1024, abs=8), pytest.approx(1365, abs=8))
    y0, _y1, x0, _x1 = cal.box
    assert abs(y0 - 256) <= 8 and abs(x0 - 341) <= 8
    g = small_green(rgb)
    assert g.dtype == np.uint8 and g.base is not None  # a view, no copy
    m = measure(rgb, cal)
    assert m.plate.found and np.count_nonzero(m.dark & m.window) == 0


def test_calibration_needs_the_empty_plate():
    rgb = plate()
    rgb[700:900, 900:1200] = 90  # a bag in the middle: the plate is not empty
    with pytest.raises(TriggerError, match="remove the bag"):
        calibrate(rgb)
    rgb = plate()
    rgb[600:1400, 1200:1900] = 60  # a large bag over the edge: no plate edges
    with pytest.raises(TriggerError, match="Plate"):
        calibrate(rgb)
    with pytest.raises(TriggerError):
        calibrate(np.zeros((1536, 2048, 3), np.uint8))  # lens cap / light off


def test_plate_found_after_it_moved():
    cal = calibrate(plate())
    moved = np.roll(plate(), (120, -150), axis=(0, 1))
    m = measure(moved, cal)
    assert m.plate.found and np.count_nonzero(m.dark & m.window) == 0
    assert abs(m.plate.y0 * 4 - (256 + 120)) <= 8 and abs(m.plate.x0 * 4 - (341 - 150)) <= 8


def test_dummy_bag_is_dark_share_above_threshold():
    cam = DummyCamera(Path("/nonexistent"))
    cam.open(CameraParams(fps=1000))
    empty = cam.grab(100)
    cal = calibrate(empty)
    logic = TriggerLogic(Thresholds())
    m = measure(empty, cal)
    assert logic.update(m.dark, m.window, m.plate.found).dark_pct == 0
    cam.set_object_present(True)
    m = measure(cam.grab(100), cal)
    r = logic.update(m.dark, m.window, m.plate.found)
    assert r.dark_pct > 10 and r.events == ("present",)


def test_plate_median_matches_numpy():
    g = np.random.default_rng(1).integers(0, 256, (101, 77), dtype=np.uint8)  # odd count
    assert plate_median(g) == np.median(g)


def test_thresholds_ranges():
    assert Thresholds().error() == "" and Thresholds().off_pct == 0.25
    assert "Bag" in Thresholds(0.05, 50).error()
    assert "Bag" in Thresholds(math.nan, 50).error()
    assert "Hand" in Thresholds(0.5, 96).error()


def test_empty_plate_and_bag_hysteresis():
    logic = TriggerLogic(Thresholds(bag_pct=1.0), empty_count=3)
    n = 10_000

    def mask(pct):
        m = np.zeros(n, bool)
        m[: int(pct * n / 100)] = True
        return m

    assert logic.update(mask(0.9)).state == "empty"
    assert logic.update(mask(1.1)).events == ("present",)
    for _ in range(5):  # between off (0.5 %) and on (1 %): stays a bag
        assert logic.update(mask(0.6)).events in ((), ("ready",))
    assert logic.present
    assert logic.update(mask(0.4)).events == ()
    assert logic.update(mask(0.4)).events == ()
    assert logic.update(mask(0.4)).events == ("gone",)


def test_hand_and_motion_block_the_start():
    logic = TriggerLogic(Thresholds(), start_count=5)
    n = 10_000
    bag = np.zeros(n, bool)
    bag[:1000] = True  # 10 %
    hand = np.zeros(n, bool)
    hand[:6000] = True  # 60 %
    assert logic.update(bag).events == ("present",)
    for _ in range(10):
        r = logic.update(hand)
    assert r.state == "hand" and not logic.ready
    r = logic.update(bag)
    assert r.state == "motion"  # D jumped by 50 points
    states = [logic.update(bag).state for _ in range(5)]
    assert states == ["waiting", "waiting", "waiting", "waiting", "ready"]


def test_inspection_watches_new_dark_pixels_only():
    logic = TriggerLogic(Thresholds(), abort_count=3)
    n = 10_000
    bag = np.zeros(n, bool)
    bag[:3000] = True  # a full bag: 30 %
    shaken = np.roll(bag, 1500)  # parts moved: 15 % new dark
    hand = bag.copy()
    hand[3000:9000] = True  # 60 % new dark
    logic.update(bag)
    logic.start_inspection()
    for _ in range(10):
        r = logic.update(shaken)
        assert r.state == "inspecting" and r.events == ()
    assert r.hand_pct == pytest.approx(15)
    assert [logic.update(hand).events for _ in range(4)] == [(), (), ("hand",), ()]
    logic.end_inspection()
    assert not logic.ready and logic.update(hand).state == "hand"


def test_store_roundtrip_and_tolerates_garbage(tmp_path):
    path = tmp_path / "trigger.json"
    store = TriggerStore(path)
    assert store.thresholds is None and store.calibration is None
    cal = Calibration(212.0, (928, 1660), (1536, 2048), "2024-05-02T12:00:00", (300, 1228, 400, 2060))
    store.save(thresholds=Thresholds(0.3, 60.0), calibration=cal)
    again = TriggerStore(path)
    assert again.thresholds == Thresholds(0.3, 60.0) and again.calibration == cal

    # older format (fixed window, no plate size): thresholds stay, calibrate again
    old = {"level": 217.0, "box": [331, 1140, 434, 1877], "shape": [1536, 2048], "at": "2024-05-02T13:59:14"}
    path.write_text(json.dumps({"thresholds": {"bag_pct": 0.8, "hand_pct": 50.0}, "calibration": old}))
    older = TriggerStore(path)
    assert older.thresholds == Thresholds(0.8, 50.0) and older.calibration is None

    path.write_text(json.dumps({"thresholds": {"bag_pct": 9, "hand_pct": 50}, "calibration": {"level": 1}}))
    bad = TriggerStore(path)
    assert bad.thresholds is None and bad.calibration is None
    path.write_text("{broken")
    assert TriggerStore(path).calibration is None


def make_worker(tmp_path, bus, events, readings=None, **kw):
    return TriggerWorker(
        bus,
        default_thresholds=Thresholds(),
        store=TriggerStore(tmp_path / "trigger.json"),
        on_event=events.append,
        on_reading=(readings.append if readings is not None else None),
        **kw,
    )


def publish(bus, rgb, seq):
    bus.publish(Frame(seq, time.monotonic(), rgb))


def test_worker_calibrates_once_then_keeps_stored_calibration(tmp_path):
    bus, events = FrameBus(), []
    worker = make_worker(tmp_path, bus, events)
    publish(bus, plate(), 1)
    assert worker.step().state == "empty"
    cal = worker.calibration
    assert cal is not None and TriggerStore(tmp_path / "trigger.json").calibration == cal

    # restart with a bag on the plate: the stored calibration is used, the bag is seen
    worker = make_worker(tmp_path, bus, events)
    bag = plate()
    bag[700:900, 900:1200] = 90
    publish(bus, bag, 2)
    assert worker.step().events == ("present",)
    assert worker.calibration == cal and events == ["present"]


def test_worker_button_calibrates_the_empty_plate_and_keeps_the_old_on_a_bag(tmp_path):
    bus, events, done = FrameBus(), [], []
    worker = make_worker(tmp_path, bus, events)
    publish(bus, plate(200), 1)
    worker.step()
    worker.request_calibration(lambda cal, err: done.append((cal, err)))
    publish(bus, plate(180), 2)
    worker.step()
    assert len(done) == 1 and done[0][1] == "" and done[0][0].level == 180
    assert worker.calibration.level == 180

    bag = plate(180)
    bag[600:1400, 1200:1900] = 60  # large bag over the edge
    worker.request_calibration(lambda cal, err: done.append((cal, err)))
    publish(bus, bag, 3)
    assert worker.step().events == ("present",)  # measured with the old calibration
    assert done[1][0] is None and "Plate" in done[1][1]
    assert worker.calibration.level == 180


def test_worker_without_calibration_reports_it_and_recovers(tmp_path):
    bus, events = FrameBus(), []
    worker = make_worker(tmp_path, bus, events)
    bag = plate()
    bag[600:1400, 1200:1900] = 60
    publish(bus, bag, 1)
    assert worker.step().state == "uncalibrated"
    assert events == ["uncalibrated"]
    publish(bus, bag, 2)
    assert worker.step().state == "uncalibrated"  # retried at most once a second
    worker._next_auto_calibration = 0.0
    publish(bus, plate(), 3)
    assert worker.step().state == "empty"
    assert events == ["uncalibrated", "calibrated"] and worker.calibration is not None


def test_worker_button_without_camera_gives_up(tmp_path, monkeypatch):
    import enaible2_gui.hardware.trigger as trigger

    monkeypatch.setattr(trigger, "CALIBRATION_WAIT_S", 0.0)
    bus, events, done = FrameBus(), [], []
    worker = make_worker(tmp_path, bus, events)
    worker.request_calibration(lambda cal, err: done.append((cal, err)))
    assert worker.step().state == "stale"
    assert done == [(None, "No camera image")]


def test_worker_ignores_stale_and_repeated_frames(tmp_path):
    bus, events = FrameBus(), []
    worker = make_worker(tmp_path, bus, events, stale_frame_s=0.5)
    bus.publish(Frame(1, time.monotonic() - 5, plate()))
    assert worker.step().state == "stale" and worker.calibration is None
    publish(bus, plate(), 2)
    assert worker.step() is not None
    assert worker.step() is None  # same frame again


def test_worker_thresholds_validated_and_stored(tmp_path):
    bus, events = FrameBus(), []
    worker = make_worker(tmp_path, bus, events)
    assert "Hand" in worker.set_thresholds(Thresholds(0.5, 20))
    assert worker.thresholds == Thresholds()
    assert worker.set_thresholds(Thresholds(1.0, 70)) == ""
    assert TriggerStore(tmp_path / "trigger.json").thresholds == Thresholds(1.0, 70)
    assert make_worker(tmp_path, bus, events).thresholds == Thresholds(1.0, 70)


def test_worker_live_readings_only_while_shown(tmp_path):
    bus, events, readings = FrameBus(), [], []
    worker = make_worker(tmp_path, bus, events, readings)
    publish(bus, plate(), 1)
    worker.step()
    assert readings == []
    worker.set_live(True)
    publish(bus, plate(), 2)
    worker.step()
    assert len(readings) == 1 and readings[0].level == 215


def test_worker_level_follows_drift_only_when_empty(tmp_path):
    bus, events = FrameBus(), []
    worker = make_worker(tmp_path, bus, events)
    publish(bus, plate(200), 1)
    worker.step()
    for seq in range(2, 60):
        publish(bus, plate(210), seq)
        worker.step()
    assert 200 < worker.calibration.level < 210
    stored = TriggerStore(tmp_path / "trigger.json").calibration
    assert stored.level == 200  # drift is not written; it catches up after a restart


@pytest.fixture
def dummy_station(qapp, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from enaible2_gui.config import AppConfig
    from enaible2_gui.qt.dispatch import init_dispatcher
    from enaible2_gui.services import Hardware, StationState

    init_dispatcher()
    monkeypatch.setattr("enaible2_gui.services.install_safety_hooks", lambda gpio: None)
    cfg = AppConfig(state_dir=str(tmp_path), camera={"backend": "dummy"}, gpio={"backend": "mock"})
    state = StationState()
    hardware = Hardware(cfg, state)
    yield SimpleNamespace(hardware=hardware, state=state)
    hardware.stop()


def test_system_tab_shows_live_values_saves_thresholds_and_calibrates(dummy_station, tmp_path):
    from conftest import process_until
    from enaible2_gui.controllers.settings_controllers import SystemController
    from enaible2_gui.hardware.trigger import Reading

    bus, events = FrameBus(), []
    worker = make_worker(tmp_path, bus, events)
    dummy_station.hardware.trigger = worker
    state = dummy_station.state
    system = SystemController(dummy_station)
    assert system.triggerAvailable and system.triggerState == "–"
    assert (system.bagThreshold, system.handThreshold) == ("0.5", "50")
    assert (system.bagDefault, system.handDefault) == ("0.5", "50")

    state.set_trigger_reading(Reading("hand", 61.234, 0.5, 61.234, 212.0))
    assert system.triggerState == "Waiting: hand in the picture"
    assert (system.triggerDark, system.triggerHand, system.triggerDelta) == ("61.23", "61.2", "0.50")
    assert system.triggerLevel == "212"
    assert system.triggerPlate == "–"
    state.set_trigger_reading(Reading("empty", 0.0, 0.0, 0.0, 212.0, plate_found=True, tilt_deg=-1.04))
    assert system.triggerState == "Empty" and system.triggerPlate == "found, tilt -1.0°"
    state.set_trigger_reading(Reading("unclear", 0.1, 0.0, 0.1, 212.0, plate_found=False))
    assert system.triggerState.startswith("Plate bright") and system.triggerPlate.startswith("edges covered")

    system.saveTriggerThresholds("0.3 %", "60")
    assert system.triggerMessage == "Thresholds saved." and not system.triggerMessageIsError
    assert worker.thresholds == Thresholds(0.3, 60) and system.bagThreshold == "0.3"
    system.saveTriggerThresholds("abc", "60")
    assert system.triggerMessageIsError and worker.thresholds == Thresholds(0.3, 60)

    system.setTriggerLive(True)
    system.calibrateTrigger()
    assert system.calibrating
    publish(bus, plate(), 1)
    worker.step()
    assert process_until(lambda: not system.calibrating, 2.0)
    assert system.triggerMessage == "Calibrated: brightness 215." and system.triggerCalibratedAt != "–"


def test_dummy_thresholds_are_editable_and_survive_restart(dummy_station):
    from enaible2_gui.controllers.settings_controllers import SystemController
    from enaible2_gui.services import Hardware, StationState

    hardware = dummy_station.hardware
    system = SystemController(dummy_station)
    assert not system.triggerAvailable
    assert (system.bagThreshold, system.handThreshold) == ("0.5", "50")
    assert (system.bagDefault, system.handDefault) == ("0.5", "50")
    assert (system.triggerDark, system.triggerHand, system.triggerDelta, system.triggerLevel) == ("–",) * 4
    system.saveTriggerThresholds("0.8", "65")
    assert not system.triggerMessageIsError
    assert (system.bagThreshold, system.handThreshold) == ("0.8", "65")
    system.saveTriggerThresholds("", "65")
    assert system.triggerMessageIsError
    assert hardware.trigger_thresholds == Thresholds(0.8, 65)
    restarted = Hardware(hardware.cfg, StationState())
    try:
        assert restarted.trigger is None  # manual dummy triggering is preserved
        assert restarted.trigger_thresholds == Thresholds(0.8, 65)
    finally:
        restarted.stop()


def test_calibration_save_failure_is_visible_and_can_be_retried(dummy_station, tmp_path, monkeypatch):
    from conftest import process_until
    from enaible2_gui.controllers.settings_controllers import SystemController

    bus = FrameBus()
    worker = make_worker(tmp_path, bus, [])
    dummy_station.hardware.trigger = worker
    system = SystemController(dummy_station)
    publish(bus, plate(200), 1)
    worker.step()
    saved = TriggerStore(tmp_path / "trigger.json").calibration

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr("enaible2_gui.hardware.trigger.atomic_write_text", fail_write)
        system.calibrateTrigger()
        publish(bus, plate(180), 2)
        worker.step()
        assert process_until(lambda: not system.calibrating)
    assert system.triggerMessageIsError and "not saved" in system.triggerMessage
    assert worker.calibration.level == 180  # remains active until a restart
    assert worker.store.calibration == saved
    assert TriggerStore(tmp_path / "trigger.json").calibration == saved

    system.calibrateTrigger()
    publish(bus, plate(180), 3)
    worker.step()
    assert process_until(lambda: not system.calibrating)
    assert not system.triggerMessageIsError and system.triggerMessage == "Calibrated: brightness 180."
    assert TriggerStore(tmp_path / "trigger.json").calibration == worker.calibration


def test_threshold_save_failure_keeps_previous_values(dummy_station, tmp_path, monkeypatch):
    from enaible2_gui.controllers.settings_controllers import SystemController

    def fail_write(*args, **kwargs):
        raise OSError("disk full")

    system = SystemController(dummy_station)
    system.saveTriggerThresholds("0.8", "65")
    worker = make_worker(tmp_path, FrameBus(), [])
    monkeypatch.setattr("enaible2_gui.hardware.trigger.atomic_write_text", fail_write)
    system.saveTriggerThresholds("1", "70")
    assert system.triggerMessageIsError and "saved" in system.triggerMessage
    assert dummy_station.hardware.trigger_thresholds == Thresholds(0.8, 65)
    assert worker.set_thresholds(Thresholds(1, 70))
    assert worker.thresholds == Thresholds(0.8, 65)
    assert worker.store.thresholds == Thresholds(0.8, 65)
    assert TriggerStore(tmp_path / "trigger.json").thresholds == Thresholds(0.8, 65)


def test_dummy_system_fields_accept_clicks_and_save_in_qml(dummy_station, qapp):
    import shiboken6
    from PySide6.QtCore import QPointF, Qt, QUrl
    from PySide6.QtGui import QInputMethodEvent
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickItem
    from PySide6.QtTest import QTest

    from conftest import process_until
    from enaible2_gui.controllers.settings_controllers import SystemController

    ui_dir = Path(__file__).resolve().parents[1] / "src" / "enaible2_gui" / "ui"
    engine = QQmlApplicationEngine()
    system = SystemController(dummy_station)
    engine.rootContext().setContextProperty("system", system)
    engine.addImportPath(str(ui_dir))
    warnings = []
    engine.warnings.connect(lambda errors: warnings.extend(e.toString() for e in errors))
    engine.loadData(
        b"""import QtQuick
        import QtQuick.Controls.Basic
        import "pages/settings" as Settings
        ApplicationWindow {
            visible: true; width: 1366; height: 768
            QtObject { id: app }
            Settings.SystemTab { objectName: "systemForm"; anchors.fill: parent }
        }""",
        QUrl.fromLocalFile(str(ui_dir / "trigger-test.qml")),
    )
    try:
        assert engine.rootObjects(), warnings
        window = engine.rootObjects()[0]
        window.requestActivate()
        fields = [window.findChild(QQuickItem, name) for name in ("triggerBagInput", "triggerHandInput")]
        assert process_until(lambda: all(f is not None and f.width() > 44 for f in fields))
        assert [f.property("text") for f in fields] == ["0.5", "50"]
        for field, value in zip(fields, ("0.8", "65"), strict=True):
            assert field.isEnabled()
            pos = field.mapToScene(QPointF(field.width() / 2, field.height() / 2)).toPoint()
            QTest.mouseClick(window, Qt.LeftButton, pos=pos)
            assert process_until(field.hasActiveFocus)
            QTest.keyClick(window, Qt.Key_A, Qt.ControlModifier)
            for character in value:
                QTest.keyClick(window, ord(character))
            assert field.property("text") == value
            QTest.keyClick(window, Qt.Key_X)
            assert field.property("text") == value
        # IME commits and pasted decimals use the same presentation.
        QTest.keyClick(window, Qt.Key_A, Qt.ControlModifier)
        commit = QInputMethodEvent()
        commit.setCommitString("65,5")
        qapp.sendEvent(window, commit)
        assert fields[1].property("text") == "65.5"
        QTest.keyClick(window, Qt.Key_Period)
        assert fields[1].property("text") == "65.5"  # no second decimal separator
        assert not window.findChild(QQuickItem, "triggerCalibrateButton").isEnabled()
        save = window.findChild(QQuickItem, "triggerSaveButton")
        assert save.isEnabled()
        pos = save.mapToScene(QPointF(save.width() / 2, save.height() / 2)).toPoint()
        QTest.mouseClick(window, Qt.LeftButton, pos=pos)
        assert process_until(lambda: system.triggerMessage == "Thresholds saved.")
        assert [f.property("text") for f in fields] == ["0.8", "65.5"]
        assert dummy_station.hardware.trigger_thresholds == Thresholds(0.8, 65.5)
        message = next(
            item for item in window.findChildren(QQuickItem) if item.property("text") == system.triggerMessage
        )
        form = window.findChild(QQuickItem, "systemForm")
        for invalid in (False, True):
            if invalid:
                system.saveTriggerThresholds("abc", "65")
                assert system.triggerMessageIsError
            assert message.isVisible() and message.property("text")
            form.setVisible(False)
            assert system.triggerMessage == "" and not system.triggerMessageIsError
            assert message.property("text") == ""
            form.setVisible(True)
            assert not message.isVisible()
    finally:
        for window in engine.rootObjects():
            window.close()
        shiboken6.delete(engine)
    assert not warnings
