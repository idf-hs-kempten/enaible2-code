from types import SimpleNamespace

import pytest
from enaible2_core.station.api import (
    CatalogOut,
    ConfigOut,
    CountLine,
    DetectionOut,
    HealthOut,
    ShotResult,
)
from enaible2_core.station.config import (
    InspectionSettings,
    ShakerSettings,
    StationConfig,
)

from conftest import process_until
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.client.fake_server import default_classes
from enaible2_gui.core.inspection import Outcome
from enaible2_gui.core.monitor import Snapshot
from enaible2_gui.qt.dispatch import init_dispatcher


class Clock:
    t = 1000.0

    def __call__(self):
        return self.t


class FakeRunner:
    def __init__(self, args):
        self.args = args
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


def ready_snapshot(config=None, classes=None):
    return Snapshot(
        connection="online",
        ever_online=True,
        health=HealthOut(service="inference", status="ready", ready=True, bundle_id="b1"),
        catalog=CatalogOut(bundle_id="b1", classes=classes if classes is not None else default_classes()),
        config=ConfigOut(config=config or StationConfig(), config_hash="x") if config else None,
    )


@pytest.fixture
def env(qapp, tmp_path):
    from enaible2_gui.controllers.home_controller import HomeController
    from enaible2_gui.services import StationState

    init_dispatcher()
    repo = SqliteRepository(tmp_path / "c.db")
    state = StationState()
    state.set_camera("connected", "dummy")
    runners, lights = [], []
    clock = Clock()

    def factory(*args):
        r = FakeRunner(args)
        runners.append(r)
        return r

    home = HomeController(
        repo,
        state,
        runner_factory=factory,
        set_lights=lights.append,
        startup_grace_s=60,
        fault_hold_s=10,
        clock=clock,
    )
    # No bag is selected after a start; the tests select one like a user.
    home.selectBag(_first_bag(repo).id)
    yield home, state, runners, lights, clock, repo
    home.shutdown()
    repo._conn.close()


def _first_bag(repo):
    return next(b for b in repo.list_bags() if b.p_number is not None)


def finish(home, runners, outcome):
    _bag_label, _bom, _plan, _cfg, _progress, done = runners[-1].args
    done(outcome)
    process_until(lambda: not home.busy)


def reject_result(bom):
    first = bom[0].class_id
    return ShotResult(
        inspection_id="x" * 32,
        shot_index=1,
        kind="shake",
        decision="reject",
        reason="final-reject",
        accept_at=0.9,
        final_at=0.8,
        shots_used=2,
        max_shots=5,
        count_ok=False,
        n_detections=3,
        count_lines=[
            CountLine(
                class_id=first,
                part_number="100-001",
                description="M3x6 cylinder head screw",
                expected=bom[0].qty,
                actual=bom[0].qty - 1,
                missing=1,
            )
        ],
        foreign=1,
    )


def test_starting_then_idle_then_ok_then_idle(env):
    home, state, runners, lights, _clock, _ = env
    assert home.state == "starting" and lights[-1] == "busy"
    state.set_snapshot(ready_snapshot())
    assert home.state == "idle" and lights[-1] == "off"
    home.startInspection()
    assert home.state == "checking" and home.busy and lights[-1] == "busy"
    bom = runners[-1].args[1]
    assert all(isinstance(line.class_id, int) for line in bom)  # class numbers, not part numbers
    finish(home, runners, Outcome("ok", shots_used=2, max_shots=5))
    assert home.state == "ok" and lights[-1] == "ok"
    state.set_presence(True)
    state.set_presence(False)  # bag taken off
    process_until(lambda: home.state == "idle")
    assert home.state == "idle"


def test_nok_shows_what_is_wrong(env):
    home, state, runners, lights, _clock, _ = env
    state.set_snapshot(ready_snapshot())
    home.startInspection()
    bom = runners[-1].args[1]
    finish(home, runners, Outcome("nok", result=reject_result(bom)))
    assert home.state == "nok" and lights[-1] == "nok"
    texts = [line["text"] for line in home.resultLines]
    assert "missing: 1× 100-001 M3x6 cylinder head screw" in texts
    assert "1 unknown part" in texts


def test_counts_use_final_soll_ist_instead_of_previous_result_or_last_image(env):
    home, state, runners, lights, _clock, _ = env
    state.set_snapshot(ready_snapshot())
    home.startInspection()
    bom = runners[-1].args[1]
    finish(home, runners, Outcome("nok", result=reject_result(bom)))
    assert home.counts[0]["match"] is False

    home.startInspection()
    assert all(row["match"] is None for row in home.counts)
    final = reject_result(bom).model_copy(
        update={
            "decision": "accept",
            "reason": "final-accept",
            "foreign": 0,
            "count_lines": [
                CountLine(class_id=line.class_id, expected=line.qty, actual=line.qty) for line in bom
            ],
            "count_ok": False,
            "n_detections": 1,
            "detections": [
                DetectionOut(box_xywh=(0, 0, 10, 10), superclass="screw", score=0.9, class_id=9999)
            ],
        }
    )
    finish(home, runners, Outcome("ok", result=final))
    assert home.state == "ok" and home.trafficState == "ok" and lights[-1] == "ok"
    assert [(row["expected"], row["actual"]) for row in home.counts] == [(line.qty, line.qty) for line in bom]
    assert all(row["match"] is True for row in home.counts)
    assert home.resultLines == []


def test_fault_is_never_nok_and_recovers(env):
    home, state, runners, lights, clock, _ = env
    state.set_snapshot(ready_snapshot())
    home.startInspection()
    finish(home, runners, Outcome("fault", detail="No connection"))
    assert home.state == "fault" and lights[-1] == "fault"
    assert home.resultLines == [] and "No connection" in home.faultDetail
    assert home.statusTitle == "FAULT"
    clock.t += 11
    home.refresh()
    assert home.state == "idle"


def test_backend_loss_is_fault_and_recovery(env):
    home, state, _runners, lights, _clock, _ = env
    state.set_snapshot(ready_snapshot())
    state.set_snapshot(
        Snapshot(connection="offline", ever_online=True, error="refused", catalog=state.snapshot.catalog)
    )
    assert home.state == "fault" and lights[-1] == "fault"
    state.set_snapshot(ready_snapshot())
    assert home.state == "idle" and lights[-1] == "off"


def test_never_reached_is_starting_then_fault_after_grace(env):
    home, state, _runners, _lights, clock, _ = env
    state.set_snapshot(Snapshot(connection="offline", error="refused"))
    assert home.state == "starting"
    assert home.faultDetail == ""
    clock.t += 61
    home.refresh()
    assert home.state == "fault"
    assert home.faultDetail == "refused"


def test_backend_startup_details_are_hidden(env):
    home, state, *_ = env
    state.set_snapshot(
        Snapshot(
            connection="online",
            ever_online=True,
            health=HealthOut(
                service="inference", status="starting", ready=False, detail="Loading weights /tmp/model"
            ),
        )
    )
    assert home.state == "starting"
    assert home.faultDetail == ""


def test_training_shows_connected_not_connecting(env):
    home, state, *_ = env
    state.set_snapshot(
        Snapshot(
            connection="online",
            ever_online=True,
            health=HealthOut(
                service="inference", status="starting", ready=False, inspection_blocked="training"
            ),
        )
    )
    assert home.connection == {"state": "online", "label": "Connected"}


def test_camera_startup_details_are_hidden(env):
    home, state, *_ = env
    state.set_camera("connecting", "")
    state.set_snapshot(ready_snapshot())
    assert home.state == "starting"
    assert home.faultDetail == ""


def test_camera_fault(env):
    home, state, *_ = env
    state.set_snapshot(ready_snapshot())
    state.set_camera("reconnecting", "unplugged")
    assert home.state == "fault" and "Camera" in home.faultDetail
    state.set_camera("connected", "pyspin")
    assert home.state == "idle"


def test_untrained_bag_is_blocked(env):
    home, state, runners, _lights, _clock, repo = env
    bag = repo.list_bags()[0]
    home.selectBag(bag.id)
    first = bag.parts[0].class_number
    classes = [c for c in default_classes() if c.class_id != first]
    state.set_snapshot(ready_snapshot(classes=classes))
    assert home.state == "blocked" and not home.canStart
    assert home.blockedParts and home.blockedParts[0].startswith(repo.get_part(first).part_number)
    home.startInspection()
    assert not runners


def test_server_unknown_classes_blocked(env):
    home, state, runners, *_ = env
    state.set_snapshot(ready_snapshot())
    home.startInspection()
    finish(home, runners, Outcome("blocked", unknown_classes=[3]))
    assert home.state == "blocked"


def place_bag(state):
    state.set_presence(True)
    state.trigger_event("ready")


def test_auto_trigger_starts_on_ready_not_on_presence(env):
    home, state, runners, *_ = env
    cfg = StationConfig(inspection=InspectionSettings(auto_trigger=True))
    state.set_snapshot(ready_snapshot(config=cfg))
    state.set_presence(False)
    state.set_presence(True)
    process_until(lambda: False, 0.1)
    assert runners == []  # hand still in view: no start yet
    state.trigger_event("ready")
    assert len(runners) == 1
    finish(home, runners, Outcome("ok"))
    # still lying there (hand touched it again): no second inspection until removed
    state.trigger_event("ready")
    assert len(runners) == 1


def test_bag_left_after_choosing_another_bag_shows_remove_not_ready(env):
    home, state, runners, lights, _clock, repo = env
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)
    place_bag(state)
    finish(home, runners, Outcome("ok"))
    assert home.state == "ok"
    other = [b for b in repo.list_bags() if b.p_number is not None][1]
    home.selectBag(other.id)
    assert home.state == "remove" and home.statusTitle == "REMOVE BAG"
    assert "Remove the bag" in home.statusNote and lights[-1] == "busy" and home.trafficState == "warn"
    state.trigger_event("ready")
    assert len(runners) == 1  # not armed: no second start on the same bag
    state.set_presence(False)
    assert home.state == "idle" and home.statusNote == ""
    place_bag(state)
    assert len(runners) == 2


def test_failed_inspection_asks_to_take_the_bag_off(env):
    home, state, runners, _lights, clock, _repo = env
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)
    place_bag(state)
    finish(home, runners, Outcome("fault", detail="Timeout"))
    assert home.state == "fault"
    clock.t += 11
    home.refresh()
    assert home.state == "remove"


def test_uncalibrated_trigger_is_shown_not_ready(env):
    home, state, _runners, lights, *_ = env
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)
    state.trigger_event("uncalibrated")
    assert home.state == "noplate" and home.statusTitle == "TRIGGER NOT READY"
    assert "Empty the bag tray" in home.statusNote and lights[-1] == "busy"

    state.trigger_event("calibrated")
    assert home.state == "idle"
    state.set_snapshot(
        ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=False)))
    )
    state.trigger_event("uncalibrated")
    assert home.state == "idle"  # without the auto trigger the trigger does not matter


def test_ready_without_bag_or_auto_trigger_does_not_start(env):
    _home, state, runners, *_ = env
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)
    state.trigger_event("ready")
    assert runners == []
    state.set_snapshot(
        ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=False)))
    )
    place_bag(state)
    assert runners == []


def auto(state):
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)


def test_bag_placed_before_its_type_is_selected_starts_after_the_selection(env):
    home, state, runners, _lights, _clock, repo = env
    home.selectBag("")
    auto(state)
    place_bag(state)
    assert home.state == "nobag" and runners == []
    home.selectBag(_first_bag(repo).id)
    assert len(runners) == 1
    finish(home, runners, Outcome("ok"))
    home.refresh()
    assert len(runners) == 1  # once per bag


def test_bag_placed_while_the_station_is_not_ready_starts_afterwards(env):
    home, state, runners, *_ = env
    state.set_presence(False)
    place_bag(state)
    assert home.state == "starting" and runners == []
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    assert len(runners) == 1


def test_bag_moved_or_taken_off_before_the_selection_does_not_start(env):
    home, state, runners, _lights, _clock, repo = env
    home.selectBag("")
    auto(state)
    place_bag(state)
    state.trigger_reading = SimpleNamespace(state="hand")
    home.selectBag(_first_bag(repo).id)
    assert runners == []  # a hand is in view: the trigger reports ``ready`` again
    state.trigger_reading = SimpleNamespace(state="ready")
    state.trigger_event("ready")
    assert len(runners) == 1
    finish(home, runners, Outcome("ok"))
    state.set_presence(False)
    home.selectBag("")
    place_bag(state)
    state.set_presence(False)
    home.selectBag(_first_bag(repo).id)
    assert len(runners) == 1


def test_next_bag_placed_during_the_inspection_starts_after_the_discarded_verdict(env):
    home, state, runners, *_ = env
    auto(state)
    place_bag(state)
    state.set_presence(False)
    place_bag(state)
    assert len(runners) == 1
    done = runners[-1].args[5]
    done(Outcome("ok"))
    assert process_until(lambda: len(runners) == 2)
    assert home.state == "checking"


def test_bag_left_by_the_teach_in_is_to_be_removed_not_inspected(env):
    home, state, runners, *_ = env
    auto(state)
    home.setActive(False)  # settings open, a part is taught
    place_bag(state)
    home.refresh()
    assert runners == []
    home.setActive(True)
    assert home.state == "remove" and runners == []
    state.set_presence(False)
    assert home.state == "idle"
    place_bag(state)
    assert len(runners) == 1


def test_hand_aborts_inspection_and_restarts_when_gone(env):
    home, state, runners, *_ = env
    calls = []
    home._on_inspection = calls.append
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)
    place_bag(state)
    assert len(runners) == 1 and calls == [True]
    state.trigger_event("hand")
    assert runners[0].cancelled
    finish(home, runners, Outcome("cancelled"))
    assert home.state == "idle" and calls == [True, False]
    # bag still there, hand gone again: new inspection without taking the bag off
    state.trigger_event("ready")
    assert len(runners) == 2 and calls == [True, False, True]


def test_hand_without_inspection_or_after_verdict_changes_nothing(env):
    home, state, runners, *_ = env
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.trigger_event("hand")
    assert runners == [] and home.state == "idle"
    state.set_presence(False)
    place_bag(state)
    state.trigger_event("hand")
    finish(home, runners, Outcome("ok"))  # verdict came before the cancel took effect
    assert home.state == "ok"
    state.trigger_event("ready")
    assert len(runners) == 1


@pytest.mark.parametrize("kind", ["ok", "nok"])
@pytest.mark.parametrize("hand", [False, True])
def test_a_verdict_arriving_after_removal_is_discarded(env, kind, hand):
    home, state, runners, lights, *_ = env
    state.set_snapshot(ready_snapshot(config=StationConfig(inspection=InspectionSettings(auto_trigger=True))))
    state.set_presence(False)
    place_bag(state)
    if hand:
        state.trigger_event("hand")
    state.set_presence(False)
    finish(home, runners, Outcome(kind))  # the answer was already on its way
    assert home.state == "idle" and lights[-1] == "off"
    place_bag(state)
    assert len(runners) == 2  # the next bag gets its own inspection
    finish(home, runners, Outcome("ok"))
    assert home.state == "ok"


def test_a_held_verdict_ends_when_the_next_bag_is_placed(env):
    home, state, runners, *_ = env
    cfg = StationConfig(inspection=InspectionSettings(auto_trigger=True, result_hold_s=60))
    state.set_snapshot(ready_snapshot(config=cfg))
    state.set_presence(False)
    place_bag(state)
    finish(home, runners, Outcome("ok"))
    state.set_presence(False)
    assert home.state == "ok"  # held
    state.set_presence(True)
    assert home.state == "idle"
    state.trigger_event("ready")
    assert len(runners) == 2


def test_removing_bag_cancels_inspection_and_rearms_trigger(env):
    home, state, runners, *_ = env
    cfg = StationConfig(inspection=InspectionSettings(auto_trigger=True))
    state.set_snapshot(ready_snapshot(config=cfg))
    state.set_presence(False)
    place_bag(state)
    assert len(runners) == 1
    state.set_presence(False)
    assert runners[0].cancelled
    finish(home, runners, Outcome("cancelled"))
    assert home.state == "idle"
    place_bag(state)
    assert len(runners) == 2


def test_result_hold_timeout(env):
    home, state, runners, _lights, clock, _ = env
    cfg = StationConfig(inspection=InspectionSettings(result_hold_s=5))
    state.set_snapshot(ready_snapshot(config=cfg))
    home.startInspection()
    finish(home, runners, Outcome("ok"))
    assert home.state == "ok"
    clock.t += 6
    home.refresh()
    assert home.state == "idle"


def test_end_to_end_with_fake_server_and_dummy_hardware(qapp, tmp_path):
    from enaible2_gui.client.fake_server import FakeStation
    from enaible2_gui.config import AppConfig
    from enaible2_gui.controllers.home_controller import (
        HomeController,
        make_runner_factory,
    )
    from enaible2_gui.hardware.gpio import MockGpio
    from enaible2_gui.services import Station

    init_dispatcher()
    fake = FakeStation()
    fake.config = StationConfig(shaker=ShakerSettings(duration_s=0.05, capture_window_s=0.1, settle_s=0.05))
    cfg = AppConfig(
        state_dir=str(tmp_path),
        backend="fake",
        camera={"backend": "dummy", "dummy_image_dir": str(tmp_path)},
        gpio={"backend": "mock"},
        server={"health_interval_s": 0.1},
    )
    gpio = MockGpio()
    station = Station(cfg, transport=fake.transport, gpio=gpio)
    repo = SqliteRepository(tmp_path / "c.db")
    lights = []
    home = HomeController(
        repo, station.state, runner_factory=make_runner_factory(station), set_lights=lights.append
    )
    station.start()
    try:
        assert process_until(lambda: home.state == "nobag", 5)
        home.selectBag(_first_bag(repo).id)
        assert home.state == "idle"
        assert station.state.station_config.shaker.duration_s == 0.05  # config from the server
        home.startInspection()
        assert process_until(lambda: home.state == "ok", 10), home.state
        assert ("shaker", True) in gpio.history and not gpio.get("shaker")
        assert (tmp_path / "cache" / "config.json").exists()
        fake.down = True
        assert process_until(lambda: home.state == "fault", 10)
        fake.down = False
        assert process_until(lambda: home.state in ("idle", "ok"), 20)
    finally:
        home.shutdown()
        station.stop()
        repo._conn.close()


def test_no_bag_after_start_blocks_inspection_and_light_is_orange(qapp, tmp_path):
    from enaible2_gui.controllers.home_controller import HomeController
    from enaible2_gui.hardware.traffic_light import lamps_at
    from enaible2_gui.services import StationState

    init_dispatcher()
    repo = SqliteRepository(tmp_path / "c.db")
    assert repo.list_bags()  # bags exist, but none is selected
    state = StationState()
    state.set_camera("connected", "dummy")
    runners, lights = [], []
    home = HomeController(
        repo,
        state,
        runner_factory=lambda *a: runners.append(FakeRunner(a)) or runners[-1],
        set_lights=lights.append,
        clock=Clock(),
    )
    try:
        cfg = StationConfig(inspection=InspectionSettings(auto_trigger=True))
        state.set_snapshot(ready_snapshot(config=cfg))
        assert home.state == "nobag" and home.selectedBag == {}
        assert home.statusTitle == "PLEASE SELECT A BAG"
        assert home.trafficState == "warn" and not home.canStart
        assert lights[-1] == "busy" and lamps_at(lights[-1]) == (False, True, False)

        state.set_presence(False)
        place_bag(state)
        home.startInspection()
        assert not runners

        bag = _first_bag(repo)
        home.selectBag(bag.id)
        # The bag already lies there: choosing its type starts the inspection.
        assert home.state == "checking" and len(runners) == 1
        finish(home, runners, Outcome("cancelled"))

        # Deleting the selected bag leaves none selected.
        repo.delete_bag(bag.id)
        home.refresh()
        assert home.state == "nobag" and lights[-1] == "busy" and not home.canStart
    finally:
        home.shutdown()
        repo._conn.close()
