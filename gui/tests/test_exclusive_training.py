import time

import pytest
from enaible2_core.station.api import (
    AutoActivationOut,
    HealthOut,
    JobsOut,
    JobState,
    StageState,
)
from enaible2_core.station.config import InspectionSettings, StationConfig

from conftest import FAST, ListFrames, RecordingShaker, process_until
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.core.cache import JsonCache
from enaible2_gui.core.clock import FakeClock
from enaible2_gui.core.inspection import TRAINING_DETAIL, InspectionRunner, Outcome, bom_for
from enaible2_gui.core.monitor import Snapshot, StationMonitor
from enaible2_gui.core.sequencer import CaptureSequencer, SequencePlan
from enaible2_gui.hardware.traffic_light import lamps_at
from enaible2_gui.qt.dispatch import init_dispatcher
from test_home_controller import Clock, FakeRunner, finish, ready_snapshot

BLOCKED_DETAIL = "Model unloaded · inspection not possible – training running"


def training_job(stage_detail="waiting for inspection to release the GPU"):
    return JobState(
        job_id="job-0001",
        status="running",
        stage="train",
        progress=0.25,
        eta_s=5 * 3600 + 10 * 60,
        stages=[
            StageState(name="preflight", title="Preflight", status="done"),
            StageState(name="train", title="Training", status="running", detail=stage_detail),
        ],
    )


def blocked_snapshot(reason="training", config=None, job=None):
    snap = ready_snapshot(config=config)
    health = HealthOut(
        service="inference",
        status="starting",
        ready=False,
        bundle_id="b1",
        detail=BLOCKED_DETAIL,
        inspection_blocked=reason,
    )
    return Snapshot(
        connection="online",
        ever_online=True,
        health=health,
        catalog=snap.catalog,
        config=snap.config,
        jobs=JobsOut(current=job) if job is not None else None,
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
        runners.append(FakeRunner(args))
        return runners[-1]

    home = HomeController(
        repo, state, runner_factory=factory, set_lights=lights.append, fault_hold_s=10, clock=clock
    )
    home.selectBag(next(b for b in repo.list_bags() if b.p_number is not None).id)
    yield home, state, runners, lights, clock
    home.shutdown()
    repo._conn.close()


def test_training_state_light_orange_trigger_blocked_and_back(env):
    home, state, runners, lights, _clock = env
    cfg = StationConfig(inspection=InspectionSettings(auto_trigger=True))
    state.set_snapshot(ready_snapshot(config=cfg))
    assert home.state == "idle" and lights[-1] == "off"

    state.set_snapshot(blocked_snapshot(config=cfg, job=training_job()))
    assert home.state == "training"
    assert home.statusTitle == "TRAINING IN PROGRESS"
    assert "Inspection is paused during training." in home.statusHint
    assert home.trafficState == "warn"
    assert lights[-1] == "busy" and lamps_at(lights[-1]) == (False, True, False)  # orange, never red
    info = home.trainingInfo
    assert info["stage"] == "Training"
    assert info["detail"] == "waiting for inspection to release the GPU"
    assert info["eta"] == "5 h 10 min" and info["progress"] == 0.25
    assert not home.canStart

    # Neither the trigger nor a tap starts an inspection.
    state.set_presence(False)
    state.set_presence(True)
    state.trigger_event("ready")
    process_until(lambda: False, 0.3)
    home.startInspection()
    assert runners == []

    # Training finished: the home page returns by itself, and the waiting bag is inspected.
    state.set_snapshot(ready_snapshot(config=cfg))
    assert home.state == "checking" and len(runners) == 1 and home.trainingInfo == {}


def test_home_is_ready_again_after_training(env):
    home, state, runners, lights, _clock = env
    state.set_snapshot(blocked_snapshot())
    assert home.state == "training"
    state.set_snapshot(ready_snapshot())
    assert home.state == "idle" and lights[-1] == "off" and runners == []


def test_unknown_block_reason_counts_like_training(env):
    home, state, *_ = env
    state.set_snapshot(blocked_snapshot(reason="maintenance"))
    assert home.state == "training" and not home.canStart
    assert home.trainingInfo == {}  # no job list yet: only the text


def test_training_has_priority_over_nobag_result_and_starting(env):
    home, state, runners, _lights, _clock = env
    state.set_snapshot(ready_snapshot())
    home.startInspection()
    finish(home, runners, Outcome("ok"))
    assert home.state == "ok"
    state.set_snapshot(blocked_snapshot())
    assert home.state == "training"  # not the old result any more, not "starting"
    home.selectBag("")
    assert home.state == "training"  # also without a bag


def test_hardware_fault_stays_visible_during_training(env):
    home, state, *_ = env
    state.set_snapshot(blocked_snapshot())
    state.set_camera("reconnecting", "unplugged")
    assert home.state == "fault" and "Camera" in home.faultDetail
    state.set_camera("connected", "pyspin")
    assert home.state == "training"
    state.set_gpio_fault("Traffic light: write error")
    assert home.state == "fault"
    state.set_gpio_fault("")
    assert home.state == "training"


def test_offline_workstation_is_a_fault_not_training(env):
    home, state, *_ = env
    state.set_snapshot(blocked_snapshot())
    state.set_snapshot(Snapshot(connection="offline", ever_online=True, error="refused"))
    assert home.state == "fault"


def test_409_outcome_shows_training_without_fault(env):
    home, state, runners, lights, clock = env
    state.set_snapshot(ready_snapshot())
    home.startInspection()
    finish(home, runners, Outcome("training", detail=TRAINING_DETAIL))
    # /health does not report the lock yet: still training, no fault, no verdict.
    assert home.state == "training" and lights[-1] == "busy"
    assert home.resultLines == []
    clock.t += 11
    home.refresh()
    assert home.state == "idle"


def make_runner(client):
    clock = FakeClock()
    return InspectionRunner(
        client,
        lambda: CaptureSequencer(ListFrames(clock), RecordingShaker(clock), clock=clock),
        bag_id="P1",
        bom=bom_for([(0, 2), (1, 1)]),
        plan=SequencePlan.from_settings(StationConfig().shaker, 2, 1),
        backoff=FAST,
        shot_deadline_s=2.0,
        create_deadline_s=2.0,
        sleep=lambda s: time.sleep(min(s, 0.001)),
    )


def test_runner_create_refused_by_training(client, fake):
    fake.block_training = True
    out = make_runner(client).run()
    assert out.kind == "training" and out.result is None


def test_runner_training_starts_mid_inspection(client, fake):
    from enaible2_gui.client.fake_server import ShotPlan

    def decide(bag_id, shot_index, kind, max_shots, bom):
        fake.block_training = True  # from the next image on: 409 training_running
        return ShotPlan("need_more")

    fake.decide = decide
    out = make_runner(client).run()
    assert out.kind == "training" and out.shots_used == 1
    assert ("POST", f"/inspections/{out.inspection_id}/abort") in fake.requests


def test_monitor_fetches_jobs_while_blocked_and_once_per_auto_activation(client, fake, tmp_path):
    monitor = StationMonitor(client, JsonCache(tmp_path), jobs_every_s=1000)

    def job_polls():
        return sum(1 for m, p in fake.requests if (m, p) == ("GET", "/training/jobs"))

    monitor.poll_once()
    start = job_polls()
    monitor.poll_once()
    assert job_polls() == start  # without the lock: no job list every second

    fake.block_training = True
    monitor.poll_once()
    assert monitor.snapshot.inspection_blocked == "training"
    assert monitor.snapshot.jobs is not None and job_polls() == start + 1
    monitor.poll_once()
    assert job_polls() == start + 1  # jobs_every_s

    fake.block_training = False
    monitor.poll_once()
    assert monitor.snapshot.inspection_blocked == "" and job_polls() == start + 2

    fake.auto_activation = AutoActivationOut(job_id="job-x", bundle_id="b2", outcome="activated")
    monitor.poll_once()
    monitor.poll_once()
    assert job_polls() == start + 3  # once for the new result


def test_end_to_end_training_blocks_and_releases_home(qapp, tmp_path):
    from enaible2_core.station.api import JobCreate

    from enaible2_gui.client.fake_server import FakeStation
    from enaible2_gui.config import AppConfig
    from enaible2_gui.controllers.home_controller import HomeController, make_runner_factory
    from enaible2_gui.hardware.gpio import MockGpio
    from enaible2_gui.services import Station

    init_dispatcher()
    fake = FakeStation()
    cfg = AppConfig(
        state_dir=str(tmp_path),
        backend="fake",
        camera={"backend": "dummy", "dummy_image_dir": str(tmp_path)},
        gpio={"backend": "mock"},
        server={"health_interval_s": 0.05},
    )
    station = Station(cfg, transport=fake.transport, gpio=MockGpio())
    repo = SqliteRepository(tmp_path / "c.db")
    home = HomeController(repo, station.state, runner_factory=make_runner_factory(station))
    station.start()
    try:
        home.selectBag(next(b for b in repo.list_bags() if b.p_number is not None).id)
        assert process_until(lambda: home.state == "idle", 5), home.state
        fake.add_captures(0)
        station.client.create_job(
            JobCreate(job_id="job-e2e-0001", new_classes=[fake.classes[0]], base_bundle=None)
        )
        assert process_until(lambda: home.state == "training", 5), home.state
        assert process_until(lambda: bool(home.trainingInfo), 5)
        station.client.cancel_job("job-e2e-0001")
        assert process_until(lambda: home.state == "idle", 5), home.state
    finally:
        home.shutdown()
        station.stop()
        repo._conn.close()


def test_powering_off_turns_lamps_off_and_blocks_inspection(env):
    home, state, runners, lights, _clock = env
    state.set_snapshot(blocked_snapshot())
    assert lights[-1] == "busy"
    home.set_powering_off(True)
    assert home.state == "poweroff" and lights[-1] == "off" and lamps_at("off") == (False, False, False)
    assert home.trafficState == "off" and not home.canStart
    home.startInspection()
    assert runners == []
    home.set_powering_off(False)  # Ausschalten gescheitert: normaler Betrieb
    assert home.state == "training" and lights[-1] == "busy"
