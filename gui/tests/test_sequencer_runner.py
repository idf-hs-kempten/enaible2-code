import time

import pytest
from enaible2_core.station.api import BomLine, DetectionOut
from enaible2_core.station.config import ShakerSettings

from conftest import FAST, ListFrames, RecordingShaker
from enaible2_gui.client.api import ApiError
from enaible2_gui.client.fake_server import ShotPlan
from enaible2_gui.core.clock import FakeClock
from enaible2_gui.core.inspection import InspectionRunner, bom_for
from enaible2_gui.core.sequencer import CaptureSequencer, SequencePlan
from enaible2_gui.hardware.gpio import MockGpio, Shaker

SHAKER = ShakerSettings(duration_s=0.5, capture_window_s=4.0, settle_s=5.0)


def run_plan(cycles, m, on_frame=None):
    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)
    shots = []

    def cb(i, kind, rgb):
        shots.append((i, kind, clock.now()))
        if on_frame:
            on_frame(seq, i, kind)

    report = seq.run(SequencePlan.from_settings(SHAKER, cycles, m), cb)
    return report, shots, shaker


def test_timing_two_cycles_one_frame():
    report, shots, shaker = run_plan(2, 1)
    assert [k for _, k, _ in shots] == ["still", "shake", "still", "shake", "still"]
    t = [s[2] for s in shots]
    assert t[0] == 0
    assert t[1] == pytest.approx(2.0)  # window/2 from shake start
    assert t[2] == pytest.approx(5.5)  # shake end 0.5 + settle 5.0
    assert shaker.events[0] == ("on", 0.0)
    assert shaker.events[1] == ("off", pytest.approx(0.5))
    assert t[3] == pytest.approx(5.5 + 2.0)
    assert report.shots == 5 and not shaker.on_state


def test_frames_spread_over_window():
    _, shots, _ = run_plan(1, 4)
    shake_t = [t for _, k, t in shots if k == "shake"]
    assert shake_t == pytest.approx([0.5, 1.5, 2.5, 3.5])


def test_early_stop_turns_shaker_off_immediately():
    def stop_on_first_shake(seq, i, kind):
        if kind == "shake":
            seq.stop()

    report, shots, shaker = run_plan(1, 3, stop_on_first_shake)
    # SHAKER duration 0.5: frame at window*(0.5/3)=0.667 is after shake end; use a longer shake
    assert report.stopped and len(shots) == 2
    assert not shaker.on_state


def test_stop_during_shaking_switches_off_before_duration():
    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)
    long = ShakerSettings(duration_s=3.0, capture_window_s=4.0, settle_s=1.0)

    def cb(i, kind, rgb):
        if kind == "shake":
            seq.stop()

    seq.run(SequencePlan.from_settings(long, 1, 4), cb)
    on_t, off_t = shaker.events[0][1], shaker.events[1][1]
    assert off_t - on_t == pytest.approx(0.5)  # first frame at 0.5, stop → off at once


def test_waits_for_first_answer_before_shaking():
    def decide_on_still_0(seq, i, kind):
        if i == 0:
            seq.stop()

    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)
    report = seq.run(
        SequencePlan.from_settings(SHAKER, 2, 1),
        lambda i, kind, rgb: decide_on_still_0(seq, i, kind),
        await_answer_s=60.0,
    )
    assert report.stopped and report.shots == 1 and shaker.events == []


def test_proceed_after_first_answer_shakes_at_once():
    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)
    phases = []
    seq.run(
        SequencePlan.from_settings(SHAKER, 1, 1),
        lambda i, kind, rgb: seq.proceed() if i == 0 else None,
        on_phase=phases.append,
        await_answer_s=60.0,
    )
    assert phases[:3] == ["still", "answer", "shake"]
    assert shaker.events[0] == ("on", 0.0)


def test_no_first_answer_shakes_after_timeout():
    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)
    report = seq.run(SequencePlan.from_settings(SHAKER, 1, 1), lambda *a: None, await_answer_s=7.0)
    assert shaker.events[0] == ("on", 7.0) and report.shots == 3


def test_waits_for_every_still_answer_before_shaking():
    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)
    phases = []
    report = seq.run(
        SequencePlan.from_settings(SHAKER, 2, 1),
        lambda *a: None,
        on_phase=phases.append,
        await_answer_s=7.0,
    )
    assert phases == ["still", "answer", "shake", "settle", "still", "answer", "shake", "settle", "still"]
    # still 0 at 0 → on at 7; still 1 at 7 + 5.5 = 12.5 → on at 19.5
    assert [t for e, t in shaker.events if e == "on"] == pytest.approx([7.0, 19.5])
    assert report.shots == 5


def test_accept_on_second_still_never_shakes_again():
    clock = FakeClock()
    frames, shaker = ListFrames(clock), RecordingShaker(clock)
    seq = CaptureSequencer(frames, shaker, clock=clock)

    def answer(i, kind, rgb):
        if kind == "still":
            seq.stop() if i == 2 else seq.proceed()

    report = seq.run(SequencePlan.from_settings(SHAKER, 2, 1), answer, await_answer_s=60.0)
    assert report.stopped and report.shots == 3
    assert [e for e, _ in shaker.events].count("on") == 1 and not shaker.on_state


def test_shaker_watchdog_forces_off():
    gpio = MockGpio()
    shaker = Shaker(gpio, duration_s=0.05, guard_s=0.05)
    shaker.on()
    assert gpio.get("shaker")
    time.sleep(0.25)
    assert not gpio.get("shaker") and shaker.watchdog_trips == 1


def test_shaker_off_cancels_watchdog():
    gpio = MockGpio()
    shaker = Shaker(gpio, duration_s=0.05, guard_s=0.05)
    shaker.on()
    shaker.off()
    time.sleep(0.15)
    assert shaker.watchdog_trips == 0


def make_runner(client, *, cycles=2, m=1, **kw):
    clock = FakeClock()

    def factory():
        return CaptureSequencer(ListFrames(clock), RecordingShaker(clock), clock=clock)

    return InspectionRunner(
        client,
        factory,
        bag_id=kw.pop("bag_id", "P1"),
        bom=bom_for([(0, 2), (1, 1)]),
        plan=SequencePlan.from_settings(SHAKER, cycles, m),
        backoff=FAST,
        shot_deadline_s=kw.pop("shot_deadline_s", 2.0),
        create_deadline_s=kw.pop("create_deadline_s", 2.0),
        sleep=lambda s: time.sleep(min(s, 0.001)),
        **kw,
    )


def test_runner_accept_stops_early(client, fake):
    out = make_runner(client).run()
    assert out.kind == "ok" and out.shots_used == 2
    assert len(fake.sessions[out.inspection_id].shots) == 2


def test_runner_accept_on_first_image_never_shakes(client, fake):
    fake.decide = lambda bag, idx, kind, max_shots, bom: ShotPlan("accept")
    shaker = RecordingShaker()
    fast = ShakerSettings(duration_s=0.05, capture_window_s=0.05, settle_s=0.05)
    runner = InspectionRunner(
        client,
        lambda: CaptureSequencer(ListFrames(), shaker),
        bag_id="P1",
        bom=bom_for([(0, 2), (1, 1)]),
        plan=SequencePlan.from_settings(fast, 2, 1),
        backoff=FAST,
        shot_deadline_s=2.0,
        create_deadline_s=2.0,
        sleep=lambda s: time.sleep(min(s, 0.001)),
    )
    out = runner.run()
    assert out.kind == "ok" and out.shots_used == 1
    assert shaker.events == []


def test_runner_accept_on_second_still_shakes_once(client, fake):
    fake.decide = lambda bag, idx, kind, max_shots, bom: ShotPlan("accept" if idx == 2 else "need_more")
    shaker = RecordingShaker()
    fast = ShakerSettings(duration_s=0.05, capture_window_s=0.05, settle_s=0.05)
    runner = InspectionRunner(
        client,
        lambda: CaptureSequencer(ListFrames(), shaker),
        bag_id="P1",
        bom=bom_for([(0, 2), (1, 1)]),
        plan=SequencePlan.from_settings(fast, 2, 1),
        backoff=FAST,
        shot_deadline_s=2.0,
        create_deadline_s=2.0,
        sleep=lambda s: time.sleep(min(s, 0.001)),
    )
    out = runner.run()
    assert out.kind == "ok" and out.shots_used == 3
    assert [e for e, _ in shaker.events].count("on") == 1 and not shaker.on_state


def test_runner_reject_is_nok(client, fake):
    out = make_runner(client, bag_id="P7").run()
    assert out.kind == "nok" and out.result.count_lines[0].missing == 1


@pytest.mark.parametrize(
    "details",
    [{"missing": {0: 1}}, {"extra": {1: 1}}, {"foreign": 1}],
)
def test_runner_preserves_server_verdict_and_part_counts(client, fake, details):
    fake.decide = lambda *args: ShotPlan("accept", **details)
    out = make_runner(client).run()
    assert out.kind == "ok"
    assert out.result.decision == "accept"
    assert out.result == fake.sessions[out.inspection_id].shots[0]
    assert out.shots_used == 1


def test_runner_accept_does_not_require_last_shot_count_ok(client, fake):
    # count_ok describes only the last image; the verdict uses the pooled evidence.
    fake.decide = lambda *args: ShotPlan("accept")
    original = client.put_shot

    def put_shot(*args, **kwargs):
        return original(*args, **kwargs).model_copy(update={"count_ok": False})

    client.put_shot = put_shot
    out = make_runner(client).run()
    assert out.kind == "ok"


@pytest.mark.parametrize("recover_decision", [False, True])
def test_runner_final_counts_survive_different_intermediate_counts_and_last_detections(
    client, fake, recover_decision
):
    fake.decide = lambda bag, idx, kind, max_shots, bom: (
        ShotPlan("accept", "final-accept") if idx == 2 else ShotPlan("need_more", missing={0: 1})
    )
    original = client.put_shot

    def put_shot(iid, index, *args, **kwargs):
        result = original(iid, index, *args, **kwargs)
        if index == 2:
            # The final image contains only one detection, while pooled count_lines
            # still says 2x class 0 + 1x class 1. Only count_lines belongs on the tiles.
            result = result.model_copy(
                update={
                    "count_ok": False,
                    "n_detections": 1,
                    "detections": [
                        DetectionOut(box_xywh=(0, 0, 10, 10), superclass="screw", score=0.9, class_id=1)
                    ],
                }
            )
            fake.sessions[iid].shots[index] = result
            if recover_decision:
                raise ApiError(409, "decided", "decision already logged")
        return result

    client.put_shot = put_shot
    answers = []
    out = make_runner(client, max_shots=3, on_result=answers.append).run()
    assert out.kind == "ok"
    assert out.result == fake.sessions[out.inspection_id].shots[2]
    assert out.result == answers[-1]
    assert answers[0].count_lines[0].actual == 1
    assert [(line.class_id, line.actual) for line in out.result.count_lines] == [(0, 2), (1, 1)]
    assert out.result.n_detections == 1 and not out.result.count_ok


def test_runner_resend_after_timeout_same_image(client, fake):
    fake.timeout_after_processing(1)
    out = make_runner(client).run()
    assert out.kind == "ok"
    first = [b for iid, i, b in fake.shot_requests if i == 0]
    assert len(first) == 2 and first[0] == first[1]


def test_runner_restart_on_unknown_inspection(client, fake):
    calls = {"n": 0}
    orig = fake.decide

    def decide(bag, idx, kind, max_shots, bom):
        calls["n"] += 1
        if calls["n"] == 1:
            fake.sessions.clear()  # server restarts after shot 0
        return orig(bag, idx, kind, max_shots, bom)

    fake.decide = decide
    fake.restart_on_first = True
    out = make_runner(client).run()
    assert out.kind == "ok" and out.restarts == 1


def test_runner_restarts_exhausted_is_fault(client, fake):
    def decide(bag, idx, kind, max_shots, bom):
        fake.sessions.clear()
        return ShotPlan("need_more")

    fake.decide = decide
    out = make_runner(client).run()
    assert out.kind == "fault" and out.restarts > 2


def test_network_down_is_fault_never_nok(client, fake):
    fake.down = True
    out = make_runner(client).run()
    assert out.kind == "fault"
    fake.down = False

    def decide(bag, idx, kind, max_shots, bom):
        fake.down = True
        return ShotPlan("need_more")

    fake.decide = decide
    out = make_runner(client).run()
    assert out.kind == "fault" and out.result is None


def test_server_errors_are_fault(client, fake):
    fake.fail_next(100000, 500, path_prefix="/inspections/")
    out = make_runner(client, create_deadline_s=0.3).run()
    assert out.kind == "fault"


def test_unknown_classes_blocked(client, fake):
    fake.classes = [c for c in fake.classes if c.class_id != 1]
    out = make_runner(client).run()
    assert out.kind == "blocked" and out.unknown_classes == [1]


def test_an_order_too_large_is_a_fault_before_the_first_image(client, fake):
    runner = make_runner(client)
    runner.bom = [BomLine(class_id=c.class_id, qty=40) for c in fake.classes[:5]]
    out = runner.run()
    assert out.kind == "fault" and "order_too_large" in out.detail and out.shots_used == 0


def test_camera_fault(client, fake):
    clock = FakeClock()

    def factory():
        frames = ListFrames(clock)
        frames.fail_after = 0
        return CaptureSequencer(frames, RecordingShaker(clock), clock=clock)

    runner = make_runner(client)
    runner._sequencer_factory = factory
    out = runner.run()
    assert out.kind == "fault" and "Camera" in out.detail
    assert fake.log[0].decision == "aborted"


def test_no_decision_is_fault(client, fake):
    # The GUI's plan (2 cycles × 1 frame = 5 images) ends before the server's max_shots
    # (11): every answer is need_more, the last image brings no verdict → fault, never NOK.
    fake.decide = lambda *a: ShotPlan("need_more")
    out = make_runner(client, max_shots=None).run()
    assert out.kind == "fault" and out.result.decision == "need_more"
    assert out.shots_used == 5 and "No decision" in out.detail
    assert len(fake.sessions[out.inspection_id].shots) == 5
    assert fake.log[0].decision == "aborted"


def test_last_image_decides_at_server_max_shots(client, fake):
    # Plan and server agree on 5 images: the server's decision on the last image is a verdict.
    fake.decide = lambda *a: ShotPlan("need_more")
    out = make_runner(client, max_shots=5).run()
    assert out.kind == "nok" and out.shots_used == 5
    assert out.result.reason == "final-reject"


def test_cancel(client, fake):
    runner = make_runner(client)
    runner.cancel()
    out = runner.run()
    assert out.kind == "cancelled"
