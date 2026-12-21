import io
import signal
import time

import numpy as np
from enaible2_core.station.retry import Backoff
from PIL import Image

from enaible2_gui.hardware.camera import CameraParams, DummyCamera, UnavailableCamera
from enaible2_gui.hardware.camera_worker import CameraWorker
from enaible2_gui.hardware.frames import FrameBus
from enaible2_gui.hardware.gpio import MockGpio, create_gpio, install_safety_hooks
from enaible2_gui.hardware.jpeg import encode_jpeg

FAST = Backoff(initial_s=0.01, factor=1.0, max_s=0.01, jitter=0.0)


def wait(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_camera_worker_reconnects_and_applies_params(tmp_path):
    cam = DummyCamera(tmp_path)
    cam.fail_next_open = 2
    states = []
    bus = FrameBus()
    worker = CameraWorker(
        cam,
        bus,
        CameraParams(fps=200),
        on_state=lambda s, d: states.append(s),
        backoff=FAST,
        max_grab_failures=2,
    )
    worker.start()
    try:
        assert wait(lambda: bus.latest_seq > 3)
        assert states[:1] == ["reconnecting"] and "connected" in states
        cam.unplugged = True
        assert wait(lambda: worker.state == "reconnecting")
        cam.unplugged = False
        assert wait(lambda: worker.state == "connected")
        seq = bus.latest_seq
        worker.set_params(CameraParams(fps=200, exposure_us=900))
        assert wait(lambda: cam._params.exposure_us == 900 and bus.latest_seq > seq)
    finally:
        worker.stop()
        worker.join(2)


def test_unavailable_camera_is_a_fault_not_a_dummy():
    cam = UnavailableCamera("PySpin not available: x")
    bus = FrameBus()
    worker = CameraWorker(cam, bus, CameraParams(), backoff=FAST)
    worker.start()
    try:
        assert wait(lambda: worker.state == "reconnecting")
        assert "PySpin" in worker.detail and bus.latest() is None
    finally:
        worker.stop()
        worker.join(2)


def test_jpeg_quality_and_420():
    rgb = (np.random.default_rng(0).integers(0, 255, (64, 80, 3))).astype(np.uint8)
    data = encode_jpeg(rgb, 95)
    with Image.open(io.BytesIO(data)) as img:
        assert img.format == "JPEG" and img.size == (80, 64)
        from PIL import JpegImagePlugin

        assert JpegImagePlugin.get_sampling(img) == 2  # 4:2:0


def test_gpio_factory_mock_and_safety_hooks():
    class S:
        backend = "mock"
        shaker_pin, red_pin, orange_pin, green_pin, active_low = 23, 31, 40, 32, True

    gpio = create_gpio(S())
    assert isinstance(gpio, MockGpio) and not gpio.fault
    previous = signal.getsignal(signal.SIGINT)
    seen = []
    signal.signal(signal.SIGINT, lambda *a: seen.append(a))
    try:
        install_safety_hooks(gpio)
        gpio.set("shaker", True)
        gpio.set("red", True)
        signal.raise_signal(signal.SIGINT)
        assert not any(gpio.snapshot().values()) and seen  # off first, then chained
    finally:
        signal.signal(signal.SIGINT, previous)


def test_gpio_write_fault_appears_and_clears_with_the_next_good_write():
    gpio = MockGpio()
    heard = []
    gpio.add_listener(lambda: heard.append(gpio.fault))
    gpio.failing.add("orange")
    gpio.set_lights(False, True, False)
    assert "orange" in gpio.fault and gpio.has_write_fault and heard == [gpio.fault]
    gpio.set("green", False)  # another channel does not clear it
    assert "orange" in gpio.fault
    gpio.failing.clear()
    gpio.retry_failed()
    assert gpio.fault == "" and gpio.get("orange") is True and heard[-1] == ""


def test_gpio_start_fault_stays_while_write_faults_come_and_go():
    gpio = MockGpio()
    gpio.fault = "Jetson.GPIO not available"
    gpio.failing.add("red")
    gpio.set("red", True)
    assert "Jetson.GPIO" in gpio.fault and "red" in gpio.fault
    gpio.failing.clear()
    gpio.set("red", True)
    assert gpio.fault == "Jetson.GPIO not available"


def test_runtime_gpio_fault_reaches_the_state_and_the_light_thread_retries(qapp):
    from conftest import process_until
    from enaible2_gui.config import AppConfig
    from enaible2_gui.qt.dispatch import init_dispatcher
    from enaible2_gui.services import Hardware, StationState

    init_dispatcher()
    gpio = MockGpio()
    state = StationState()
    cfg = AppConfig(camera={"backend": "dummy"}, gpio={"backend": "mock"})
    hw = Hardware(cfg, state, gpio=gpio)
    hw.lights.start()
    try:
        assert state.gpio_fault == ""
        gpio.failing.add("orange")
        hw.lights.light.request("busy")
        assert process_until(lambda: "orange" in state.gpio_fault, 3)
        gpio.failing.clear()  # the relay board answers again: the retry clears the fault
        assert process_until(lambda: state.gpio_fault == "", 3)
        assert gpio.get("orange") is True
    finally:
        hw.lights.stop()


class _StuckCamera(DummyCamera):
    self_interrupting = False

    def __init__(self, tmp_path):
        super().__init__(tmp_path)
        import threading

        self.fail = False
        self.block = threading.Event()
        self.release = threading.Event()
        self.open_delay = 0.0

    def open(self, params):
        time.sleep(self.open_delay)
        super().open(params)

    def grab(self, timeout_ms):
        from enaible2_gui.hardware.camera import CameraError

        if self.block.is_set():
            self.release.wait(10)
        if self.fail:
            time.sleep(0.01)
            raise CameraError("no frame")
        return super().grab(timeout_ms)


def _worker(cam, **kwargs):
    states = []
    bus = FrameBus()
    worker = CameraWorker(
        cam,
        bus,
        CameraParams(fps=200, grab_timeout_ms=100),
        on_state=lambda s, d: states.append((s, d)),
        backoff=FAST,
        max_grab_failures=10_000,
        **kwargs,
    )
    return worker, bus, states


def test_no_new_frame_for_frame_timeout_is_a_camera_fault_with_reconnect(tmp_path):
    cam = _StuckCamera(tmp_path)
    worker, bus, states = _worker(cam, frame_timeout_s=0.3)
    worker.start()
    try:
        assert wait(lambda: worker.state == "connected" and bus.latest_seq > 2)
        cam.fail = True  # the driver answers, but no frame comes any more
        assert wait(lambda: worker.state == "reconnecting", 2.0)
        assert any("no frame" in d for s, d in states if s == "reconnecting")
        cam.fail = False
        assert wait(lambda: worker.state == "connected", 2.0)
    finally:
        worker.stop()
        worker.join(2)


def test_reconfiguration_with_a_slow_open_is_no_false_alarm(tmp_path):
    cam = _StuckCamera(tmp_path)
    worker, bus, states = _worker(cam, frame_timeout_s=0.3, open_timeout_s=5.0)
    worker.start()
    try:
        assert wait(lambda: worker.state == "connected" and bus.latest_seq > 2)
        cam.open_delay = 0.8  # teach-in: new exposure, the camera takes its time
        seq = bus.latest_seq
        worker.set_params(CameraParams(fps=200, grab_timeout_ms=100, exposure_us=900))
        assert wait(lambda: bus.latest_seq > seq + 2, 3.0)
        assert [s for s, _ in states] == ["connected"]
    finally:
        worker.stop()
        worker.join(2)


def test_hung_driver_call_in_process_ends_the_gui(tmp_path, monkeypatch):
    monkeypatch.setattr("enaible2_gui.hardware.camera_worker.GRAB_HANG_MARGIN_S", 0.1)
    cam = _StuckCamera(tmp_path)
    hung = []
    worker, bus, _states = _worker(cam, frame_timeout_s=0.3, on_hang=hung.append)
    worker.start()
    try:
        assert wait(lambda: worker.state == "connected" and bus.latest_seq > 2)
        cam.block.set()  # PySpin's grab never returns
        assert wait(lambda: hung, 3.0)
        assert "hung (grab" in hung[0] and worker.state == "reconnecting" and worker.hung
    finally:
        cam.release.set()
        worker.stop()
        worker.join(2)


def test_hung_bridge_call_only_shows_the_fault(tmp_path, monkeypatch):
    monkeypatch.setattr("enaible2_gui.hardware.camera_worker.GRAB_HANG_MARGIN_S", 0.1)
    cam = _StuckCamera(tmp_path)
    cam.self_interrupting = True  # the bridge kills its process itself
    hung = []
    worker, bus, _states = _worker(cam, frame_timeout_s=0.3, on_hang=hung.append)
    worker.start()
    try:
        assert wait(lambda: worker.state == "connected" and bus.latest_seq > 2)
        cam.block.set()
        assert wait(lambda: worker.state == "reconnecting", 3.0)
        time.sleep(0.3)
        assert hung == [] and "not responding" in worker.detail
    finally:
        cam.release.set()
        worker.stop()
        worker.join(2)


def test_exit_for_restart_switches_the_outputs_off_first(qapp, monkeypatch):
    import os

    import pytest

    from enaible2_gui.config import AppConfig
    from enaible2_gui.services import EXIT_CAMERA_HANG, Hardware, StationState

    gpio = MockGpio()
    hw = Hardware(AppConfig(camera={"backend": "dummy"}, gpio={"backend": "mock"}), StationState(), gpio=gpio)
    gpio.set("orange", True)
    hw.shaker.on()
    codes = []

    def fake_exit(code):
        codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", fake_exit)
    monkeypatch.setattr("logging.shutdown", lambda: None)
    with pytest.raises(SystemExit):
        hw.exit_for_restart("Camera driver hung")
    assert codes == [EXIT_CAMERA_HANG] and not any(gpio.snapshot().values())
