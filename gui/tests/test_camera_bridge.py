import ast
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from enaible2_core.station.retry import Backoff

from enaible2_gui.hardware import camera as camera_mod
from enaible2_gui.hardware.camera import (
    BRIDGE_SCRIPT,
    BridgeCamera,
    CameraError,
    CameraParams,
    IncompleteFrameError,
    UnavailableCamera,
    bridge_available,
    create_camera,
)
from enaible2_gui.hardware.camera_worker import CameraWorker
from enaible2_gui.hardware.frames import FrameBus

FAKE_SITE = Path(__file__).with_name("fake_pyspin")
FAST = Backoff(initial_s=0.01, factor=1.0, max_s=0.01, jitter=0.0)
requires_pipe_select = pytest.mark.skipif(
    sys.platform == "win32", reason="The JetPack camera bridge uses select() on process pipes"
)


def bridge(monkeypatch, modes="", **kwargs):
    monkeypatch.setenv("FAKE_PYSPIN", modes)
    return BridgeCamera(sys.executable, FAKE_SITE, **kwargs)


@requires_pipe_select
def test_open_grab_describe_close(monkeypatch):
    cam = bridge(monkeypatch)
    try:
        cam.open(CameraParams(exposure_us=900.0))
        info = cam.describe()
        assert info["kind"] == "pyspin-bridge" and info["model"] == "Fake BFS" and info["serial"] == "4711"
        assert info["exposure_us"] == 900.0
        first, second = cam.grab(1000), cam.grab(1000)
        assert first.shape == (6, 8, 3) and first.dtype == np.uint8
        assert first[0, 0, 0] == 1 and second[0, 0, 0] == 2
        assert list(first[0, :, 1]) == list(range(8))
    finally:
        cam.close()
    assert cam._proc is None
    cam.close()  # idempotent


@requires_pipe_select
def test_serial_is_passed_to_the_device(monkeypatch):
    cam = bridge(monkeypatch, serial="0815")
    with pytest.raises(CameraError, match="serial number 0815"):
        cam.open(CameraParams())
    cam.close()


@requires_pipe_select
def test_no_camera_is_a_camera_error(monkeypatch):
    cam = bridge(monkeypatch, "none")
    with pytest.raises(CameraError, match="No FLIR camera"):
        cam.open(CameraParams())
    cam.close()


@requires_pipe_select
def test_incomplete_frame_is_not_a_connection_loss(monkeypatch):
    cam = bridge(monkeypatch, "incomplete")
    try:
        cam.open(CameraParams())
        cam.grab(1000)
        with pytest.raises(IncompleteFrameError):
            cam.grab(1000)
        assert cam.grab(1000)[0, 0, 0] == 3  # the bridge keeps running
    finally:
        cam.close()


@requires_pipe_select
def test_sdk_output_on_stdout_does_not_corrupt_the_protocol(monkeypatch):
    cam = bridge(monkeypatch, "noisy")
    try:
        cam.open(CameraParams())
        assert cam.grab(1000).shape == (6, 8, 3)
    finally:
        cam.close()


@requires_pipe_select
def test_crashed_bridge_is_a_camera_error_and_restarts(monkeypatch):
    cam = bridge(monkeypatch, "crash")
    cam.open(CameraParams())
    with pytest.raises(CameraError, match="exited"):
        cam.grab(1000)
    assert cam._proc is None
    monkeypatch.setenv("FAKE_PYSPIN", "")
    try:
        cam.open(CameraParams())  # a new process
        assert cam.grab(1000).shape == (6, 8, 3)
    finally:
        cam.close()


@requires_pipe_select
def test_hung_bridge_is_killed(monkeypatch):
    monkeypatch.setattr(camera_mod, "BRIDGE_GRAB_MARGIN_S", 0.5)
    cam = bridge(monkeypatch, "hang")
    cam.open(CameraParams())
    proc = cam._proc
    started = time.monotonic()
    with pytest.raises(CameraError, match="not responding"):
        cam.grab(100)
    assert time.monotonic() - started < 5
    assert cam._proc is None and proc.poll() is not None
    cam.close()


def test_missing_interpreter_is_a_camera_error(monkeypatch):
    cam = BridgeCamera("/nonexistent/python3.8", FAKE_SITE)
    with pytest.raises(CameraError, match="cannot start"):
        cam.open(CameraParams())


@requires_pipe_select
def test_worker_reconnects_through_the_bridge(monkeypatch):
    monkeypatch.setenv("FAKE_PYSPIN", "incomplete")
    cam = BridgeCamera(sys.executable, FAKE_SITE)
    bus = FrameBus()
    worker = CameraWorker(cam, bus, CameraParams(), max_grab_failures=3, backoff=FAST)
    worker.start()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (bus.latest() is None or bus.latest().seq < 3):
            time.sleep(0.02)
        assert worker.state == "connected" and bus.latest().seq >= 3
    finally:
        worker.stop()
        worker.join(5)
    assert cam._proc is None


def test_auto_uses_the_bridge_on_a_jetson_without_in_process_pyspin(monkeypatch, tmp_path):
    monkeypatch.setattr("platform.machine", lambda: "aarch64")
    monkeypatch.setattr(camera_mod, "pyspin_importable", lambda: (False, "GLIBC_2.32 not found"))
    cam = create_camera("auto", bridge_python=sys.executable, bridge_site_dir=str(FAKE_SITE))
    assert isinstance(cam, BridgeCamera)
    missing = create_camera("auto", bridge_python=sys.executable, bridge_site_dir=str(tmp_path))
    assert isinstance(missing, UnavailableCamera)
    assert "GLIBC_2.32" in missing.reason and "bridge" in missing.reason


def test_bridge_available_checks_interpreter_and_site(tmp_path):
    assert bridge_available(sys.executable, FAKE_SITE) == (True, "")
    assert not bridge_available("/nonexistent/python3.8", FAKE_SITE)[0]
    assert not bridge_available(sys.executable, tmp_path)[0]


def test_bridge_module_stays_python38():
    source = BRIDGE_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 8))
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Name)
                and func.id == "zip"
                and any(k.arg == "strict" for k in node.keywords)
            ):
                problems.append(f"{node.lineno}: zip(strict=)")
            if isinstance(func, ast.Attribute) and func.attr in ("removeprefix", "removesuffix"):
                problems.append(f"{node.lineno}: str.{func.attr}")
            if (
                isinstance(func, ast.Name)
                and func.id == "isinstance"
                and len(node.args) == 2
                and isinstance(node.args[1], ast.BinOp)
            ):
                problems.append(f"{node.lineno}: isinstance(x, A | B)")
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0]
            not in (
                "__future__",
                "typing",
            )
        ):
            problems.append(f"{node.lineno}: from {node.module} import: stdlib/numpy/PySpin only")
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert imported <= {"contextlib", "json", "logging", "os", "sys", "numpy", "PySpin"}, imported
    assert not problems, problems
    assert "from __future__ import annotations" in source
