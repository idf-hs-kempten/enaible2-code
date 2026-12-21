"""Exclusive training, power-off and automatic activation, against a fake training service."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from app import after_training
from app import service as service_module
from enaible2_core.bundle import Registry
from enaible2_core.station import gpu
from enaible2_core.station.api import AUTO_ACTIVATION_REASON, HealthOut, ModelsOut, PowerOffOut
from tests.test_api import create, error, put_capture, shot
from tests.test_mirror_export import catalog_bytes


@pytest.fixture(autouse=True)
def fast_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service_module, "LOADER_TICK_S", 0.05)
    monkeypatch.setattr(after_training, "FOLLOW_UP_RETRY_S", 0.1)


def wait_for(condition: Callable[[], bool], timeout: float = 10.0, what: str = "") -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError(f"never reached: {what}")


class FakeTraining:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.training: int | None = None
        self.inference: int | None = None
        self.jobs: list[dict[str, Any]] = []
        self.reachable = True

    def take(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while self.training is None:
            self.training = gpu.try_lock(self.directory / gpu.TRAINING_LOCK)
            if self.training is None:
                assert time.monotonic() < deadline, "training.lock stays busy"
                time.sleep(0.01)
        while self.inference is None:
            self.inference = gpu.try_lock(self.directory / gpu.INFERENCE_LOCK)
            if self.inference is None:
                assert time.monotonic() < deadline, "inference does not release the GPU"
                time.sleep(0.01)

    def release(self) -> None:
        gpu.release(self.inference)
        gpu.release(self.training)
        self.inference = self.training = None

    def job(self, job_id: str, status: str, seq: int, candidate: str | None = None) -> None:
        self.jobs.append({"job_id": job_id, "status": status, "seq": seq, "candidate_bundle_id": candidate})

    def handler(self, request: httpx.Request) -> httpx.Response:
        if not self.reachable:
            raise httpx.ConnectError("training down")
        if request.url.path == "/jobs":
            ordered = sorted(self.jobs, key=lambda j: -j["seq"])
            current = next((j for j in ordered if j["status"] in ("queued", "running")), None)
            return httpx.Response(200, json={"current": current, "recent": ordered})
        return httpx.Response(200, json={"service": "training", "status": "ready", "ready": True})


@pytest.fixture
def locks(tmp_path: Path) -> Path:
    directory = tmp_path / "gpu-shared"
    directory.mkdir()
    return directory


@pytest.fixture
def fake(locks: Path) -> Iterator[FakeTraining]:
    training = FakeTraining(locks)
    yield training
    training.release()


@pytest.fixture
def power(tmp_path: Path) -> Path:
    directory = tmp_path / "power"
    directory.mkdir()
    return directory


def health(client: Any) -> HealthOut:
    return HealthOut.model_validate(client.get("/health").json())


def other_bundle(station: Path) -> tuple[str, str]:
    registry = Registry(station / "models")
    first = registry.active_id()
    assert first is not None
    return first, next(b for b in registry.ids() if b != first)


# ------------------------------------------------------------------ locks


def test_training_takes_the_gpu_and_gives_it_back(
    make_client: Any, controller: Any, fake: FakeTraining, locks: Path
) -> None:
    client = make_client(gpu_dir=locks, transport=httpx.MockTransport(fake.handler))
    service = client.app.state.service
    pipeline = controller.pipelines[-1]
    assert gpu.is_held(locks / gpu.INFERENCE_LOCK), "loaded means inference.lock is held"
    fake.take()
    assert service.host.loaded is None and pipeline.closed
    wait_for(lambda: health(client).inspection_blocked == "training", what="blocked")
    state = health(client)
    assert state.status == "starting" and not state.ready
    assert "training is running" in state.detail and state.bundle_id == pipeline.bundle_id
    assert client.get("/health/live").json() == {"ok": True}, "healthy for the host watchdog"
    loads = len(controller.loads)
    time.sleep(0.3)
    assert len(controller.loads) == loads, "nothing loads during training"
    fake.release()
    wait_for(lambda: service.host.loaded is not None, what="loaded again")
    assert health(client).ready and health(client).inspection_blocked is None
    assert gpu.is_held(locks / gpu.INFERENCE_LOCK)


def test_an_open_inspection_is_aborted_when_the_model_goes(
    make_client: Any, fake: FakeTraining, locks: Path
) -> None:
    client = make_client(gpu_dir=locks)
    create(client, "insp-train-01")
    fake.take()
    wait_for(lambda: client.get("/inspections/insp-train-01").json()["decision"] == "aborted")
    detail = client.get("/inspections/insp-train-01").json()
    assert detail["reason"] == "training"
    error(shot(client, "insp-train-01", 0), 409, "training_running")  # the GUI shows training


def test_what_is_refused_and_what_keeps_working_during_training(
    make_client: Any, controller: Any, fake: FakeTraining, locks: Path, station: Path
) -> None:
    controller.scenario = lambda _img: [2]
    client = make_client(gpu_dir=locks, transport=httpx.MockTransport(fake.handler))
    assert put_capture(client, "cap-train-01").status_code == 200
    create(client, "insp-train-02")
    fake.take()
    wait_for(lambda: client.app.state.service.host.blocked == "training")
    first, other = other_bundle(station)
    body = error(
        client.put(
            "/inspections/insp-train-03",
            json={"inspection_id": "insp-train-03", "bag_id": "P1", "bom": [{"class_id": 2, "qty": 1}]},
        ),
        409,
        "training_running",
    )
    assert body.detail == "Inspection not possible – training is running" and not body.retryable
    assert "training is running" in error(put_capture(client, "cap-train-02"), 409, "training_running").detail
    error(client.post(f"/models/{other}/activate", json={}), 409, "training_running")
    error(client.post("/models/rollback", json={}), 409, "training_running")
    # Reads, the data log, viewing/deleting captures and the proxy keep working
    assert client.get("/catalog").status_code == 200
    assert client.get("/config").status_code == 200
    assert ModelsOut.model_validate(client.get("/models").json()).active_id == first
    assert client.get("/inspections").status_code == 200
    assert client.get("/log/export.zip").status_code == 200
    assert client.get("/captures", params={"class_id": 90}).json()["n_images"] == 1
    assert client.get("/captures/cap-train-01/thumb.jpg").status_code == 200
    assert client.get("/training/jobs").status_code == 200
    assert put_capture(client, "cap-train-01").status_code == 200, "repeated: the stored result"
    # The capture export and the catalog mirror need no GPU
    assert client.get("/captures/export.zip").status_code == 200
    assert client.put("/catalog/mirror", content=catalog_bytes()).status_code == 200
    assert client.get("/catalog/mirror").status_code == 200
    assert client.delete("/captures/cap-train-01").status_code == 204


def test_a_restart_during_training_does_not_load(
    make_client: Any, controller: Any, fake: FakeTraining, locks: Path
) -> None:
    fake.take()
    client = make_client(gpu_dir=locks, wait=False)
    service = client.app.state.service
    wait_for(lambda: service.host.blocked == "training", what="blocked at start")
    time.sleep(0.3)
    assert controller.loads == [] and service.host.loaded is None
    assert health(client).inspection_blocked == "training"
    assert client.get("/catalog").status_code == 503, "never loaded: no catalog"
    fake.release()
    wait_for(lambda: service.host.loaded is not None, what="loaded after training")


def test_a_crashed_training_frees_the_gpu(make_client: Any, locks: Path) -> None:
    client = make_client(gpu_dir=locks)
    service = client.app.state.service
    code = (
        "import sys, time; sys.path[:0] = [p for p in sys.argv[2:]]\n"
        "from pathlib import Path\n"
        "from enaible2_core.station import gpu\n"
        "d = Path(sys.argv[1])\n"
        "t = gpu.try_lock(d / gpu.TRAINING_LOCK)\n"
        "while gpu.try_lock(d / gpu.INFERENCE_LOCK) is None: time.sleep(0.01)\n"
        "print('held', flush=True); time.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(locks), *sys.path], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "held"
        assert service.host.loaded is None
        child.kill()
        child.wait(timeout=10)
        wait_for(lambda: service.host.loaded is not None, what="loaded after the crash")
    finally:
        if child.poll() is None:
            child.kill()


def test_no_deadlock_under_random_interleavings(
    make_client: Any, controller: Any, fake: FakeTraining, locks: Path
) -> None:
    client = make_client(gpu_dir=locks, transport=httpx.MockTransport(fake.handler))
    service = client.app.state.service
    stop = threading.Event()
    faults: list[str] = []
    rng = random.Random(7)

    def traffic(n: int) -> None:
        k = 0
        while not stop.is_set():
            k += 1
            inspection = f"insp-stress-{n}-{k:04d}"
            body = {"inspection_id": inspection, "bag_id": "P1", "bom": [{"class_id": 2, "qty": 2}]}
            answer = client.put(f"/inspections/{inspection}", json=body)
            if answer.status_code == 200:
                code = shot(client, inspection, 0).status_code
                if code not in (200, 409, 503):
                    faults.append(f"shot {code}")
            elif answer.status_code not in (409, 503):
                faults.append(f"inspection {answer.status_code}")
            if put_capture(client, f"cap-stress-{n}-{k:04d}").status_code not in (200, 409, 503):
                faults.append("capture")
            if client.get("/health").status_code != 200:
                faults.append("health")

    threads = [threading.Thread(target=traffic, args=(n,), daemon=True) for n in range(3)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(12):
            time.sleep(rng.uniform(0.0, 0.15))
            fake.take(timeout=15.0)
            assert service.host.loaded is None, "training and model never on the GPU at the same time"
            time.sleep(rng.uniform(0.0, 0.1))
            fake.release()
            wait_for(lambda: service.host.loaded is not None, timeout=15.0, what="loaded again")
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in threads), "a thread hangs"
    assert faults == []
    assert service.watchdog.tripped is None


# ------------------------------------------------------------------ power-off


def test_poweroff_without_training_powers_both_off(
    make_client: Any, fake: FakeTraining, locks: Path, power: Path
) -> None:
    client = make_client(gpu_dir=locks, power_dir=power, transport=httpx.MockTransport(fake.handler))
    answer = client.post("/station/poweroff", json={"reason": "Feierabend"})
    assert answer.status_code == 202
    assert PowerOffOut.model_validate(answer.json()).workstation == "off"
    assert sorted(p.name for p in power.iterdir()) == ["request.json"]


def test_poweroff_during_training_switches_only_the_jetson_off(
    make_client: Any, fake: FakeTraining, locks: Path, power: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = make_client(gpu_dir=locks, power_dir=power)
    fake.take()
    answer = PowerOffOut.model_validate(client.post("/station/poweroff", json={"reason": "x"}).json())
    assert answer.accepted and answer.workstation == "stays_on" and "Jetson" in answer.detail
    assert sorted(p.name for p in power.iterdir()) == ["jetson-off.json"], "no request.json"
    client.get("/health")  # still within the grace period: requests in flight
    assert (power / "jetson-off.json").exists()
    monkeypatch.setattr(service_module, "JETSON_OFF_GRACE_S", 0.0)
    client.get("/health")  # the GUI host is back
    assert not (power / "jetson-off.json").exists()


def test_a_queued_job_without_the_lock_also_keeps_the_workstation_on(
    make_client: Any, fake: FakeTraining, locks: Path, power: Path
) -> None:
    fake.job("job-queued-01", "queued", 5)
    client = make_client(gpu_dir=locks, power_dir=power, transport=httpx.MockTransport(fake.handler))
    out = PowerOffOut.model_validate(client.post("/station/poweroff", json={}).json())
    assert out.workstation == "stays_on"
    fake.reachable = False  # without an answer only the lock counts
    (power / "jetson-off.json").unlink()
    assert PowerOffOut.model_validate(client.post("/station/poweroff", json={}).json()).workstation == "off"


@pytest.mark.parametrize(
    ("status", "smoke_ok", "jetson_back", "powers_off"),
    [
        ("succeeded", True, False, True),
        ("succeeded", True, True, False),
        ("succeeded", False, False, False),
        ("failed", True, False, False),
        ("cancelled", True, False, False),
        ("interrupted", True, False, False),
    ],
)
def test_after_training_the_workstation_powers_off_only_after_success(
    make_client: Any,
    controller: Any,
    fake: FakeTraining,
    locks: Path,
    power: Path,
    station: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    smoke_ok: bool,
    jetson_back: bool,
    powers_off: bool,
) -> None:
    first, other = other_bundle(station)
    fake.job("job-before-01", "succeeded", 1, None)
    client = make_client(gpu_dir=locks, power_dir=power, transport=httpx.MockTransport(fake.handler))
    service = client.app.state.service
    fake.take()
    fake.job("job-train-01", "running", 2, None)
    out = PowerOffOut.model_validate(client.post("/station/poweroff", json={"reason": "off"}).json())
    assert out.workstation == "stays_on"
    if jetson_back:
        monkeypatch.setattr(service_module, "JETSON_OFF_GRACE_S", 0.0)
        client.get("/health")
    fake.jobs[-1].update(status=status, candidate_bundle_id=other if status == "succeeded" else None)
    controller.fail_smoke = not smoke_ok
    fake.release()
    wait_for(lambda: service.host.loaded is not None and not service.after_training.pending, what="follow-up")
    assert (power / "request.json").exists() is powers_off
    if powers_off:
        assert not (power / "jetson-off.json").exists(), "the note is consumed"
        assert "job-train-01" in json.loads((power / "request.json").read_text())["reason"]
        assert service.host.loaded.bundle.bundle_id == other
    elif status == "succeeded" and not smoke_ok:
        assert service.host.loaded.bundle.bundle_id == first, "back after the smoke test"


# ------------------------------------------------------------------ automatic activation


def test_the_candidate_of_the_latest_success_is_activated_once(
    make_client: Any, fake: FakeTraining, station: Path
) -> None:
    first, other = other_bundle(station)
    fake.job("job-old-0001", "succeeded", 1, first)
    fake.job("job-new-0001", "succeeded", 2, other)
    fake.job("job-fail-001", "failed", 3, None)
    client = make_client(transport=httpx.MockTransport(fake.handler))
    service = client.app.state.service
    wait_for(lambda: not service.after_training.pending, what="follow-up")
    models = ModelsOut.model_validate(client.get("/models").json())
    assert models.active_id == other
    auto = models.auto_activation
    assert auto is not None and auto.job_id == "job-new-0001" and auto.outcome == "activated"
    assert health(client).auto_activation == auto
    history = Registry(station / "models").history()
    assert history[-1]["reason"] == AUTO_ACTIVATION_REASON + "job-new-0001"
    # The operator switches back; a restart never overrides that ("never active")
    assert client.post("/models/rollback", json={"reason": "operator"}).status_code == 200
    client.__exit__(None, None, None)
    again = make_client(transport=httpx.MockTransport(fake.handler))
    wait_for(lambda: not again.app.state.service.after_training.pending, what="follow-up")
    assert ModelsOut.model_validate(again.get("/models").json()).active_id == first
    restored = health(again).auto_activation
    assert restored is not None and restored.job_id == "job-new-0001", "from activations.jsonl"


def test_a_failed_smoke_test_is_shown_and_never_retried(
    make_client: Any, controller: Any, fake: FakeTraining, station: Path
) -> None:
    first, other = other_bundle(station)
    fake.job("job-bad-0001", "succeeded", 4, other)
    controller.fail_smoke = True
    client = make_client(transport=httpx.MockTransport(fake.handler))
    wait_for(lambda: not client.app.state.service.after_training.pending, what="follow-up")
    auto = health(client).auto_activation
    assert auto is not None and auto.outcome == "failed" and auto.bundle_id == other
    assert "not activated" in auto.detail and "previous model" in auto.detail
    assert ModelsOut.model_validate(client.get("/models").json()).active_id == first
    client.__exit__(None, None, None)
    controller.fail_smoke = False
    loads = len(controller.loads)
    again = make_client(transport=httpx.MockTransport(fake.handler))
    wait_for(lambda: not again.app.state.service.after_training.pending, what="follow-up")
    assert len(controller.loads) == loads + 1, "only the active model loaded, no second attempt"
    restored = health(again).auto_activation
    assert restored is not None and restored.outcome == "failed", "from activations.jsonl"


def test_a_read_error_while_activating_is_shown_and_the_loader_lives(
    make_client: Any, fake: FakeTraining, station: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, other = other_bundle(station)
    fake.job("job-read-0001", "succeeded", 1, other)

    def unreadable(*_args: Any, **_kwargs: Any) -> None:
        raise OSError("Input/output error")

    monkeypatch.setattr(Registry, "activate", unreadable)
    client = make_client(transport=httpx.MockTransport(fake.handler))
    service = client.app.state.service
    wait_for(lambda: not service.after_training.pending, what="follow-up")
    state = health(client)
    assert state.ready and state.auto_activation is not None
    assert state.auto_activation.outcome == "failed" and "Input/output" in state.auto_activation.detail
    assert Registry(station / "models").active_id() == first
    assert next(t for t in service._threads if t.name == "loader").is_alive()


def test_an_invalid_training_url_does_not_end_the_loader(make_client: Any) -> None:
    client = make_client(training_url="http://training:81oo")
    service = client.app.state.service
    time.sleep(0.4)
    assert next(t for t in service._threads if t.name == "loader").is_alive()
    assert health(client).ready and service.watchdog.check() is None
    answer = client.get("/training/jobs")
    assert answer.status_code == 503 and "PROD_TRAINING_URL" in answer.json()["detail"]


def test_a_failed_loader_pass_is_repeated(make_client: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client = make_client()
    service = client.app.state.service
    calls: list[int] = []

    def broken() -> None:
        calls.append(1)
        raise OSError("registry unreadable")

    monkeypatch.setattr(service.after_training, "follow_up", broken)
    wait_for(lambda: len(calls) >= 2, what="a second pass")
    assert next(t for t in service._threads if t.name == "loader").is_alive()


def test_unreachable_training_is_asked_again_later(
    make_client: Any, fake: FakeTraining, station: Path
) -> None:
    _first, other = other_bundle(station)
    fake.job("job-late-0001", "succeeded", 1, other)
    fake.reachable = False
    client = make_client(transport=httpx.MockTransport(fake.handler))
    service = client.app.state.service
    time.sleep(0.4)
    assert service.after_training.pending and Registry(station / "models").active_id() != other
    fake.reachable = True
    wait_for(lambda: not service.after_training.pending, what="follow-up")
    assert Registry(station / "models").active_id() == other


def test_without_the_lock_dir_inspection_goes_on_with_a_warning(make_client: Any, tmp_path: Path) -> None:
    client = make_client(gpu_dir=tmp_path / "missing")
    state = health(client)
    assert state.ready and state.status == "degraded"
    assert any("GPU locks missing" in w for w in state.warnings)
    create(client, "insp-nolock-1")
    assert shot(client, "insp-nolock-1", 0).status_code == 200


def test_a_second_inference_on_the_same_gpu_does_not_load(
    make_client: Any, controller: Any, locks: Path
) -> None:
    make_client(gpu_dir=locks)
    second = make_client(gpu_dir=locks, wait=False, log_dir=locks.parent / "log-2")
    wait_for(lambda: second.app.state.service.host.load_error is not None, what="load error")
    state = health(second)
    assert state.status == "error" and state.inspection_blocked is None
    assert "inference.lock" in state.detail
