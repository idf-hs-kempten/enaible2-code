"""The lock order from docs/ARCHITECTURE.md, checked on every API path with counting locks."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, ClassVar

from enaible2_core.bundle import Registry
from enaible2_core.station import gpu
from enaible2_core.station.config import StationConfig
from tests.test_api import create, put_capture, shot
from tests.test_mirror_export import catalog_bytes

_held = threading.local()
CLAIMS: list[str] = []


class RankedLock:
    violations: ClassVar[list[str]] = []

    def __init__(self, name: str, rank: int, inner: Any, *, reentrant: bool = False) -> None:
        self.name, self.rank, self.inner, self.reentrant = name, rank, inner, reentrant

    def _stack(self) -> list[RankedLock]:
        if not hasattr(_held, "stack"):
            _held.stack = []
        stack: list[RankedLock] = _held.stack
        return stack

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        stack = self._stack()
        if not (self.reentrant and self in stack):
            for other in stack:
                if other.rank >= self.rank:
                    RankedLock.violations.append(
                        f"{self.name} (rank {self.rank}) under {other.name} (rank {other.rank})"
                    )
        got = bool(self.inner.acquire(blocking, timeout))
        if got:
            stack.append(self)
        return got

    def release(self) -> None:
        stack = self._stack()
        for n in range(len(stack) - 1, -1, -1):
            if stack[n] is self:
                del stack[n]
                break
        self.inner.release()

    def __enter__(self) -> RankedLock:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _instrument(service: Any) -> None:
    RankedLock.violations = []
    service.host.admin_lock = RankedLock("admin_lock", 1, service.host.admin_lock)
    service.host.gpu_lock = RankedLock("gpu_lock", 4, service.host.gpu_lock)
    service.inspections.sessions_lock = RankedLock("sessions_lock", 5, service.inspections.sessions_lock)
    service.datalog._lock = RankedLock("DataLog._lock", 7, service.datalog._lock, reentrant=True)
    service.captures.lock = RankedLock("captures.lock", 8, service.captures.lock)
    service.teach_in.render_slots = RankedLock("render_slots", 8, service.teach_in.render_slots)
    service.host.resolver._lock = RankedLock("PolicyResolver._lock", 8, service.host.resolver._lock)
    share = service.host.gpu_share
    share._guard = RankedLock("GpuShare._guard", 8, share._guard)
    claim = share.claim
    flock = RankedLock("take inference.lock", 2, threading.Lock())

    def ranked_claim() -> Any:
        CLAIMS.append(threading.current_thread().name)
        with flock:
            return claim()

    share.claim = ranked_claim


def _new_session_locks(service: Any) -> None:
    for session in service.inspections.sessions.values():
        if not isinstance(session.lock, RankedLock):
            session.lock = RankedLock(
                f"session.lock {session.inspection_id}", 5, session.lock, reentrant=True
            )


def test_every_api_path_takes_locks_in_rank_order(make_client: Any, controller: Any, station: Any) -> None:
    client = make_client(training_url=None)
    service = client.app.state.service
    _instrument(service)
    registry = Registry(station / "models")
    first = registry.active_id()
    other = next(b for b in registry.ids() if b != first)

    create(client, "insp-lock-01")
    _new_session_locks(service)
    assert shot(client, "insp-lock-01", 0, kind="shake").status_code == 200
    create(client, "insp-lock-02")  # supersedes insp-lock-01
    _new_session_locks(service)
    assert client.post("/inspections/insp-lock-02/abort", json={"reason": "x"}).status_code == 200
    config = StationConfig()
    changed = config.model_copy(update={"pool": config.pool.model_copy(update={"w_out": 0.1})})
    assert client.put("/config", json=changed.model_dump(mode="json")).status_code == 200
    assert client.post(f"/models/{other}/activate", json={"reason": "t"}).status_code == 200
    assert client.post("/models/rollback", json={"reason": "t"}).status_code == 200
    assert put_capture(client, "cap-lock-01").status_code == 200
    assert client.get("/captures/cap-lock-01/preview.jpg").status_code == 200
    assert client.get("/captures/cap-lock-01/thumb.jpg").status_code == 200
    assert client.delete("/captures", params={"class_id": 90}).status_code == 200
    assert client.get("/log/export.zip").status_code == 200
    assert client.get("/captures/export.zip").status_code == 200
    assert client.get("/captures/export/info").status_code == 200
    assert client.put("/catalog/mirror", content=catalog_bytes()).status_code == 200
    assert client.get("/catalog/mirror").status_code == 200
    assert client.get("/inspections").status_code == 200
    assert client.get("/health").status_code == 200
    service.disk_pass()
    service.inspections.expire(now=1e12)
    # Training takes the GPU (unload under admin_lock + gpu_lock) and gives it back.
    create(client, "insp-lock-03")
    _new_session_locks(service)
    CLAIMS.clear()
    _train_once(service.settings.gpu_dir, service)
    assert service.host.loaded is not None
    assert "loader" in CLAIMS, "reloading took inference.lock through the wrapper"
    assert RankedLock.violations == []


def _train_once(directory: Path, service: Any) -> None:
    training = gpu.try_lock(directory / gpu.TRAINING_LOCK)
    inference = None
    deadline = time.monotonic() + 15
    try:
        while inference is None:
            assert time.monotonic() < deadline, "inference does not release the GPU"
            inference = gpu.try_lock(directory / gpu.INFERENCE_LOCK)
            time.sleep(0.01)
        assert service.host.loaded is None
    finally:
        gpu.release(inference)
        gpu.release(training)
    while service.host.loaded is None:
        assert time.monotonic() < deadline + 15, "not reloaded after training"
        time.sleep(0.01)


def test_config_and_activation_cannot_interleave(make_client: Any, controller: Any, station: Any) -> None:
    client = make_client()
    service = client.app.state.service
    _instrument(service)
    registry = Registry(station / "models")
    first = registry.active_id()
    other = next(b for b in registry.ids() if b != first)
    config = StationConfig()
    changed = config.model_copy(update={"pool": config.pool.model_copy(update={"w_out": 0.1})})
    answers: list[int] = []
    threads = [
        threading.Thread(
            target=lambda: answers.append(
                client.post(f"/models/{other}/activate", json={"reason": "race"}).status_code
            )
        ),
        threading.Thread(
            target=lambda: answers.append(
                client.put("/config", json=changed.model_dump(mode="json")).status_code
            )
        ),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert sorted(answers) == [200, 200]
    loaded = service.host.loaded
    assert loaded is not None and loaded.bundle.bundle_id == other
    assert loaded.policy.policy.config_hash == service.config.current.pool.config_hash()
    assert RankedLock.violations == []
