"""Watchdog: hung GPU work and dead threads end the process; `/health/live` tells Docker."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from enaible2_core.station.api import ErrorOut, HealthOut
from inference.settings import ServiceSettings
from inference.watchdog import EXIT_CODE, Watchdog
from tests.test_api import create, shot


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _dog(tmp_path: Path, clock: Clock, exits: list[int]) -> Watchdog:
    return Watchdog(
        tmp_path / "log" / "watchdog.jsonl",
        stamp=lambda: {"boot_seq": 3, "mono_s": 12.5, "wall": "2026-01-01T00:00:00.000+00:00"},
        exit=exits.append,
        clock=clock,
    )


def test_work_past_its_limit_trips(tmp_path: Path) -> None:
    clock, exits = Clock(), []
    dog = _dog(tmp_path, clock, exits)
    with dog.busy("shot", 120.0):
        clock.now += 100
        assert dog.check() is None
        assert dog.current() == ("shot", 100.0)
        clock.now += 30
        reason = dog.check()
        assert reason and reason.startswith("shot still running after 130 s")
        dog.trip(reason)
        dog.trip("again")  # one-way door: recorded once
    assert dog.current() is None
    assert exits == [EXIT_CODE] and dog.tripped == reason
    lines = (tmp_path / "log" / "watchdog.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    assert len(lines) == 1 and record["reason"] == reason and record["boot_seq"] == 3
    assert dog.restarts() == 1
    assert dog.check() == reason, "stays tripped"


def test_dead_or_silent_threads_trip_only_while_required(tmp_path: Path) -> None:
    clock, exits = Clock(), []
    dog = _dog(tmp_path, clock, exits)
    finished = threading.Thread(target=lambda: None)
    finished.start()
    finished.join()
    loaded = {"yes": False}
    dog.watch("loader", finished, silent_s=900, required=lambda: not loaded["yes"])
    assert dog.check() == "thread loader is dead"
    loaded["yes"] = True  # the loader ends by design once a model is loaded
    assert dog.check() is None

    alive = threading.Event()
    worker = threading.Thread(target=alive.wait, daemon=True)
    worker.start()
    dog.watch("janitor", worker, silent_s=300)
    clock.now += 299
    assert dog.check() is None
    dog.beat("janitor")
    clock.now += 299
    assert dog.check() is None, "the beat reset the silence"
    clock.now += 2
    assert (dog.check() or "").startswith("thread janitor silent for 301 s")
    alive.set()
    assert exits == [], "check() has no side effects"


def test_hung_shot_trips_and_live_says_503(make_client: Any, controller: Any) -> None:
    client = make_client(stall_shot_s=0.3, watchdog_interval_s=0.05, shot_deadline_s=1.0)
    service = client.app.state.service
    exits: list[int] = []
    service.watchdog.exit = exits.append
    assert client.get("/health/live").status_code == 200
    create(client)
    controller.block.clear()  # analyse hangs, as a stuck CUDA call would
    try:
        response = shot(client, "insp-0001", 0)
        assert response.status_code == 503
        deadline = time.monotonic() + 5
        while not exits and time.monotonic() < deadline:
            time.sleep(0.02)
        assert exits == [EXIT_CODE]
        live = client.get("/health/live")
        assert live.status_code == 503
        body = ErrorOut.model_validate(live.json())
        assert body.error_code == "not_live" and "shot still running" in body.detail
        health = HealthOut.model_validate(client.get("/health").json())
        assert health.status == "error" and not health.ready
        assert health.busy == "shot" and health.busy_s is not None and health.restarts == 1
    finally:
        controller.block.set()
    record = json.loads(service.settings.watchdog_journal.read_text().splitlines()[0])
    assert record["exit"] == EXIT_CODE and record["boot_seq"] >= 1 and "mono_s" in record


def test_a_model_that_hangs_while_loading_for_an_activation_trips(
    make_client: Any, controller: Any, station: Path
) -> None:
    client = make_client(stall_admin_s=0.3, watchdog_interval_s=0.05)
    service = client.app.state.service
    exits: list[int] = []
    service.watchdog.exit = exits.append
    other = next(i for i in service.host.registry.ids() if i != service.host.registry.active_id())
    controller.block.clear()
    request = threading.Thread(
        target=lambda: client.post(f"/models/{other}/activate", json={"reason": "test"}),
        daemon=True,
    )
    request.start()
    try:
        deadline = time.monotonic() + 5
        while not exits and time.monotonic() < deadline:
            time.sleep(0.02)
        assert exits == [EXIT_CODE] and "model load" in (service.watchdog.tripped or "")
    finally:
        controller.block.set()
        request.join(timeout=10)


def test_loader_keeps_beating_after_loading_and_live_stays_ok(make_client: Any) -> None:
    client = make_client(watchdog_interval_s=0.05)
    service = client.app.state.service
    loader = next(t for t in service._threads if t.name == "loader")
    loader.join(timeout=1.5)
    assert loader.is_alive()
    time.sleep(0.2)
    assert client.get("/health/live").json() == {"ok": True}
    assert service.watchdog.tripped is None
    health = HealthOut.model_validate(client.get("/health").json())
    assert health.busy is None and health.restarts == 0


def test_stall_limits_from_env() -> None:
    settings = ServiceSettings.from_env({"PROD_STALL_SHOT_S": "60", "PROD_STALL_ADMIN_S": "soon"})
    assert settings.stall_shot_s == 60.0 and settings.stall_admin_s == 900.0
    assert settings.stall_capture_s == 180.0 and settings.stall_thread_s == 300.0
    assert len(settings.errors) == 1 and "PROD_STALL_ADMIN_S" in settings.errors[0]
    assert str(settings.boot_path) == "/station/data/boot.json"
    assert str(settings.watchdog_journal) == "/station/data/log/watchdog.jsonl"


def test_the_peers_thread_survives_any_error(make_client: Any, monkeypatch: Any) -> None:
    import httpx

    calls: list[int] = []

    def broken(self: Any) -> bool:
        calls.append(1)
        raise httpx.InvalidURL("bad url")

    from app.training_proxy import TrainingProxy

    monkeypatch.setattr(TrainingProxy, "reachable", broken)
    client = make_client(peer_poll_s=1.0)
    service = client.app.state.service
    deadline = time.monotonic() + 5
    while len(calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(calls) >= 2
    peers = next(t for t in service._threads if t.name == "peers")
    assert peers.is_alive() and service.peers == {"training": False}
    assert service.liveness() is None
