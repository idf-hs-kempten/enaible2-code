import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from conftest import process_until, review_all
from enaible2_gui.backend.services.sqlite_repository import SqliteRepository
from enaible2_gui.client.api import ApiError, ClientClosedError, StationClient, TransportError
from enaible2_gui.controllers import CaptureController, CatalogController, TrainingController
from test_settings_wizard import station as station


def _make(station, database):
    repo = SqliteRepository(database)
    cap = CaptureController(station, CatalogController(repo, station.state))
    return repo, cap


def _series(cap):
    assert process_until(lambda: cap.readyToCapture)
    cap.capturePlacement()
    assert process_until(lambda: not cap.running, 10)
    assert cap.reviewing


def _finish(cap):
    while True:
        _series(cap)
        review_all(cap)
        if cap.allDone:
            return cap.finish()
        cap.nextPlacement()


def test_close_waits_for_active_http_request_and_refuses_new_ones():
    entered, release = threading.Event(), threading.Event()

    class Transport(httpx.MockTransport):
        closed = False

        def close(self):
            self.closed = True

    def handle(request):
        entered.set()
        assert release.wait(5)
        assert not transport.closed
        return httpx.Response(200)

    transport = Transport(handle)
    client = StationClient("http://station", transport=transport)
    with ThreadPoolExecutor() as pool:
        future = pool.submit(client.health_live)
        try:
            assert entered.wait(5)
            client.close()
            assert not transport.closed
            with pytest.raises(ClientClosedError):
                pool.submit(client.health_live).result(5)
        finally:
            release.set()
        assert future.result(5)
    assert transport.closed and client._http is None
    client.close()  # idempotent; never reopens the shared client


@pytest.mark.parametrize("adding", [False, True])
def test_failed_abort_is_retried_after_restart_and_keeps_saved_images(station, tmp_path, adding):
    old = set(station.fake.add_captures(0, 4, prefix="saved"))
    other = set(station.fake.add_captures(1, 2, prefix="other"))
    database = tmp_path / "catalog.db"
    repo, cap = _make(station, database)
    assert (cap.beginAdd(0) if adding else cap.begin("TEST-CLEANUP", "")) == ""
    _series(cap)
    provisional = set(station.fake.captures) - old - other
    assert len(provisional) == 3
    station.fake.down = True
    cap.abort()
    cap.shutdown()
    assert repo.has_pending_captures(station.client.base_url)
    repo._conn.close()
    station.fake.down = False
    restarted_repo, restarted = _make(station, database)
    assert process_until(lambda: set(station.fake.captures) == old | other)
    assert process_until(lambda: not restarted_repo.has_pending_captures(station.client.base_url))
    assert process_until(
        lambda: all(not (station.preview_dir / f"{cid}.jpg").exists() for cid in provisional)
    )
    restarted.shutdown()
    restarted_repo._conn.close()


@pytest.mark.parametrize("adding", [False, True])
def test_saved_images_are_released_atomically_and_survive_restart(station, tmp_path, adding):
    old = set(station.fake.add_captures(0, 4, prefix="saved"))
    database = tmp_path / "catalog.db"
    repo, cap = _make(station, database)
    assert (cap.beginAdd(0) if adding else cap.begin("TEST-KEEP", "")) == ""
    number = _finish(cap)
    assert number >= 0 and repo.get_part(number).images > 0
    assert not repo.has_pending_captures(station.client.base_url)
    saved = set(station.fake.captures)
    assert old <= saved
    cap.shutdown()
    repo._conn.close()
    restarted_repo, restarted = _make(station, database)
    assert not restarted_repo.has_pending_captures(station.client.base_url)
    assert set(station.fake.captures) == saved
    assert restarted_repo.get_part(number) is not None
    restarted.shutdown()
    restarted_repo._conn.close()


def test_crash_with_provisional_uploads_is_recovered_without_an_abort(station, tmp_path):
    database = tmp_path / "catalog.db"
    repo, cap = _make(station, database)
    cap.begin("TEST-CRASH", "")
    _series(cap)
    assert repo.has_pending_captures(station.client.base_url)
    assert repo._conn.execute("SELECT DISTINCT cleanup FROM capture_uploads").fetchall() == [(0,)]
    # Simulate process death: no abort, no GUI callbacks, no cleanup flag written.
    cap._cleanup.stop(0)
    cap._cleanup._thread.join(5)
    restarted_repo, restarted = _make(station, database)
    assert process_until(lambda: not station.fake.captures)
    assert process_until(lambda: not restarted_repo.has_pending_captures(station.client.base_url))
    cap.shutdown()
    restarted.shutdown()
    repo._conn.close()
    restarted_repo._conn.close()


def test_failed_catalog_commit_rolls_back_part_and_cleanup_release(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    cap.begin("TEST-ATOMIC", "")
    number = cap.classNumber
    while not cap.allDone:
        _series(cap)
        review_all(cap)
        if not cap.allDone:
            cap.nextPlacement()
    saved = set(station.fake.captures)

    def fail(_session):
        raise OSError("simulated disk failure")

    with monkeypatch.context() as patch:
        patch.setattr(repo, "_commit_captures", fail)
        assert cap.finish() == -1
    assert "Saving failed" in cap.error
    assert cap.active and repo.get_part(number) is None
    assert repo.has_pending_captures(station.client.base_url)
    assert set(station.fake.captures) == saved
    assert cap.finish() == number
    assert not repo.has_pending_captures(station.client.base_url)
    cap.shutdown()
    assert set(station.fake.captures) == saved
    repo._conn.close()


def test_discard_is_retried_and_cannot_be_confirmed_or_saved_while_pending(station, tmp_path):
    repo, cap = _make(station, tmp_path / "catalog.db")
    old = set(station.fake.add_captures(0, 4, prefix="saved"))
    cap.beginAdd(0)
    _series(cap)
    unwanted = cap.reviewItem["id"]
    station.fake.down = True
    cap.discard(unwanted)
    assert cap.discarding
    cap.confirm(unwanted)
    assert not cap.reviewItem["confirmed"] and cap.finish() == -1
    assert unwanted in station.fake.captures
    station.fake.down = False
    cap._cleanup._wake.set()
    assert process_until(lambda: unwanted not in station.fake.captures and not cap.discarding)
    assert cap.placementCount == 2
    cap.abort()
    assert process_until(lambda: set(station.fake.captures) == old)
    cap.shutdown()
    repo._conn.close()


def test_cleanup_continues_after_one_capture_is_refused_and_retries_it(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    saved = set(station.fake.add_captures(0, 2, prefix="saved"))
    blocked_id, deletable_id = station.fake.add_captures(0, 2, prefix="unwanted")
    blocked = threading.Event()
    blocked.set()
    original = station.client.delete_capture

    def delete(capture_id, **kwargs):
        if capture_id == blocked_id and blocked.is_set():
            raise ApiError(409, "in_use", "capture temporarily in use")
        return original(capture_id, **kwargs)

    monkeypatch.setattr(station.client, "delete_capture", delete)
    try:
        cap._cleanup.queue([blocked_id, deletable_id])
        assert process_until(lambda: deletable_id not in station.fake.captures)
        assert process_until(
            lambda: repo._conn.execute("SELECT capture_id FROM capture_uploads").fetchall() == [(blocked_id,)]
        )
        assert set(station.fake.captures) == saved | {blocked_id}
        blocked.clear()
        cap._cleanup._wake.set()
        assert process_until(lambda: not repo.has_pending_captures(station.client.base_url))
        assert set(station.fake.captures) == saved
    finally:
        blocked.clear()
        cap.shutdown()
        repo._conn.close()


def test_shutdown_during_a_put_response_keeps_cleanup_id_for_next_start(station, tmp_path, monkeypatch):
    database = tmp_path / "catalog.db"
    repo, cap = _make(station, database)
    entered, release = threading.Event(), threading.Event()
    original = station.client.put_capture

    def slow_response(*args, **kwargs):
        response = original(*args, **kwargs)
        entered.set()  # the server stored it; the GUI has not received the response
        assert release.wait(10)
        return response

    monkeypatch.setattr(station.client, "put_capture", slow_response)
    cap.begin("TEST-INFLIGHT", "")
    cap.capturePlacement()
    try:
        assert entered.wait(5)
        assert repo.has_pending_captures(station.client.base_url)
        cap.shutdown()
        station.client.close()
    finally:
        release.set()
    assert process_until(lambda: not cap._cleanup._inflight)
    station.client = StationClient(station.client.base_url, transport=station.fake.transport)
    restarted_repo, restarted = _make(station, database)
    assert process_until(lambda: not station.fake.captures)
    assert process_until(lambda: not restarted_repo.has_pending_captures(station.client.base_url))
    restarted.shutdown()
    repo._conn.close()
    restarted_repo._conn.close()


def test_cleanup_never_targets_a_different_workstation(station, tmp_path):
    repo, cap = _make(station, tmp_path / "catalog.db")
    foreign = station.fake.add_captures(0, 1, prefix="foreign")[0]
    with repo._conn:
        repo._conn.execute(
            "INSERT INTO capture_uploads (capture_id, endpoint, session, cleanup) VALUES (?, ?, ?, ?)",
            (foreign, "http://other-station", "other", 1),
        )
    cap.shutdown()
    assert foreign in station.fake.captures
    assert not repo.has_pending_captures(station.client.base_url)
    assert repo.has_pending_captures("http://other-station")
    repo._conn.close()


def test_training_waits_until_unwanted_captures_have_been_removed(station, tmp_path):
    repo, cap = _make(station, tmp_path / "catalog.db")
    cap.begin("TEST-TRAINING", "")
    assert _finish(cap) >= 0
    station.monitor.refresh(catalog=False, config=False)
    number = repo.list_parts()[-1].class_number
    assert process_until(
        lambda: (found := station.state.capture_set(number)) is not None and found.n_images >= 12
    )
    training = TrainingController(station, repo)
    assert training.canStart
    cap.beginAdd(number)
    _series(cap)
    assert training.capturesPending and not training.canStart
    station.fake.down = True
    cap.abort()
    assert training.capturesPending
    training.start()
    assert not station.fake.jobs
    station.fake.down = False
    cap._cleanup._wake.set()
    assert process_until(lambda: not training.capturesPending)
    assert training.canStart
    cap.shutdown()
    repo._conn.close()


def test_an_early_404_does_not_forget_a_put_with_a_lost_response(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    cap.begin("TEST-LATE", "")
    capture_id = "lost0x00000".ljust(32, "0")
    attempts = []
    original = station.client.delete_capture

    def deleted(cid, **kwargs):
        original(cid, **kwargs)
        attempts.append(cid)

    monkeypatch.setattr(station.client, "delete_capture", deleted)
    cap._cleanup.register(capture_id, cap._journal_session, 60)
    cap._cleanup.upload_finished(capture_id)
    cap.abort()
    assert process_until(lambda: capture_id in attempts)
    # The first DELETE answered 404, but the server may still finish its old PUT.
    assert repo.has_pending_captures(station.client.base_url)
    assert station.fake.add_captures(0, 1, prefix="lost") == [capture_id]
    cap._cleanup._wake.set()
    assert process_until(lambda: capture_id not in station.fake.captures)
    assert repo.has_pending_captures(station.client.base_url)
    # Expiry of the upload/retry window (monotonic); only now may the
    # tombstone disappear.
    base = cap._cleanup._clock
    cap._cleanup._clock = lambda: base() + 2 * 60 + 61
    cap._cleanup._wake.set()
    assert process_until(lambda: not repo.has_pending_captures(station.client.base_url))
    cap.shutdown()
    repo._conn.close()


def test_add_images_waits_for_the_server_count_before_allocating_an_exemplar(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    old = set(station.fake.add_captures(0, 4, prefix="saved"))
    original = station.client.list_captures
    release = threading.Event()

    def delayed(class_id):
        assert release.wait(5)
        return original(class_id)

    monkeypatch.setattr(station.client, "list_captures", delayed)
    try:
        assert cap.beginAdd(0) == ""
        assert not cap.readyToCapture
        cap.capturePlacement()
        assert not cap.running and set(station.fake.captures) == old
    finally:
        release.set()
    assert process_until(lambda: cap.readyToCapture)
    _series(cap)
    new = [out for cid, (out, _) in station.fake.captures.items() if cid not in old]
    assert len(new) == 3 and all(out.exemplar > 1 for out in new)
    assert cap.placementCount == 3
    cap.shutdown()
    repo._conn.close()


def test_a_locked_preview_remains_in_the_cleanup_queue(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    cap.begin("TEST-PREVIEW", "")
    _series(cap)
    capture_id = cap.reviewItem["id"]
    preview = station.preview_dir / f"{capture_id}.jpg"
    assert preview.is_file()
    original = Path.unlink
    locked, attempted = threading.Event(), threading.Event()
    locked.set()

    def unlink(path, *args, **kwargs):
        if path == preview and locked.is_set():
            attempted.set()
            raise PermissionError("preview held open")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    cap.discard(capture_id)
    assert process_until(attempted.is_set)
    assert capture_id not in station.fake.captures and preview.exists()
    assert cap.discarding
    assert repo._conn.execute("SELECT 1 FROM capture_uploads WHERE capture_id = ?", (capture_id,)).fetchone()
    locked.clear()
    cap._cleanup._wake.set()
    assert process_until(lambda: not preview.exists() and not cap.discarding)
    cap.shutdown()
    repo._conn.close()


def test_a_briefly_locked_preview_does_not_delay_the_discard(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    cap.begin("TEST-BRIEF-LOCK", "")
    _series(cap)
    capture_id = cap.reviewItem["id"]
    preview = station.preview_dir / f"{capture_id}.jpg"
    original = Path.unlink
    refusals = []

    def unlink(path, *args, **kwargs):
        if path == preview and len(refusals) < 2:
            refusals.append(path)
            raise PermissionError("preview held open")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    cap.discard(capture_id)
    # Well below the 5 s until the next sweep, and nobody wakes the cleanup.
    assert process_until(lambda: not cap.discarding, 2.5)
    assert len(refusals) == 2 and not preview.exists() and cap.placementCount == 2
    cap.shutdown()
    repo._conn.close()


def test_the_ui_lets_go_of_a_preview_before_it_is_deleted(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    cap.begin("TEST-ORDER", "")
    _series(cap)
    capture_id = cap.reviewItem["id"]
    seen = []
    original = cap._cleanup.wake

    def wake():
        seen.append([c["discarding"] for c in cap.placementCaptures])
        original()

    monkeypatch.setattr(cap._cleanup, "wake", wake)
    cap.discard(capture_id)
    assert seen == [[True, False, False]]
    assert process_until(lambda: not cap.discarding)
    cap.abort()
    assert seen[1:] == [[]]
    cap.shutdown()
    repo._conn.close()


def test_a_failed_existing_count_does_not_upload_into_an_unknown_exemplar(station, tmp_path, monkeypatch):
    repo, cap = _make(station, tmp_path / "catalog.db")
    old = set(station.fake.add_captures(0, 4, prefix="saved"))

    def failed(_class_id):
        raise TransportError("unreachable")

    monkeypatch.setattr(station.client, "list_captures", failed)
    cap.beginAdd(0)
    assert process_until(lambda: not cap.active)
    assert not cap.readyToCapture and "count" in cap.error
    cap.capturePlacement()
    assert not cap.running and set(station.fake.captures) == old
    cap.shutdown()
    repo._conn.close()


def test_the_upload_window_restarts_with_the_process_and_ignores_the_wall_clock(
    station, tmp_path, monkeypatch
):
    import time

    from enaible2_gui.core.capture_cleanup import CaptureCleanup

    database = tmp_path / "catalog.db"
    repo = SqliteRepository(database)
    endpoint = station.client.base_url
    with repo._conn:
        repo._conn.execute(
            "INSERT INTO capture_uploads (capture_id, endpoint, session, cleanup, uncertain_s) "
            "VALUES ('unconfirmed', ?, 's', 1, 180.0)",
            (endpoint,),
        )
    repo._conn.close()
    repo = SqliteRepository(database)
    monkeypatch.setattr(time, "time", lambda: 0.0)  # the wall clock plays no role at all
    now = [1000.0]
    cleanup = CaptureCleanup(
        database, station.client, tmp_path / "previews", lambda _: None, clock=lambda: now[0]
    )
    try:
        assert process_until(
            lambda: repo._conn.execute("SELECT attempts FROM capture_uploads").fetchone()[0] >= 1
        )
        assert repo.has_pending_captures(endpoint), "window started anew with this process"
        now[0] += 181
        cleanup._wake.set()
        assert process_until(lambda: not repo.has_pending_captures(endpoint))
    finally:
        cleanup.stop()
        repo._conn.close()
