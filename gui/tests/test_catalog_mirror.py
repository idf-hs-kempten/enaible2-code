from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import httpx
import pytest

from enaible2_gui.backend.models import Bag, BagPart, Part
from enaible2_gui.backend.services import SqliteRepository, open_catalog
from enaible2_gui.backend.services.sqlite_repository import CORRUPT_SUFFIX, catalog_notice_text
from enaible2_gui.client.api import StationClient
from enaible2_gui.client.fake_server import FakeStation
from enaible2_gui.core.catalog_mirror import (
    RETRY_S,
    SHA_RETRIES,
    STATE_FILE,
    CatalogMirror,
    MirrorStatus,
    PreparedRestore,
    snapshot_bytes,
)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _puts(fake: FakeStation) -> list[tuple[str, str]]:
    return [r for r in fake.requests if r == ("PUT", "/catalog/mirror")]


def _local_bag(repo: SqliteRepository, bag_id: str = "999001", p_number: int = 9001) -> None:
    repo.upsert_bag(
        Bag(id=bag_id, p_number=p_number, parts=[BagPart(class_number=0, qty=2)], locally_edited=True)
    )


def _temp_leftovers(directory: Path) -> list[str]:
    return sorted(
        p.name for p in directory.iterdir() if p.name.startswith((".catalog-mirror-", ".catalog-restore-"))
    )


def _corrupt(db: Path) -> None:
    data = bytearray(db.read_bytes())
    data[4096:8192] = b"\xff" * 4096
    db.write_bytes(bytes(data))


@pytest.fixture
def fake() -> FakeStation:
    return FakeStation()


@pytest.fixture
def client(fake: FakeStation) -> StationClient:
    return StationClient("http://station", transport=fake.transport)


@pytest.fixture
def repo(tmp_path):
    repository = SqliteRepository(tmp_path / "catalog.db")
    yield repository
    repository.close()


def make_mirror(repo, client, tmp_path, clock, **kw) -> tuple[CatalogMirror, list[MirrorStatus], list]:
    statuses: list[MirrorStatus] = []
    notices: list[tuple[str, str]] = []
    restores: list[PreparedRestore] = []
    mirror = CatalogMirror(
        repo.path,
        client,
        tmp_path,
        debounce_s=30.0,
        interval_s=3600.0,
        clock=clock,
        on_status=statuses.append,
        on_notice=lambda old, new: notices.append((old, new)),
        on_restore=kw.pop("on_restore", restores.append),
        **kw,
    )
    repo.add_change_listener(mirror.notify_changed)
    return mirror, statuses, [notices, restores]


def test_snapshot_is_consistent_self_contained_and_leaves_no_temp_file(repo, tmp_path):
    _local_bag(repo)
    writer = sqlite3.connect(str(repo.path), timeout=5)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("DELETE FROM bags")  # uncommitted: must not end up in the copy
    try:
        data = snapshot_bytes(repo.path, tmp_path)
    finally:
        writer.rollback()
        writer.close()
    assert data[:16] == b"SQLite format 3\x00"
    assert data[18:20] == b"\x01\x01", "rollback journal, no WAL"
    assert _temp_leftovers(tmp_path) == []
    copy = tmp_path / "copy.db"
    copy.write_bytes(data)
    conn = sqlite3.connect(str(copy))
    try:
        assert conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert conn.execute("SELECT COUNT(*) FROM bags WHERE id = '999001'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM parts").fetchone()[0] == len(repo.list_parts())
    finally:
        conn.close()
    assert snapshot_bytes(repo.path, tmp_path) == data, "unchanged: same bytes (workstation: unchanged)"


def test_upload_after_start_debounced_after_changes_and_periodic(repo, client, fake, tmp_path):
    clock = Clock()
    mirror, statuses, _ = make_mirror(repo, client, tmp_path, clock)
    mirror.step()  # once after start
    assert len(_puts(fake)) == 1 and fake.mirrors[-1][0].seq == 1
    assert statuses[-1].state == "ok" and statuses[-1].overview()["detail"] == "version 1 on the workstation"

    clock.t += 10
    _local_bag(repo)
    clock.t += 20
    _local_bag(repo, "999002", 9002)  # a second change extends the pause
    assert mirror.client_seq == 2
    clock.t += 29
    assert 0 < mirror.step() <= 1.0 and len(_puts(fake)) == 1
    clock.t += 1
    mirror.step()
    assert len(_puts(fake)) == 2 and fake.mirrors[-1][0].seq == 2
    assert fake.mirrors[-1][0].client_seq == 2, "client_seq as query parameter"
    persisted = json.loads((tmp_path / STATE_FILE).read_text())
    assert persisted["client_seq"] == 2 and persisted["server_seq"] == 2

    clock.t += 3599
    mirror.step()
    assert len(_puts(fake)) == 2
    clock.t += 1
    mirror.step()  # periodic, even without a change
    assert len(_puts(fake)) == 3 and len(fake.mirrors) == 2, "same bytes: unchanged, nothing pushed out"
    assert _temp_leftovers(tmp_path) == []


def test_no_database_lock_is_held_during_the_upload(repo, fake, tmp_path):
    locked: list[bool] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT" and request.url.path == "/catalog/mirror":
            conn = sqlite3.connect(str(repo.path), timeout=0)
            try:
                conn.execute("BEGIN EXCLUSIVE")  # fails at once if anyone holds a lock
                conn.rollback()
                locked.append(False)
            except sqlite3.OperationalError:
                locked.append(True)
            finally:
                conn.close()
        return fake.handle(request)

    client = StationClient("http://station", transport=httpx.MockTransport(handler))
    mirror, _, _ = make_mirror(repo, client, tmp_path, Clock())
    mirror.step()
    assert locked == [False]


def test_failures_retry_with_growing_pause_and_show_only_in_the_overview(repo, client, fake, tmp_path):
    clock = Clock()
    mirror, statuses, _ = make_mirror(repo, client, tmp_path, clock)
    fake.down = True
    mirror.step()
    assert statuses[-1].state == "failed"
    row = statuses[-1].overview()
    assert row["warn"] and not row["ok"] and "failed" in row["detail"]
    assert row["detail"] == "failed (no connection), retrying"
    tries = len(fake.requests)
    clock.t += RETRY_S - 1
    mirror.step()
    assert len(fake.requests) == tries, "waits for the pause"
    clock.t += 1
    mirror.step()
    assert len(fake.requests) == tries + 1
    clock.t += RETRY_S  # the pause has doubled
    mirror.step()
    assert len(fake.requests) == tries + 1
    _local_bag(repo)  # a change does not skip the pause
    clock.t += RETRY_S
    fake.down = False
    mirror.step()
    assert statuses[-1].state == "ok" and statuses[-1].server_seq == 1
    for status in statuses:
        assert status.overview()["ok"] or status.overview()["warn"], "never a fault"


def test_server_rejection_is_a_failure_too(repo, client, fake, tmp_path):
    clock = Clock()
    mirror, statuses, _ = make_mirror(repo, client, tmp_path, clock)
    fake.fail_next(1, 503, "/catalog/mirror")
    mirror.step()
    assert statuses[-1].state == "failed" and "503" in statuses[-1].detail


def test_fake_server_checks_the_upload_like_the_workstation(client, fake, repo, tmp_path):
    from enaible2_gui.client.api import ApiError

    with pytest.raises(ApiError) as err:
        client.put_catalog_mirror(b"not sqlite" * 100)
    assert err.value.status == 422 and err.value.error_code == "invalid_catalog"
    data = snapshot_bytes(repo.path, tmp_path)
    out = client.put_catalog_mirror(data, 7)
    assert out.seq == 1 and out.client_seq == 7 and not out.unchanged
    assert client.put_catalog_mirror(data, 8).unchanged
    assert client.catalog_mirror_info().sha256 == hashlib.sha256(data).hexdigest()
    body, seq, sha = client.get_catalog_mirror()
    assert body == data and seq == 1 and sha == out.sha256


def test_first_upload_holds_when_the_workstation_has_another_catalog(repo, client, fake, tmp_path):
    other = SqliteRepository(tmp_path / "other" / "catalog.db")
    _local_bag(other, "777001", 7001)
    other.close()
    client.put_catalog_mirror(snapshot_bytes(tmp_path / "other" / "catalog.db", tmp_path))
    clock = Clock()
    mirror, statuses, _ = make_mirror(repo, client, tmp_path, clock)
    mirror.step()
    assert statuses[-1].state == "held" and "different catalog" in statuses[-1].detail
    assert len(fake.mirrors) == 1 and len(_puts(fake)) == 1, "the fresh catalog pushes nothing out"
    clock.t += 3600
    mirror.step()
    assert len(_puts(fake)) == 1, "stays paused, also periodically"
    _local_bag(repo)  # the operator works with this catalog: it wins now
    clock.t += 30
    mirror.step()
    mirror.step()
    assert len(_puts(fake)) == 2 and fake.mirrors[-1][0].seq == 2


def test_first_upload_continues_when_the_workstation_has_the_same_catalog(repo, client, fake, tmp_path):
    client.put_catalog_mirror(snapshot_bytes(repo.path, tmp_path))
    repo.clear_notice()  # does not count as a different version
    mirror, statuses, _ = make_mirror(repo, client, tmp_path, Clock())
    mirror.step()
    assert statuses[-1].state == "ok"
    assert _temp_leftovers(tmp_path) == []


@pytest.fixture
def corrupt_with_mirror(tmp_path, client):
    db = tmp_path / "catalog.db"
    good = SqliteRepository(db)
    _local_bag(good)
    number = good.reserve_class_number()
    good.create_part(
        Part(class_number=number, part_number="LOCAL-1", description="local", locally_edited=True)
    )
    good.close()
    client.put_catalog_mirror(snapshot_bytes(db, tmp_path))
    _corrupt(db)
    repo = open_catalog(db, restore_from_mirror=True)
    yield repo, number
    repo.close()


def _meta(db: Path) -> dict[str, str]:
    conn = sqlite3.connect(str(db))
    try:
        return dict(conn.execute("SELECT key, value FROM metadata").fetchall())
    finally:
        conn.close()


def test_corrupt_catalog_is_restored_from_the_mirror(corrupt_with_mirror, client, fake, tmp_path):
    repo, number = corrupt_with_mirror
    assert repo.get_bag("999001") is None, "provisional: master data only"
    aside = tmp_path / f"catalog.db{CORRUPT_SUFFIX}1"
    assert repo.notice() == catalog_notice_text("pending", aside)
    clock = Clock()
    fake.down = True  # workstation still booting
    mirror, statuses, (notices, restores) = make_mirror(repo, client, tmp_path, clock)
    mirror.step()
    assert statuses[-1].state == "restoring" and not restores
    clock.t += 60
    fake.down = False
    mirror.step()
    assert len(restores) == 1 and restores[0].path.is_file()
    assert _puts(fake) == [("PUT", "/catalog/mirror")], "only the upload before the damage"
    assert mirror.apply_restore(repo, restores[0])
    assert repo.get_bag("999001") is not None and repo.get_part(number) is not None
    assert repo.notice() == catalog_notice_text("restored", aside, seq=1)
    assert notices[-1][1] == repo.notice()
    assert not any(k.startswith("mirror_") for k in _meta(repo.path))
    assert repo.reserve_class_number() > number
    assert _temp_leftovers(tmp_path) == []
    clock.t += 30
    mirror.step()  # then the restored catalog is backed up
    assert len(_puts(fake)) == 2


def test_restore_keeps_the_rebuild_when_the_caretaker_changed_something(
    corrupt_with_mirror, client, fake, tmp_path
):
    repo, _ = corrupt_with_mirror
    clock = Clock()
    fake.down = True
    mirror, _statuses, (notices, restores) = make_mirror(repo, client, tmp_path, clock)
    mirror.step()
    _local_bag(repo, "555001", 5001)  # the operator creates a bag
    clock.t += 60
    fake.down = False
    mirror.step()
    assert not restores
    assert repo.get_bag("555001") is not None and repo.get_bag("999001") is None
    assert repo.notice() == catalog_notice_text("changed", tmp_path / f"catalog.db{CORRUPT_SUFFIX}1")
    assert notices[-1][1] == repo.notice()
    assert not any(k.startswith("mirror_") for k in _meta(repo.path))
    clock.t += 30
    mirror.step()
    assert len(_puts(fake)) == 2, "the current catalog is backed up"


def test_restore_checks_again_right_before_replacing(corrupt_with_mirror, client, fake, tmp_path):
    repo, _ = corrupt_with_mirror
    mirror, _, (_, restores) = make_mirror(repo, client, tmp_path, Clock())
    mirror.step()
    assert len(restores) == 1
    _local_bag(repo, "555001", 5001)  # changed between verification and replacement
    assert not mirror.apply_restore(repo, restores[0])
    assert repo.get_bag("555001") is not None and repo.get_bag("999001") is None
    assert not restores[0].path.exists()
    mirror.step()
    assert repo.notice() == catalog_notice_text("changed", tmp_path / f"catalog.db{CORRUPT_SUFFIX}1")


@pytest.mark.parametrize("damage", ["sha", "schema"])
def test_an_invalid_mirror_is_not_restored_and_nothing_is_uploaded(
    corrupt_with_mirror, client, fake, tmp_path, damage
):
    repo, _ = corrupt_with_mirror
    meta, data = fake.mirrors[-1]
    if damage == "sha":
        fake.mirrors[-1] = (meta, data[:-1] + b"\x01")
    else:
        bad = tmp_path / "bad.db"
        conn = sqlite3.connect(str(bad))
        conn.execute("CREATE TABLE other (x)")
        conn.commit()
        conn.close()
        raw = bad.read_bytes()
        fake.mirrors[-1] = (meta.model_copy(update={"sha256": hashlib.sha256(raw).hexdigest()}), raw)
    clock = Clock()
    mirror, statuses, (_notices, restores) = make_mirror(repo, client, tmp_path, clock)
    for _ in range(SHA_RETRIES + 1):
        mirror.step()
        clock.t += 200
    assert not restores and statuses[-1].state == "held"
    detail = "checksum mismatch" if damage == "sha" else "missing tables: parts, bags, metadata"
    aside = tmp_path / f"catalog.db{CORRUPT_SUFFIX}1"
    assert repo.notice() == catalog_notice_text("invalid", aside, seq=1, detail=detail)
    assert repo.get_bag("999001") is None
    clock.t += 7200
    mirror.step()
    assert len(_puts(fake)) == 1, "the rebuild does not push older backups out"
    assert _temp_leftovers(tmp_path) == []


def test_no_mirror_on_the_workstation_keeps_the_rebuild_and_resumes_uploads(tmp_path, client, fake):
    db = tmp_path / "catalog.db"
    SqliteRepository(db).close()
    _corrupt(db)
    repo = open_catalog(db, restore_from_mirror=True)
    try:
        mirror, statuses, (_notices, restores) = make_mirror(repo, client, tmp_path, Clock())
        mirror.step()
        assert repo.notice() == catalog_notice_text("no_mirror", tmp_path / f"catalog.db{CORRUPT_SUFFIX}1")
        assert not restores
        mirror.step()
        assert len(_puts(fake)) == 1 and statuses[-1].state == "ok"
    finally:
        repo.close()


def test_pending_restore_survives_a_restart_without_uploading(corrupt_with_mirror, client, fake, tmp_path):
    repo, _ = corrupt_with_mirror
    repo.close()
    again = open_catalog(repo.path, restore_from_mirror=True)  # healthy: no new rebuild
    try:
        assert _meta(again.path)["mirror_restore"] == "pending"
        fake.down = True
        mirror, _, _ = make_mirror(again, client, tmp_path, Clock())
        mirror.step()
        assert _puts(fake) == [("PUT", "/catalog/mirror")]
    finally:
        again.close()


def test_without_mirror_the_rebuild_notice_is_unchanged(tmp_path):
    db = tmp_path / "catalog.db"
    SqliteRepository(db).close()
    _corrupt(db)
    repo = open_catalog(db)
    try:
        assert repo.notice() == catalog_notice_text("rebuilt", tmp_path / f"catalog.db{CORRUPT_SUFFIX}1")
        assert "mirror_restore" not in _meta(db)
    finally:
        repo.close()


def test_leftover_temp_files_are_removed_at_start(repo, client, tmp_path):
    for name in (
        ".catalog-mirror-1-abc.tmp",
        ".catalog-restore-1-abc.tmp",
        ".catalog-restore-1-abc.tmp-journal",
    ):
        (tmp_path / name).write_bytes(b"x")
    mirror, _, _ = make_mirror(repo, client, tmp_path, Clock())
    mirror.start()
    mirror.stop()
    assert _temp_leftovers(tmp_path) == []


def test_overview_row_and_notice_replacement(qapp, tmp_path):
    from enaible2_gui.config import AppConfig
    from enaible2_gui.controllers.app_controller import AppController

    ctrl = AppController(AppConfig(state_dir=str(tmp_path)), notices=["gui.toml", "old"])
    ctrl.replace_notice("old", "new")
    assert ctrl.notices == ["gui.toml", "new"]
    ctrl.dismissNotices()
    ctrl.replace_notice("new", "newer")
    assert ctrl.notices == ["newer"]
    assert MirrorStatus("idle").overview()["warn"]
    assert MirrorStatus("held", 3, detail="x").overview()["detail"] == "paused: x"


def test_background_thread_uploads_after_start_and_after_a_change(repo, client, fake, tmp_path):
    from conftest import process_until

    mirror = CatalogMirror(repo.path, client, tmp_path, debounce_s=0.0, interval_s=3600.0)
    repo.add_change_listener(mirror.notify_changed)
    mirror.start()
    try:
        assert process_until(lambda: len(_puts(fake)) == 1, 5)
        _local_bag(repo)
        assert process_until(lambda: len(fake.mirrors) == 2, 5)
        assert fake.mirrors[-1][0].client_seq == 1
    finally:
        mirror.stop()
    assert json.loads((tmp_path / STATE_FILE).read_text())["client_seq"] == 1
