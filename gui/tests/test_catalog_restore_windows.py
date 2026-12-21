"""The Windows branch of ``SqliteRepository.replace_database`` (copy inside one transaction
instead of renaming the file), run on every host by pretending ``os.name == "nt"``."""

from __future__ import annotations

import os
import sqlite3
import types
from pathlib import Path

import pytest

import test_catalog_mirror as base
from enaible2_gui.backend.services import sqlite_repository

fake = base.fake
client = base.client
corrupt_with_mirror = base.corrupt_with_mirror

test_corrupt_catalog_is_restored_from_the_mirror = base.test_corrupt_catalog_is_restored_from_the_mirror
test_restore_keeps_the_rebuild_when_the_caretaker_changed_something = (
    base.test_restore_keeps_the_rebuild_when_the_caretaker_changed_something
)
test_restore_checks_again_right_before_replacing = base.test_restore_checks_again_right_before_replacing


@pytest.fixture(autouse=True)
def as_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    windows_os = types.SimpleNamespace(**{k: getattr(os, k) for k in dir(os) if not k.startswith("__")})
    windows_os.name = "nt"

    def no_rename(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the Windows branch must not rename the catalog file")

    windows_os.replace = no_rename
    monkeypatch.setattr(sqlite_repository, "os", windows_os)


def _rows(db: Path) -> dict[str, list[tuple[object, ...]]]:
    conn = sqlite3.connect(str(db))
    try:
        return {
            table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall())
            for table in ("parts", "bags", "metadata", "capture_uploads")
        }
    finally:
        conn.close()


def test_a_failed_restore_is_rolled_back_and_retried(corrupt_with_mirror, client, fake, tmp_path):
    repo, number = corrupt_with_mirror
    clock = base.Clock()
    mirror, _, (_, restores) = base.make_mirror(repo, client, tmp_path, clock)
    mirror.step()
    assert len(restores) == 1
    before = _rows(repo.path)
    # Break the prepared copy after verification: parts are already replaced inside the
    # transaction when copying the bags fails.
    conn = sqlite3.connect(str(restores[0].path))
    conn.execute("ALTER TABLE bags RENAME TO bags_old")
    conn.execute("CREATE TABLE bags (id TEXT PRIMARY KEY)")
    conn.commit()
    conn.close()
    assert not mirror.apply_restore(repo, restores[0])
    assert _rows(repo.path) == before, "nothing of the partial restore remains"
    assert not restores[0].path.exists() and base._temp_leftovers(tmp_path) == []
    clock.t += 30
    mirror.step()
    assert len(restores) == 2, "still pending: fetched again"
    assert mirror.apply_restore(repo, restores[1])
    assert repo.get_bag("999001") is not None and repo.get_part(number) is not None
    assert not any(k.startswith("mirror_") for k in base._meta(repo.path))


def test_another_writer_postpones_the_restore(corrupt_with_mirror, client, fake, tmp_path):
    repo, _ = corrupt_with_mirror
    mirror, _, (_, restores) = base.make_mirror(repo, client, tmp_path, base.Clock())
    mirror.step()
    other = sqlite3.connect(str(repo.path))
    other.execute("BEGIN IMMEDIATE")
    try:
        assert not mirror.apply_restore(repo, restores[0])
    finally:
        other.rollback()
        other.close()
    assert repo.get_bag("999001") is None
    assert base._meta(repo.path)["mirror_restore"] == "pending"
