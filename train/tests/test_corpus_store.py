from __future__ import annotations

from pathlib import Path

import pytest

from enaible2_train.corpus.store import Store


def _version(store: Store, number: int, stems: list[str]) -> Path:
    staging = store.begin(number)
    for stem in stems:
        (staging / "images" / f"{stem}.jpg").write_bytes(stem.encode())
        (staging / "_scene" / f"{stem}.json").write_text("{}")
    return store.publish(staging, number)


def test_publishing_renames_the_staging_directory_and_moves_current(tmp_path: Path) -> None:
    store = Store(tmp_path)
    first = _version(store, 1, ["a"])
    assert store.current() == 1 and first.is_dir()
    _version(store, 2, ["b"])
    assert store.current() == 2 and store.versions() == [1, 2]
    assert (tmp_path / "current").resolve() == store.path(2).resolve()


def test_kept_scenes_are_hardlinks_to_the_previous_version(tmp_path: Path) -> None:
    store = Store(tmp_path)
    _version(store, 1, ["a", "b"])
    staging = store.begin(2)
    assert store.carry(1, staging, [("a.jpg", "a")]) == 1
    old, new = store.path(1) / "images" / "a.jpg", staging / "images" / "a.jpg"
    assert old.stat().st_ino == new.stat().st_ino
    assert not (staging / "images" / "b.jpg").exists()


def test_a_stale_staging_directory_is_refused(tmp_path: Path) -> None:
    store = Store(tmp_path)
    store.begin(1)
    with pytest.raises(FileExistsError, match="aborted run"):
        store.begin(1)


def test_an_existing_version_is_never_rebuilt(tmp_path: Path) -> None:
    store = Store(tmp_path)
    _version(store, 1, ["a"])
    with pytest.raises(FileExistsError):
        store.begin(1)


def test_a_version_that_was_never_published_is_discarded(tmp_path: Path) -> None:
    store = Store(tmp_path)
    _version(store, 1, ["a"])
    store.begin(2).rename(store.path(2))  # the run ended before `current` moved
    assert store.discard_unpublished() == [2]
    assert store.versions() == [1] and store.current() == 1
    assert store.discard_unpublished() == []


def test_the_very_first_version_is_discarded_but_not_a_store_without_its_link(
    tmp_path: Path,
) -> None:
    first = Store(tmp_path / "first")
    first.begin(1).rename(first.path(1))
    assert first.discard_unpublished() == [1] and first.versions() == []

    lost = Store(tmp_path / "lost")
    _version(lost, 1, ["a"])
    _version(lost, 2, ["b"])
    (lost.root / "current").unlink()
    assert lost.discard_unpublished() == [] and lost.versions() == [1, 2]


def test_an_empty_root_has_no_current_version(tmp_path: Path) -> None:
    assert Store(tmp_path / "nothing").current() is None
