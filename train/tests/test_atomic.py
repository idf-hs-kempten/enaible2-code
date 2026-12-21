from __future__ import annotations

import os
from pathlib import Path

import pytest

from enaible2_train.data import atomic


def _linked(tmp_path: Path) -> tuple[Path, Path]:
    """A file with a second hard link, as a kept scene shared by two corpus versions."""
    work, other = tmp_path / "instances.jsonl", tmp_path / "other-version"
    work.write_text("old")
    os.link(work, other)
    return work, other


class TestOtherLinksSurvive:
    def test_write_text_leaves_the_hardlink_alone(self, tmp_path: Path) -> None:
        work, other = _linked(tmp_path)

        atomic.write_text(work, "new")

        assert work.read_text() == "new"
        assert other.read_text() == "old", "the other link was written as well"
        assert work.stat().st_nlink == 1, "the link was not broken"

    def test_writing_in_place_does_not(self, tmp_path: Path) -> None:
        work, other = _linked(tmp_path)

        work.write_text("new")

        assert other.read_text() == "new"

    def test_a_stream_is_replaced_as_a_whole(self, tmp_path: Path) -> None:
        work, other = _linked(tmp_path)

        with atomic.opened(work) as handle:
            handle.write("line 1\n")
            handle.write("line 2\n")

        assert work.read_text() == "line 1\nline 2\n"
        assert other.read_text() == "old"


class TestAFailedWriteLeavesNothingHalf:
    def test_the_old_file_stays_and_no_fragment_remains(self, tmp_path: Path) -> None:
        target = tmp_path / "instances.jsonl"
        target.write_text("old")

        with pytest.raises(RuntimeError), atomic.opened(target) as handle:
            handle.write("half")
            raise RuntimeError("aborted")

        assert target.read_text() == "old"
        assert [p.name for p in tmp_path.iterdir()] == ["instances.jsonl"]

    def test_bytes_too(self, tmp_path: Path) -> None:
        target = tmp_path / "x.bin"
        atomic.write_bytes(target, b"abc")
        assert target.read_bytes() == b"abc"
