from __future__ import annotations

from pathlib import Path

import pytest

from enaible2_core.station import clock, disk
from enaible2_core.station.config import LogSettings


def test_boot_counter_counts_boots_not_restarts(tmp_path: Path) -> None:
    source = tmp_path / "boot_id"
    source.write_text("aaaa\n")
    path = tmp_path / "data" / "boot.json"
    assert clock.BootCounter(path, source=source).current() == 1
    assert clock.BootCounter(path, source=source).current() == 1  # container restart
    source.write_text("bbbb\n")
    assert clock.BootCounter(path, source=source).current() == 2  # host reboot
    stamp = clock.BootCounter(path, source=source).stamp()
    assert stamp.boot_seq == 2 and stamp.mono_s > 0 and stamp.wall.endswith("+00:00")


def test_boot_counter_survives_a_torn_file(tmp_path: Path) -> None:
    source = tmp_path / "boot_id"
    source.write_text("aaaa\n")
    path = tmp_path / "boot.json"
    path.write_text('{"boot_id": "aa')
    assert clock.BootCounter(path, source=source).current() == 1


def test_without_a_boot_id_every_start_counts(tmp_path: Path) -> None:
    path = tmp_path / "boot.json"
    missing = tmp_path / "nope"
    assert clock.BootCounter(path, source=missing).current() == 1
    assert clock.BootCounter(path, source=missing).current() == 2


def test_disk_levels() -> None:
    settings = LogSettings(min_free_gb=20, critical_free_gb=5, target_free_gb=40)
    assert disk.level(100, settings) == "ok"
    assert disk.level(10, settings) == "low"
    assert disk.level(1, settings) == "critical"


def test_old_levels_are_read_not_refused() -> None:
    # A file from before the levels existed may say min_free_gb = 50 (> target 40).
    settings = LogSettings(min_free_gb=50)
    assert settings.target_gb == 50 and settings.critical_gb == 5


def test_free_gb_walks_up_to_an_existing_parent(tmp_path: Path) -> None:
    assert disk.free_gb(tmp_path / "not" / "there") > 0


def test_tree_gb(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f").write_bytes(b"x" * 1000)
    assert disk.tree_gb(tmp_path) == pytest.approx(1e-6)
    assert disk.tree_gb(tmp_path / "missing") == 0
