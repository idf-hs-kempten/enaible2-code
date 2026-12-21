from __future__ import annotations

from pathlib import Path

from tools import dependency_floor

SRC = Path(__file__).resolve().parents[1] / "src"


def test_the_real_source_tree_is_clean() -> None:
    assert dependency_floor.scan_imports(SRC) == []


def test_the_environment_carries_nothing_forbidden() -> None:
    assert dependency_floor.installed_violations() == []


def test_a_forbidden_import_is_found_with_file_and_line(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "offender.py").write_text("import numpy\nimport cv2\n")
    (package / "clean.py").write_text("from pydantic import BaseModel\n")

    violations = dependency_floor.scan_imports(package)
    assert len(violations) == 1
    assert "offender.py:2" in violations[0]
    assert "cv2" in violations[0]


def test_the_core_never_imports_the_module_that_needs_opencv() -> None:
    for file in SRC.rglob("*.py"):
        if file.name != "cutout.py":
            text = file.read_text(encoding="utf-8")
            assert "import cutout" not in text and "assets.cutout" not in text, file


def test_a_submodule_import_is_found_too(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "sneaky.py").write_text("from scipy.stats import norm\nimport hydra.utils\n")

    violations = dependency_floor.scan_imports(package)
    assert {"scipy", "hydra"} == {v.split("imports ")[1].split(" ")[0] for v in violations}


def test_relative_imports_are_not_mistaken_for_packages(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "local.py").write_text("from . import cv2\n")
    assert dependency_floor.scan_imports(package) == []


def test_every_forbidden_module_carries_a_reason() -> None:
    assert all(reason for reason in dependency_floor.FORBIDDEN.values())
    assert all(reason for reason in dependency_floor.FORBIDDEN_DISTRIBUTIONS.values())
