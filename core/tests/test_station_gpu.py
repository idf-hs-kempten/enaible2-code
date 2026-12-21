from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from enaible2_core.station import gpu
from enaible2_core.station.api import HealthOut, ModelsOut, PowerOffOut


def test_try_lock_is_exclusive_and_release_frees(tmp_path: Path) -> None:
    path = tmp_path / gpu.TRAINING_LOCK
    assert not gpu.is_held(path)  # no file yet: nobody holds it
    fd = gpu.try_lock(path)
    assert fd is not None
    assert gpu.is_held(path)
    assert gpu.try_lock(path) is None  # same process too: another open file description
    gpu.release(fd)
    assert not gpu.is_held(path)
    gpu.release(None)


def test_probing_never_takes_the_lock_away(tmp_path: Path) -> None:
    path = tmp_path / gpu.INFERENCE_LOCK
    fd = gpu.try_lock(path)
    assert fd is not None
    for _ in range(50):
        assert gpu.is_held(path)
    gpu.release(fd)
    fd = gpu.try_lock(path)
    assert fd is not None
    gpu.release(fd)


def test_an_inherited_descriptor_keeps_the_lock_until_the_child_ends(tmp_path: Path) -> None:
    path = tmp_path / gpu.TRAINING_LOCK
    fd = gpu.try_lock(path)
    assert fd is not None
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        pass_fds=(fd,),
        start_new_session=True,
    )
    try:
        gpu.release(fd)
        assert gpu.is_held(path)
        child.kill()
        child.wait(timeout=10)
        deadline = time.monotonic() + 5
        while gpu.is_held(path) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not gpu.is_held(path)
    finally:
        if child.poll() is None:
            child.kill()


def test_a_descriptor_is_not_inherited_without_pass_fds(tmp_path: Path) -> None:
    path = tmp_path / gpu.TRAINING_LOCK
    fd = gpu.try_lock(path)
    assert fd is not None
    assert not os.get_inheritable(fd)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        gpu.release(fd)
        assert not gpu.is_held(path)
    finally:
        child.kill()
        child.wait(timeout=10)


def test_lock_dir_problem(tmp_path: Path) -> None:
    assert gpu.lock_dir_problem(tmp_path) is None
    problem = gpu.lock_dir_problem(tmp_path / "missing")
    assert problem is not None and "not mounted" in problem


def test_new_contract_fields_are_optional() -> None:
    health = HealthOut.model_validate({"service": "inference", "status": "ready", "ready": True})
    assert health.inspection_blocked is None and health.auto_activation is None
    assert PowerOffOut.model_validate({"accepted": True}).workstation == "off"
    models = ModelsOut.model_validate({"active_id": None, "factory_id": None, "bundles": []})
    assert models.auto_activation is None
    blocked = HealthOut.model_validate(
        {
            "service": "inference",
            "status": "starting",
            "ready": False,
            "inspection_blocked": "later",
        }
    )
    assert blocked.inspection_blocked == "later"  # free text, not a Literal
