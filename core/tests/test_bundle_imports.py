from __future__ import annotations

import subprocess
import sys


def test_station_contract_import_needs_no_unix_registry() -> None:
    # Use a fresh interpreter: another test may already have loaded the registry.
    # Block fcntl on Linux too, so the Windows regression is covered on every host.
    script = """
import importlib.abc
import sys

class NoUnixLocks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "fcntl":
            raise ModuleNotFoundError("fcntl is unavailable on Windows")

sys.modules.pop("fcntl", None)
sys.meta_path.insert(0, NoUnixLocks())

from enaible2_core.bundle import BundleInfo, ClassEntry
from enaible2_core.station.api import API_VERSION, HealthOut

assert ClassEntry(class_id=1).class_id == 1
assert API_VERSION >= 1
assert "enaible2_core.bundle.registry" not in sys.modules
assert "enaible2_core.bundle.build" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
