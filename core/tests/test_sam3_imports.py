from __future__ import annotations

import subprocess
import sys


def test_sam3_defaults_import_needs_no_torch() -> None:
    # The training service has no torch but fills in the default operating point.
    # A fresh interpreter with torch blocked covers that on every host.
    script = """
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("no torch in the service environment")

sys.meta_path.insert(0, NoTorch())

from enaible2_core.sam3 import DEFAULT_CATEGORIES, DEFAULT_OPERATING_POINT
from enaible2_core.sam3.defaults import DEFAULT_OPERATING_POINT as direct

assert DEFAULT_OPERATING_POINT is direct
assert set(DEFAULT_CATEGORIES) == set(DEFAULT_OPERATING_POINT)
assert "enaible2_core.sam3.detector" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
