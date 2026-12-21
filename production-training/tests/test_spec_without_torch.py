from __future__ import annotations

import subprocess
import sys


def test_sam3_spec_completes_without_torch() -> None:
    # The bundle stage runs with the service interpreter under PTRAIN_FAKE_STAGES=1,
    # and that environment has no torch.
    script = """
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("no torch in the service environment")

sys.meta_path.insert(0, NoTorch())

from training.spec import SUPERCLASSES, Sam3Spec

spec = Sam3Spec(checkpoint="sam3.pt").completed()
assert set(spec.operating_point) == set(SUPERCLASSES)
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
