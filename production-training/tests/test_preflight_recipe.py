from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

SERVICE = Path(__file__).resolve().parents[1]
TRAIN = SERVICE.parent / "train"
PYTHON = TRAIN / ".venv" / "bin" / "python"

SCRIPT = """
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from training.internal.preflight import _recipe
from training.settings import Settings

settings = replace(Settings(), stage_root=Path(sys.argv[1]))
for anchor, epochs in [(None, 8), (None, 4), (None, 1), (object(), 5)]:
    ok, detail = _recipe(SimpleNamespace(anchor=anchor, epochs=epochs), settings)
    print(epochs, "anchor" if anchor else "full", ok, detail)
"""


@pytest.mark.skipif(not PYTHON.exists(), reason="needs the train environment (uv sync in ../train)")
def test_preflight_rejects_epochs_the_warmup_does_not_fit_into() -> None:
    # The preflight runs in the train interpreter; so does this check.
    result = subprocess.run(
        [str(PYTHON), "-c", SCRIPT, str(TRAIN)],
        capture_output=True,
        text=True,
        timeout=120,
        env={"PYTHONPATH": str(SERVICE)},
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert lines[0].startswith("8 full True")
    assert lines[1].startswith("4 full False") and "[training] epochs" in lines[1]
    assert lines[2].startswith("1 full True")
    assert lines[3].startswith("5 anchor True")
