"""The machine state in the event log never ends a job, whatever nvidia-smi answers."""

from __future__ import annotations

import subprocess

import pytest

from training import events


def _answer(monkeypatch: pytest.MonkeyPatch, stdout: str, *, code: int = 0, stderr: str = "") -> str:
    monkeypatch.setattr(events.shutil, "which", lambda _name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        events.subprocess,
        "run",
        lambda argv, **_kwargs: subprocess.CompletedProcess(argv, code, stdout, stderr),
    )
    return events.machine_state()


def test_the_first_gpu_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _answer(monkeypatch, "37, 1200, 24576\n5, 0, 24576\n").startswith("GPU 37 %, 1200/24576 MiB")


@pytest.mark.parametrize(
    ("stdout", "code", "stderr", "expected"),
    [
        ("Unable to determine the device handle for GPU0: Unknown Error\n", 0, "", "Unable to determine"),
        ("NVIDIA-SMI has failed because it couldn't talk to the driver\n", 9, "", "couldn't talk"),
        ("", 6, "No devices were found\n", "No devices were found"),
        ("", 1, "", "exit 1"),
    ],
)
def test_an_error_text_is_reported_not_parsed(
    monkeypatch: pytest.MonkeyPatch, stdout: str, code: int, stderr: str, expected: str
) -> None:
    state = _answer(monkeypatch, stdout, code=code, stderr=stderr)
    assert state.startswith("GPU not readable") and expected in state
