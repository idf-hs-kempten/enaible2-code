from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from enaible2_train.training import progress_log
from enaible2_train.training.progress_log import ProgressFile, ProgressLog


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _trainer(epoch: int = 4) -> Any:
    return SimpleNamespace(
        max_epochs=8,
        current_epoch=epoch,
        num_training_batches=8727,
        num_val_batches=[600],
        callback_metrics={
            "train/loss_step": 1.0913,
            "train/loss_epoch": 1.128,
            "val/loss": 1.288,
            "val/accuracy": 0.939,
        },
    )


def test_a_line_every_interval_with_step_rate_loss_and_time_left() -> None:
    clock, lines = Clock(), list[str]()
    log, trainer = ProgressLog(120, clock=clock, emit=lines.append), _trainer()
    log.on_fit_start(trainer, None)
    log.on_train_epoch_start(trainer, None)
    assert lines == ["Training: 8 epochs, from epoch 5", "Epoch 5/8 starts (8727 steps)"]
    clock.now += 60
    log.on_train_batch_end(trainer, None, None, None, 365)
    assert len(lines) == 2, "no line before the interval has passed"
    clock.now += 61
    log.on_train_batch_end(trainer, None, None, None, 731)
    assert lines[-1].startswith("Epoch 5/8 · step 732/8727 · 6.05 it/s · loss 1.091")
    assert "≈ 22.0 min left in this epoch" in lines[-1]


def test_the_end_of_an_epoch_names_duration_and_validation() -> None:
    clock, lines = Clock(), list[str]()
    log, trainer = ProgressLog(120, clock=clock, emit=lines.append, memory=lambda: None), _trainer()
    log.on_train_epoch_start(trainer, None)
    clock.now += 1525
    log.on_train_epoch_end(trainer, None)
    assert lines[-1] == (
        "Epoch 5/8 done in 25.4 min · train/loss_epoch 1.1280 · val/loss 1.2880 · val/accuracy 0.9390"
    )


def test_a_long_validation_reports_too() -> None:
    clock, lines = Clock(), list[str]()
    log, trainer = ProgressLog(120, clock=clock, emit=lines.append), _trainer()
    log.on_validation_epoch_start(trainer, None)
    clock.now += 130
    log.on_validation_batch_end(trainer, None, None, None, 299)
    assert lines == ["Validation · batch 300/600"]


def test_only_without_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(progress_log.PROGRESS_FILE_ENV, raising=False)
    monkeypatch.setattr(progress_log, "interactive", lambda: True)
    assert progress_log.progress_callbacks() == []
    monkeypatch.setattr(progress_log, "interactive", lambda: False)
    monkeypatch.setenv("ENAIBLE_PROGRESS_S", "30")
    [callback] = progress_log.progress_callbacks()
    assert isinstance(callback, ProgressLog) and callback.interval_s == 30


def test_the_progress_file_follows_with_terminal_or_without(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(progress_log.PROGRESS_FILE_ENV, str(tmp_path / "progress.json"))
    for terminal in (True, False):
        monkeypatch.setattr(progress_log, "interactive", lambda terminal=terminal: terminal)
        found = progress_log.progress_callbacks()
        assert isinstance(found[-1], ProgressFile) and found[-1].path == tmp_path / "progress.json"


def test_the_progress_file_carries_epochs_steps_and_the_end_of_fit(tmp_path: Path) -> None:
    clock, path = Clock(), tmp_path / "progress.json"
    file, trainer = ProgressFile(path, 30, clock=clock), _trainer(epoch=5)

    def read() -> Any:
        return json.loads(path.read_text())

    file.on_fit_start(trainer, None)
    assert read() | {"epoch_seconds": None} == {
        "epochs": 8,
        "done_epochs": 5,
        "step": 0,
        "steps": 0,
        "epoch_seconds": None,
        "fit_done": False,
        "fit_done_monotonic": None,
    }
    file.on_train_epoch_start(trainer, None)
    clock.now += 10
    file.on_train_batch_end(trainer, None, None, None, 99)
    assert read()["step"] == 0, "not written before the interval has passed"
    clock.now += 25
    file.on_train_batch_end(trainer, None, None, None, 299)
    assert (read()["step"], read()["steps"]) == (300, 8727)
    clock.now += 1465
    file.on_train_epoch_end(trainer, None)
    trainer.current_epoch = 6
    file.on_train_epoch_start(trainer, None)
    clock.now += 1510
    file.on_train_epoch_end(trainer, None)
    assert (read()["done_epochs"], read()["epoch_seconds"], read()["fit_done"]) == (
        7,
        [1500.0, 1510.0],
        False,
    )
    file.on_fit_end(trainer, None)
    assert read()["fit_done"] and isinstance(read()["fit_done_monotonic"], float)


def test_a_progress_file_that_cannot_be_written_costs_nothing(tmp_path: Path) -> None:
    file = ProgressFile(tmp_path / "missing" / "progress.json", clock=Clock())
    file.on_fit_start(_trainer(), None)
    file.on_fit_end(_trainer(), None)
