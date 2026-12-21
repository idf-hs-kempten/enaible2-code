"""Training progress as plain log lines and as a JSON file.

Without a terminal Rich draws nothing until the process ends, and the stall watchdog in
production-training would stop a healthy run. `ProgressLog` writes a line every
`ENAIBLE_PROGRESS_S` seconds and after every epoch (with container memory).
`ProgressFile` writes the progress to `ENAIBLE_PROGRESS_FILE` for the remaining-time
estimate.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytorch_lightning as pl

from enaible2_train.data import atomic
from enaible2_train.training.worker_memory import WARN_SHARE, ContainerMemory, container_memory

DEFAULT_INTERVAL_S = 120.0
PROGRESS_FILE_ENV = "ENAIBLE_PROGRESS_FILE"
PROGRESS_FILE_INTERVAL_S = 30.0
EPOCH_METRICS = ("train/loss_epoch", "val/loss", "val/accuracy", "val/balanced_accuracy")


def interactive() -> bool:
    """Whether stdout is a terminal (only then does Rich draw while running)."""
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def interval_from_env() -> float:
    try:
        return max(1.0, float(os.environ.get("ENAIBLE_PROGRESS_S", DEFAULT_INTERVAL_S)))
    except ValueError:
        return DEFAULT_INTERVAL_S


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min"


class ProgressLog(pl.Callback):
    """Lines instead of a bar; `clock` and `emit` are replaceable for tests."""

    def __init__(
        self,
        interval_s: float = DEFAULT_INTERVAL_S,
        *,
        clock: Callable[[], float] = time.monotonic,
        emit: Callable[[str], None] | None = None,
        memory: Callable[[], ContainerMemory | None] = container_memory,
    ) -> None:
        self.interval_s = interval_s
        self.clock = clock
        self.emit = emit or (lambda line: print(line, flush=True))
        self.memory = memory
        self._epoch_started = 0.0
        self._last_at = 0.0
        self._last_step = 0
        self._val_last_at = 0.0

    def on_fit_start(self, trainer: pl.Trainer, module: Any) -> None:
        # Lightning knows the number of steps only when the epoch starts (still `inf` here).
        self.emit(f"Training: {trainer.max_epochs} epochs, from epoch {trainer.current_epoch + 1}")

    def on_train_epoch_start(self, trainer: pl.Trainer, module: Any) -> None:
        now = self.clock()
        self._epoch_started = self._last_at = now
        self._last_step = 0
        self.emit(
            f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs} starts "
            f"({int(trainer.num_training_batches)} steps)"
        )

    def on_train_batch_end(
        self, trainer: pl.Trainer, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        now = self.clock()
        if now - self._last_at < self.interval_s:
            return
        done = batch_idx + 1
        total = int(trainer.num_training_batches)
        rate = (done - self._last_step) / max(now - self._last_at, 1e-9)
        left = (total - done) / rate if rate > 0 else float("nan")
        loss = _number(trainer.callback_metrics.get("train/loss_step"))
        self.emit(
            f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs} · step {done}/{total} · "
            f"{rate:.2f} it/s · loss {'-' if loss is None else f'{loss:.3f}'} · "
            f"≈ {_minutes(left)} left in this epoch"
        )
        self._last_at, self._last_step = now, done

    def on_train_epoch_end(self, trainer: pl.Trainer, module: Any) -> None:
        metrics = trainer.callback_metrics
        parts = [
            f"{name} {value:.4f}"
            for name in EPOCH_METRICS
            if (value := _number(metrics.get(name))) is not None
        ]
        memory = self.memory()
        if memory is not None:
            parts.append(memory.describe())
        self.emit(
            f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs} done in "
            f"{_minutes(self.clock() - self._epoch_started)}"
            + (" · " + " · ".join(parts) if parts else "")
        )
        if memory is not None and memory.share is not None and memory.share >= WARN_SHARE:
            self.emit(
                f"WARNING: training memory at {memory.share * 100:.0f} % of the limit. "
                "If it keeps growing the kernel kills the training (OOM). Usual causes are "
                "too many DataLoader workers (data.num_workers) or a tight container limit."
            )

    def on_validation_epoch_start(self, trainer: pl.Trainer, module: Any) -> None:
        self._val_last_at = self.clock()

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        now = self.clock()
        if now - self._val_last_at < self.interval_s:
            return
        batches = trainer.num_val_batches
        total = batches[dataloader_idx] if isinstance(batches, list) else batches
        self.emit(f"Validation · batch {batch_idx + 1}/{int(total)}")
        self._val_last_at = now


class ProgressFile(pl.Callback):
    """The progress as JSON in `path`, replaced atomically. Write errors are ignored.

    `epoch_seconds` covers the epochs finished in this process. `fit_done_monotonic` is
    `time.monotonic()` at the end of `fit`, comparable with other processes on the host.
    """

    def __init__(
        self,
        path: Path,
        interval_s: float = PROGRESS_FILE_INTERVAL_S,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = path
        self.interval_s = interval_s
        self.clock = clock
        self.state: dict[str, Any] = {
            "epochs": 0,
            "done_epochs": 0,
            "step": 0,
            "steps": 0,
            "epoch_seconds": [],
            "fit_done": False,
            "fit_done_monotonic": None,
        }
        self._epoch_started = 0.0
        self._written_at = float("-inf")

    def _write(self) -> None:
        self._written_at = self.clock()
        with contextlib.suppress(OSError):
            atomic.write_text(self.path, json.dumps(self.state) + "\n")

    def on_fit_start(self, trainer: pl.Trainer, module: Any) -> None:
        self.state |= {"epochs": int(trainer.max_epochs or 0), "done_epochs": trainer.current_epoch}
        self._write()

    def on_train_epoch_start(self, trainer: pl.Trainer, module: Any) -> None:
        self._epoch_started = self.clock()
        self.state |= {"step": 0, "steps": int(trainer.num_training_batches)}
        self._write()

    def on_train_batch_end(
        self, trainer: pl.Trainer, module: Any, outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        self.state["step"] = batch_idx + 1
        if self.clock() - self._written_at >= self.interval_s:
            self._write()

    def on_train_epoch_end(self, trainer: pl.Trainer, module: Any) -> None:
        self.state["epoch_seconds"].append(round(self.clock() - self._epoch_started, 1))
        self.state |= {"done_epochs": trainer.current_epoch + 1, "step": 0}
        self._write()

    def on_fit_end(self, trainer: pl.Trainer, module: Any) -> None:
        self.state |= {"fit_done": True, "fit_done_monotonic": time.monotonic()}
        self._write()


def progress_callbacks() -> list[pl.Callback]:
    """`ProgressLog` unless stdout is a terminal, plus `ProgressFile` if configured."""
    found: list[pl.Callback] = [] if interactive() else [ProgressLog(interval_from_env())]
    if path := os.environ.get(PROGRESS_FILE_ENV):
        found.append(ProgressFile(Path(path)))
    return found
