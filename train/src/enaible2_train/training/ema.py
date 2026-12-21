"""Exponential moving average of the weights, evaluated at the end of training.

Unlike Lightning's `EMAWeightAveraging`, validation and checkpoint selection keep using
the trained weights. The average is saved in the checkpoint, so a resumed run continues it.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytorch_lightning as pl
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


class WeightEMA(pl.Callback):
    def __init__(self, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay {decay} is not in (0, 1)")
        self.decay = decay
        self.average: AveragedModel | None = None
        self._pending: dict[str, Any] | None = None
        self._last_step = -1

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.average = AveragedModel(
            pl_module.model,  # type: ignore[arg-type]
            multi_avg_fn=get_ema_multi_avg_fn(self.decay),  # type: ignore[no-untyped-call]
            use_buffers=True,
        )
        self.average.requires_grad_(False)
        if self._pending is not None:
            # Lightning restores callback states before `on_fit_start`; the average only
            # exists from here on.
            self.average.load_state_dict(self._pending)
            self._pending = None
        self._last_step = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        # Only after an optimiser step: with `accumulate_batches > 1` the average would
        # otherwise be updated several times on the same weights.
        if self.average is None or trainer.global_step == self._last_step:
            return
        self._last_step = trainer.global_step
        self.average.update_parameters(pl_module.model)  # type: ignore[arg-type]

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "average": None if self.average is None else self.average.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("decay") not in (None, self.decay):
            raise ValueError(
                f"checkpoint has EMA decay {state_dict['decay']}, the run {self.decay}"
            )
        self._pending = state_dict.get("average")

    @property
    def updates(self) -> int:
        return 0 if self.average is None else int(self.average.n_averaged.item())

    def averaged_state(self) -> dict[str, torch.Tensor]:
        """The averaged weights, keyed like `pl_module.model`."""
        if self.average is None or self.updates == 0:
            raise RuntimeError("no EMA state: training made no optimiser step")
        return dict(self.average.module.state_dict())


@contextmanager
def swapped(model: nn.Module, state: dict[str, torch.Tensor]) -> Iterator[None]:
    """Load `state` into `model` and restore the previous weights (cloned) on exit."""
    original = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(state)
    try:
        yield
    finally:
        model.load_state_dict(original)
