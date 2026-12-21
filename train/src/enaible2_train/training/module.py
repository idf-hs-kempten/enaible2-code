"""Lightning module: encoder, softmax head, optimiser and schedule."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sized
from typing import Any

import pytorch_lightning as pl
import torch
from enaible2_core.modelspec import ModelSpec
from enaible2_core.modelspec.color import GrayscaleInput, input_stage
from enaible2_core.modelspec.trainable import TrainableResult
from enaible2_core.modelspec.trainable import resolve as resolve_trainable
from pytorch_lightning.utilities.types import LRSchedulerConfigType, OptimizerLRSchedulerConfig
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

from enaible2_train.training.config import RunConfig
from enaible2_train.training.registry import build, head_attribute


class InstanceClassifier(pl.LightningModule):
    def __init__(self, config: RunConfig, spec: ModelSpec, *, pretrained: bool = True) -> None:
        super().__init__()
        self.save_hyperparameters({"config": config.model_dump(mode="json")})
        self.config = config
        self.spec = spec
        self.model = build(spec, pretrained=pretrained)
        if spec.preprocessing.color != config.model.input_color:
            raise ValueError(
                f"spec.preprocessing.color={spec.preprocessing.color!r}, but "
                f"model.input_color={config.model.input_color!r}"
            )
        self.gray: GrayscaleInput | None = input_stage(spec.preprocessing)
        self.head_prefix = head_attribute(self.model)
        self.criterion = torch.nn.CrossEntropyLoss(label_smoothing=config.optim.label_smoothing)

        self.accuracy = MulticlassAccuracy(num_classes=spec.num_classes, average="micro")
        self.macro_f1 = MulticlassF1Score(num_classes=spec.num_classes, average="macro")
        self.balanced = MulticlassAccuracy(num_classes=spec.num_classes, average="macro")
        self.predictions: list[tuple[int, int]] = []
        """(true class id, predicted class id) per crop of the last evaluation pass."""
        self.scores: list[list[float]] = []
        """The full logits per crop of the last evaluation pass, in loader order."""
        self.trainable_result: TrainableResult | None = None
        self._epoch_started: float | None = None
        self.epoch_seconds: list[float] = []

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        if self.gray is not None:
            batch = self.gray(batch)
        return self.model(batch)  # type: ignore[no-any-return]

    def setup(self, stage: str) -> None:
        del stage
        self.trainable_result = resolve_trainable(
            self.model, self.config.model.trainable, head_prefix=self.head_prefix
        )

    def on_train_epoch_start(self) -> None:
        self._epoch_started = time.monotonic()

    def on_train_epoch_end(self) -> None:
        if self._epoch_started is None:  # pragma: no cover - no training epoch
            return
        seconds = time.monotonic() - self._epoch_started
        self.epoch_seconds.append(seconds)
        self.log("time/epoch_seconds", seconds, on_epoch=True)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> torch.Tensor:
        images, targets = batch
        loss = self.criterion(self(images), targets)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss  # type: ignore[no-any-return]

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> None:
        images, targets = batch
        scores = self(images)
        self.log("val/loss", self.criterion(scores, targets), on_epoch=True, prog_bar=True)
        self.log("val/accuracy", self.accuracy(scores, targets), on_epoch=True, prog_bar=True)
        self.log("val/macro_f1", self.macro_f1(scores, targets), on_epoch=True)
        self.log("val/balanced_accuracy", self.balanced(scores, targets), on_epoch=True)
        self._remember(scores, targets)

    def predict_over(
        self, loader: Iterable[tuple[torch.Tensor, torch.Tensor]], device: torch.device | str
    ) -> int:
        """Recompute the remembered predictions with the current (restored) weights."""
        was_training = self.training
        self.eval()
        self.to(device)
        self.predictions.clear()
        self.scores.clear()
        total = len(loader) if isinstance(loader, Sized) else 0
        interval = max(1, total // 20) if total else 0
        started = time.monotonic()
        with torch.no_grad():
            for number, (images, targets) in enumerate(loader):
                if interval and number % interval == 0:
                    minutes = (time.monotonic() - started) / 60
                    print(f"  predicting {number}/{total} ({minutes:.1f} min)", flush=True)
                self._remember(self(images.to(device)), targets)
        self.train(was_training)
        return len(self.predictions)

    def _remember(self, scores: torch.Tensor, targets: torch.Tensor) -> None:
        """Store predictions as class ids rather than column indices."""
        on_cpu = scores.detach().float().cpu()
        predicted = on_cpu.argmax(dim=1).tolist()
        self.scores.extend(on_cpu.tolist())
        for true_index, predicted_index in zip(targets.cpu().tolist(), predicted, strict=True):
            self.predictions.append(
                (self.spec.class_ids[int(true_index)], self.spec.class_ids[int(predicted_index)])
            )

    def on_validation_epoch_start(self) -> None:
        self.predictions.clear()
        self.scores.clear()

    def parameter_groups(self) -> list[dict[str, Any]]:
        """Encoder weights, norms and biases (no weight decay), and the head."""
        base = self.config.optim.learning_rate
        head_rate = self.config.optim.head_learning_rate or base
        decayed, undecayed, head_params = [], [], []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith(self.head_prefix + "."):
                head_params.append(parameter)
            elif parameter.ndim <= 1:
                undecayed.append(parameter)
            else:
                decayed.append(parameter)

        decay = self.config.optim.weight_decay
        groups: list[dict[str, Any]] = []
        if decayed:
            groups.append({"params": decayed, "lr": base, "weight_decay": decay})
        if undecayed:
            groups.append({"params": undecayed, "lr": base, "weight_decay": 0.0})
        if head_params:
            groups.append({"params": head_params, "lr": head_rate, "weight_decay": decay})
        if not groups:
            raise ValueError("no trainable parameter left; the policy froze everything")
        return groups

    def configure_optimizers(self) -> torch.optim.Optimizer | OptimizerLRSchedulerConfig:
        optimiser = torch.optim.AdamW(self.parameter_groups())
        schedule = self._schedule()
        if schedule is None:
            return optimiser
        return OptimizerLRSchedulerConfig(
            optimizer=optimiser,
            lr_scheduler=LRSchedulerConfigType(
                scheduler=torch.optim.lr_scheduler.LambdaLR(optimiser, schedule),
                interval="epoch",
                frequency=1,
            ),
        )

    def _schedule(self) -> Any:
        """Learning-rate multiplier per epoch: linear warm-up, then cosine or step decay."""
        optim = self.config.optim
        if optim.scheduler == "none" and optim.warmup_epochs == 0:
            return None
        total = optim.epochs
        warmup = optim.warmup_epochs

        def multiplier(epoch: int) -> float:
            if epoch < warmup:
                return (epoch + 1) / (warmup + 1)
            if optim.scheduler == "cosine":
                progress = (epoch - warmup) / max(1, total - warmup)
                return 0.5 * (1.0 + math.cos(math.pi * progress))
            if optim.scheduler == "step":
                return 0.1 ** ((epoch - warmup) // max(1, (total - warmup) // 3))
            return 1.0

        return multiplier

    def deployable_state_dict(self) -> dict[str, torch.Tensor]:
        """The weights inference needs, without optimiser or scheduler state."""
        return {name: tensor.cpu() for name, tensor in self.model.state_dict().items()}
