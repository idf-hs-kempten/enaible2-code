from __future__ import annotations

import pytest
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

from enaible2_train.training.ema import WeightEMA, swapped


class Tiny(pl.LightningModule):
    """The smallest module with a `.model`, which is what the callback averages."""

    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 3))

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], _: int) -> torch.Tensor:
        images, targets = batch
        return torch.nn.functional.cross_entropy(self.model(images), targets)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def loader() -> DataLoader[tuple[torch.Tensor, ...]]:
    generator = torch.Generator().manual_seed(0)
    images = torch.randn(8, 3, 2, 2, generator=generator)
    targets = torch.randint(0, 3, (8,), generator=generator)
    return DataLoader(TensorDataset(images, targets), batch_size=4)


def _trainer(*callbacks: pl.Callback, epochs: int = 2) -> pl.Trainer:
    return pl.Trainer(
        max_epochs=epochs,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=True,
        callbacks=list(callbacks),
    )


def _trained(*callbacks: pl.Callback) -> dict[str, torch.Tensor]:
    pl.seed_everything(3, workers=True)
    model = Tiny()
    _trainer(*callbacks).fit(model, loader())
    return {k: v.detach().clone() for k, v in model.model.state_dict().items()}


def test_the_average_does_not_change_the_trained_weights() -> None:
    plain = _trained()
    with_ema = _trained(WeightEMA(0.9))
    assert plain.keys() == with_ema.keys()
    for key in plain:
        assert torch.equal(plain[key], with_ema[key]), key


def test_the_average_follows_every_optimizer_step_and_differs_from_the_weights() -> None:
    pl.seed_everything(3, workers=True)
    ema = WeightEMA(0.9)
    model = Tiny()
    trainer = _trainer(ema)
    trainer.fit(model, loader())

    assert ema.updates == trainer.global_step == 4
    averaged = ema.averaged_state()
    raw = model.model.state_dict()
    assert averaged.keys() == raw.keys()
    assert not torch.equal(averaged["1.weight"], raw["1.weight"])


def test_the_first_update_copies_and_later_ones_mix_with_the_decay() -> None:
    net = torch.nn.Linear(2, 1, bias=False)
    module = pl.LightningModule()
    module.model = net
    ema = WeightEMA(0.5)

    class _Trainer:
        global_step = 0

    trainer = _Trainer()
    ema.on_fit_start(trainer, module)  # type: ignore[arg-type]
    with torch.no_grad():
        net.weight.fill_(2.0)
    trainer.global_step = 1
    ema.on_train_batch_end(trainer, module, None, None, 0)  # type: ignore[arg-type]
    with torch.no_grad():
        net.weight.fill_(4.0)
    trainer.global_step = 2
    ema.on_train_batch_end(trainer, module, None, None, 1)  # type: ignore[arg-type]
    ema.on_train_batch_end(trainer, module, None, None, 2)  # type: ignore[arg-type]

    assert ema.updates == 2, "no new optimiser step, no new update"
    assert torch.allclose(ema.averaged_state()["weight"], torch.full((1, 2), 3.0))


def test_the_swap_restores_the_raw_weights_exactly() -> None:
    net = torch.nn.Linear(3, 2)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    other = {k: torch.zeros_like(v) for k, v in before.items()}

    with swapped(net, other):
        assert torch.count_nonzero(net.weight) == 0

    for key, value in before.items():
        assert torch.equal(net.state_dict()[key], value)


def test_the_average_travels_in_the_checkpoint_state() -> None:
    pl.seed_everything(3, workers=True)
    first = WeightEMA(0.9)
    model = Tiny()
    _trainer(first, epochs=1).fit(model, loader())

    second = WeightEMA(0.9)
    second.load_state_dict(first.state_dict())
    second.on_fit_start(_trainer(epochs=1), model)
    for key, value in first.averaged_state().items():
        assert torch.equal(second.averaged_state()[key], value), key


def test_a_checkpoint_with_another_decay_is_refused() -> None:
    with pytest.raises(ValueError, match="EMA decay"):
        WeightEMA(0.999).load_state_dict({"decay": 0.9, "average": None})


def test_a_decay_outside_the_unit_interval_is_refused() -> None:
    with pytest.raises(ValueError):
        WeightEMA(1.0)
