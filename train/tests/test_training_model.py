from __future__ import annotations

from pathlib import Path

import pytest
import torch

from enaible2_train.training import extend, registry
from enaible2_train.training.config import RunConfig
from enaible2_train.training.datamodule import preprocessing_for
from enaible2_train.training.module import InstanceClassifier
from tests.helpers import tiny_blob


def fc_weight(model: InstanceClassifier) -> torch.Tensor:
    layer = model.model.fc
    assert isinstance(layer, torch.nn.Linear)
    return layer.weight.detach()


def classifier(classes: tuple[int, ...], **optim: object) -> InstanceClassifier:
    config = RunConfig.model_validate(
        {
            "model": {"arch": "resnet18", "init": "scratch", "weights_tag": None},
            "crop": {"canvas": (32, 32)},
            "optim": {"epochs": 10, **optim},
        }
    )
    spec = config.to_model_spec(preprocessing_for(config, (0.5,) * 3, (0.25,) * 3), classes)
    return InstanceClassifier(config, spec, pretrained=False)


def test_the_head_is_sized_to_the_classes() -> None:
    model = classifier((4, 2, 9))
    assert model.head_prefix == "fc"
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 3)


def test_offline_missing_weights_are_a_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(registry.OFFLINE_ENV, "1")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="are missing"):
        registry.require_cached_weights("resnet18", "IMAGENET1K_V1")


def test_an_anchor_keeps_rows_by_class_id(tmp_path: Path) -> None:
    base = tiny_blob(tmp_path / "resnet18-classifier-aabb.pt", classes=(1, 5, 0))
    from enaible2_core.modelspec import blob

    _, state = blob.load(base)
    model = classifier((0, 1, 2))
    fresh = fc_weight(model).clone()
    assert extend.load_anchor_weights(model, base, class_ids=(0, 1, 2)) == 3
    weight = fc_weight(model)
    assert torch.equal(weight[0], state["fc.weight"][2])
    assert torch.equal(weight[1], state["fc.weight"][0])
    assert torch.equal(weight[2], fresh[2]), "a new class starts fresh"
    assert torch.equal(model.model.state_dict()["conv1.weight"], state["conv1.weight"])


def test_an_anchor_without_any_known_class_is_refused(tmp_path: Path) -> None:
    base = tiny_blob(tmp_path / "resnet18-classifier-aabb.pt", classes=(7, 8))
    with pytest.raises(ValueError, match="fresh training"):
        extend.load_anchor_weights(classifier((0, 1)), base, class_ids=(0, 1))


def test_the_schedule_warms_up_and_decays() -> None:
    schedule = classifier((0, 1), warmup_epochs=2)._schedule()
    values = [schedule(epoch) for epoch in range(10)]
    assert values[0] < values[1] < values[2] == 1.0
    assert values[-1] < values[5] < 1.0


def test_norms_and_biases_get_no_weight_decay() -> None:
    groups = classifier((0, 1), weight_decay=0.1).parameter_groups()
    assert [group["weight_decay"] for group in groups] == [0.1, 0.0, 0.1]
