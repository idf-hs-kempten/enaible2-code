from __future__ import annotations

from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import ValidationError

from enaible2_train.training.config import RunConfig, from_dict
from enaible2_train.training.run import CONF, RESERVED


def composed(*overrides: str) -> tuple[dict[str, Any], RunConfig]:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        settings = compose("config", overrides=list(overrides))
    payload = OmegaConf.to_container(settings, resolve=True)
    assert isinstance(payload, dict)
    named = {str(k): v for k, v in payload.items()}
    return named, from_dict({k: v for k, v in named.items() if k not in RESERVED})


def test_the_root_configuration_composes() -> None:
    payload, config = composed()
    assert config.model.arch == "convnext_base"
    assert payload["eval_sets"][0]["name"] == "holdout"


def test_station_full_carries_the_tuned_recipe() -> None:
    payload, config = composed("+experiment=station-full")
    assert config.model.input_color == "gray"
    assert config.crop.scaling == "global" and config.crop.canvas == (384, 384)
    assert config.photometric.preset == "medium" and config.photometric.reseed_per_epoch
    assert config.optim.precision == "bf16-mixed" and config.data.box_source == "sam3"
    assert config.extend.from_blob is None
    assert payload["runtime"]["resume"] == "auto"
    assert [entry["name"] for entry in payload["eval_sets"]] == ["synth-holdout"]


def test_the_overrides_production_training_passes_compose() -> None:
    payload, config = composed(
        "+experiment=station-anchor",
        "extend.from_blob=/models/base/classifier.pt",
        "data.class_ids=[7,3,9]",
        "data.dataset=/corpus/v4/index/train",
        "data.dataset_version=v4",
        "data.split=/corpus/v4/splits/train",
        "data.train_fraction=1.0",
        "paths.images=/corpus/v4/images",
        "paths.annotations=null",
        "eval_sets.0.dataset=/corpus/v4/index/cal",
        "eval_sets.0.split=/corpus/v4/splits/cal",
        "eval_sets.0.split_part=train",
        "eval_sets.0.annotations=null",
        "optim.epochs=1",
        "optim.warmup_epochs=0",
        "model.ema_decay=0.999",
    )
    assert config.extend.anchor and config.data.class_ids == (7, 3, 9)
    assert config.optim.epochs == 1 and config.model.ema_decay == 0.999
    holdout = payload["eval_sets"][0]
    assert holdout["dataset"] == "/corpus/v4/index/cal" and holdout["images"] == "/corpus/v4/images"


def test_an_unknown_key_is_an_error() -> None:
    with pytest.raises(ValidationError):
        from_dict({"data": {"datset": "x"}})


def test_an_anchor_without_a_blob_is_refused() -> None:
    with pytest.raises(ValidationError, match="from_blob"):
        from_dict({"extend": {"anchor": True}})


def test_a_preset_without_magnitudes_is_refused() -> None:
    with pytest.raises(ValidationError, match="magnitude"):
        from_dict({"photometric": {"preset": "medium"}})


def test_the_warmup_must_fit_inside_the_run() -> None:
    with pytest.raises(ValidationError, match="warmup"):
        from_dict({"optim": {"epochs": 2, "warmup_epochs": 2}})


def test_the_full_eval_set_list_with_evaluate_on_composes() -> None:
    holdout = (
        "{name:'synth-holdout',kind:'instances',dataset:'/c/v2/index/cal',version:'v2',"
        "split:'/c/v2/splits/cal',split_part:'train',images:'/c/v2/images',annotations:null}"
    )
    real = (
        "{name:'eval-bags',kind:'instances',dataset:'/d/eval_bags',version:'v1',"
        "split:'/j/root/datasets/splits/eval-bags',split_part:'dev',images:'/d/eval_bags/images',"
        "annotations:null}"
    )
    payload, _ = composed(
        "+experiment=station-full",
        "evaluate_on.dataset='/d/eval_bags'",
        "evaluate_on.split='/j/root/datasets/splits/eval-bags'",
        "evaluate_on.split_part='dev'",
        "evaluate_on.images='/d/eval_bags/images'",
        "evaluate_on.annotations=null",
        f"eval_sets=[{real},{holdout}]",
    )
    from omegaconf import OmegaConf

    from enaible2_train.training.run import eval_sets_from

    sets = eval_sets_from(OmegaConf.create(payload))
    assert [entry.name for entry in sets] == ["eval-bags", "synth-holdout"]
    assert sets[1].version == "v2"


def test_an_evaluate_on_that_differs_from_the_first_set_is_refused() -> None:
    from omegaconf import OmegaConf

    from enaible2_train.training.run import eval_sets_from

    payload, _ = composed("+experiment=station-full", "evaluate_on.dataset=/other")
    with pytest.raises(ValueError, match=r"evaluate_on\.dataset"):
        eval_sets_from(OmegaConf.create(payload))
