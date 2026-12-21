from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from enaible2_core.contracts import CropMode, HeadKind, PreprocSpec
from enaible2_core.modelspec import (
    HeadSpec,
    ModelSpec,
    TrainableSpec,
    canonical_name,
    load,
    resolve,
    save,
)
from enaible2_core.modelspec.blob import BLOB_VERSION
from enaible2_core.modelspec.color import GrayscaleInput, wrap_for_color

RGB = PreprocSpec(mean=(0.5,) * 3, std=(0.2,) * 3, canvas=(768, 768), channels=3)
RGBM = PreprocSpec(mean=(0.5,) * 4, std=(0.2,) * 4, canvas=(768, 768), channels=4)


def _spec(**overrides: object) -> ModelSpec:
    fields: dict[str, object] = {
        "source": "torchvision",
        "arch": "efficientnet_b4",
        "init": "pretrained",
        "weights_tag": "IMAGENET1K_V1",
        "num_classes": 3,
        "class_ids": (3, 12, 41),
        "preprocessing": RGB,
        "license": "Apache-2.0",
    }
    fields.update(overrides)
    return ModelSpec(**fields)  # type: ignore[arg-type]


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4)),
            nn.Sequential(nn.Conv2d(4, 8, 3), nn.BatchNorm2d(8)),
        )
        self.classifier = nn.Linear(8, 3)


class TestModelSpec:
    def test_it_round_trips_through_json(self) -> None:
        spec = _spec()
        assert ModelSpec.model_validate_json(spec.model_dump_json()) == spec

    def test_the_class_ids_must_match_the_class_count(self) -> None:
        with pytest.raises(ValueError, match="class ids for num_classes"):
            _spec(num_classes=4)

    def test_scratch_may_not_claim_pretrained_weights(self) -> None:
        with pytest.raises(ValueError, match="cannot carry a weights_tag"):
            _spec(init="scratch")

    def test_pretrained_must_name_what_it_started_from(self) -> None:
        with pytest.raises(ValueError, match="needs the weights_tag"):
            _spec(weights_tag=None)

    def test_the_channel_count_must_match_the_crop_mode(self) -> None:
        with pytest.raises(ValueError, match="needs 4 channels"):
            _spec(input_mode=CropMode.RGBM)
        _spec(input_mode=CropMode.RGBM, preprocessing=RGBM)

    def test_a_missing_licence_raises(self) -> None:
        with pytest.raises(ValueError, match="license is mandatory"):
            _spec(license="")


class TestHeadSpec:
    def test_a_metric_head_must_declare_its_embedding_dimension(self) -> None:
        with pytest.raises(ValueError, match="declares no dimension"):
            HeadSpec(kind=HeadKind.ARCFACE)
        HeadSpec(kind=HeadKind.ARCFACE, embedding_dim=512)

    def test_sub_centers_belong_to_exactly_one_head(self) -> None:
        with pytest.raises(ValueError, match="sub_centers is meaningless"):
            HeadSpec(kind=HeadKind.ARCFACE, embedding_dim=512, sub_centers=3)
        with pytest.raises(ValueError, match="needs sub_centers"):
            HeadSpec(kind=HeadKind.SUBCENTER_ARCFACE, embedding_dim=512)

    def test_softmax_needs_nothing_extra(self) -> None:
        assert HeadSpec().kind is HeadKind.SOFTMAX


class TestTrainableSpec:
    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"policy": "last_n_blocks"}, "needs n"),
            ({"policy": "pattern"}, "needs at least one pattern"),
            ({"policy": "all", "n": 2}, "n is meaningless"),
            ({"policy": "all", "patterns": ("x",)}, "patterns are meaningless"),
            ({"policy": "all", "layerwise_lr_decay": 1.5}, "must lie in"),
        ],
    )
    def test_a_policy_must_carry_exactly_its_own_parameters(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            TrainableSpec(**kwargs)  # type: ignore[arg-type]


class TestResolveTrainable:
    def test_all_selects_everything_and_reports_the_fraction(self) -> None:
        result = resolve(_Net(), TrainableSpec(policy="all"))
        assert result.trainable_params == result.total_params
        assert result.fraction == 1.0
        assert "100.0%" in result.summary()

    def test_head_only_selects_the_head_and_freezes_the_rest(self) -> None:
        model = _Net()
        result = resolve(model, TrainableSpec(policy="head_only"), head_prefix="classifier")
        assert set(result.trainable_names) == {"classifier.weight", "classifier.bias"}
        frozen = dict(model.named_parameters())
        assert not frozen["features.0.0.weight"].requires_grad
        assert frozen["classifier.weight"].requires_grad

    def test_head_only_without_a_prefix_raises_rather_than_guessing(self) -> None:
        with pytest.raises(ValueError, match="guessing it freezes the head"):
            resolve(_Net(), TrainableSpec(policy="head_only"))

    def test_a_prefix_matching_nothing_raises(self) -> None:
        with pytest.raises(ValueError, match="matches no parameter"):
            resolve(_Net(), TrainableSpec(policy="head_only"), head_prefix="fc")

    def test_last_n_blocks_takes_the_last_ones_plus_the_head(self) -> None:
        result = resolve(
            _Net(), TrainableSpec(policy="last_n_blocks", n=1), head_prefix="classifier"
        )
        assert all(name.startswith(("features.1", "classifier")) for name in result.trainable_names)
        assert 0.0 < result.fraction < 1.0

    def test_bn_only_finds_normalisation_layers_by_type_not_by_name(self) -> None:
        result = resolve(_Net(), TrainableSpec(policy="bn_only"))
        assert set(result.trainable_names) == {
            "features.0.1.weight",
            "features.0.1.bias",
            "features.1.1.weight",
            "features.1.1.bias",
        }
        assert result.trainable_params < result.total_params

    def test_pattern_matches_with_globs(self) -> None:
        result = resolve(_Net(), TrainableSpec(policy="pattern", patterns=("features.1.*",)))
        assert all(name.startswith("features.1.") for name in result.trainable_names)

    def test_a_pattern_matching_nothing_raises(self) -> None:
        with pytest.raises(ValueError, match="none of the patterns"):
            resolve(_Net(), TrainableSpec(policy="pattern", patterns=("nothing.*",)))

    def test_the_resolved_result_differs_from_the_intent(self) -> None:
        model = _Net()
        head = resolve(model, TrainableSpec(policy="head_only"), head_prefix="classifier")
        blocks = resolve(
            model, TrainableSpec(policy="last_n_blocks", n=1), head_prefix="classifier"
        )
        assert head.trainable_params < blocks.trainable_params < head.total_params


class TestCheckpointBlob:
    def test_it_saves_and_loads_through_the_canonical_name(self, tmp_path: Path) -> None:
        spec = _spec()
        name = canonical_name(spec, role="classifier")
        assert name == "efficientnet-b4-classifier-aabb.pt"

        state = {"classifier.weight": torch.zeros(3, 8)}
        path = save(tmp_path / name, spec, state)
        restored_spec, restored_state = load(path)
        assert restored_spec == spec
        assert torch.equal(restored_state["classifier.weight"], state["classifier.weight"])

    def test_the_crop_mode_reaches_the_filename(self, tmp_path: Path) -> None:
        spec = _spec(input_mode=CropMode.RGBM, preprocessing=RGBM)
        assert canonical_name(spec, role="classifier") == "efficientnet-b4-classifier-aabb-rgbm.pt"

    def test_a_name_contradicting_the_spec_cannot_be_written(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="artifact name lies"):
            save(tmp_path / "resnet50-classifier-aabb.pt", _spec(), {})

    def test_a_checkpoint_without_a_spec_refuses_to_load(self, tmp_path: Path) -> None:
        path = tmp_path / "efficientnet-b4-classifier-aabb.pt"
        torch.save({"arch": "efficientnet_b4", "state_dict": {}}, path)
        with pytest.raises(ValueError, match="carries no model spec"):
            load(path)

    def test_a_newer_blob_layout_refuses_rather_than_guessing(self, tmp_path: Path) -> None:
        path = tmp_path / "efficientnet-b4-classifier-aabb.pt"
        torch.save(
            {"blob_version": 99, "arch": "efficientnet_b4", "spec": {}, "state_dict": {}}, path
        )
        with pytest.raises(ValueError, match="Upgrade enaible2-core"):
            load(path)


GRAY = PreprocSpec(
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    canvas=(384, 384),
    channels=3,
    color="gray",
)


class TestInputColor:
    def test_rgb_is_the_default_and_survives_json(self) -> None:
        assert RGB.color == "rgb"
        spec = _spec(preprocessing=GRAY)
        assert ModelSpec.model_validate_json(spec.model_dump_json()) == spec

    def test_a_gray_blob_round_trips(self, tmp_path: Path) -> None:
        spec = _spec(preprocessing=GRAY)
        path = save(tmp_path / canonical_name(spec, role="classifier"), spec, {})
        assert load(path)[0].preprocessing.color == "gray"
        assert torch.load(path, weights_only=False)["blob_version"] == BLOB_VERSION == 2


class TestGrayscaleInput:
    def _normalised(self, rgb: torch.Tensor, pre: PreprocSpec) -> torch.Tensor:
        mean = torch.tensor(pre.mean).view(1, -1, 1, 1)
        std = torch.tensor(pre.std).view(1, -1, 1, 1)
        return (rgb - mean) / std

    def test_it_is_bt601_luma_on_three_channels_renormalised(self) -> None:
        rgb = torch.rand(2, 3, 5, 7, generator=torch.Generator().manual_seed(0))
        out = GrayscaleInput(GRAY.mean, GRAY.std)(self._normalised(rgb, GRAY))
        luma = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        expected = self._normalised(luma.unsqueeze(1).expand(-1, 3, -1, -1), GRAY)
        assert out.shape == (2, 3, 5, 7)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_a_mask_channel_passes_through(self) -> None:
        batch = torch.rand(1, 4, 3, 3)
        out = GrayscaleInput(RGBM.mean, RGBM.std)(batch)
        assert out.shape == batch.shape
        assert torch.equal(out[:, 3], batch[:, 3])

    def test_it_follows_the_dtype_of_the_batch(self) -> None:
        out = GrayscaleInput(GRAY.mean, GRAY.std)(torch.rand(1, 3, 2, 2, dtype=torch.float64))
        assert out.dtype == torch.float64

    def test_wrapping_is_a_no_op_for_rgb_and_keeps_submodules_for_gray(self) -> None:
        net = _Net()
        assert wrap_for_color(net, RGB) is net
        wrapped = wrap_for_color(net, GRAY)
        assert isinstance(wrapped, nn.Sequential)
        assert isinstance(wrapped[0], GrayscaleInput) and wrapped[1] is net
        assert wrapped.state_dict().keys() == {f"1.{k}" for k in net.state_dict()}
