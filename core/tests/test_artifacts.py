from __future__ import annotations

import logging
import re
from typing import ClassVar

import pytest
import torch

from enaible2_core.artifacts import (
    artifact_name,
    parse_artifact_name,
    state_dict_sha256,
    verify,
)
from enaible2_core.contracts import Superclass

CANONICAL = [
    "efficientnet-b4-classifier-aabb.pt",
    "efficientnet-b4-classifier-aabb-proto.pt",
    "efficientnet-b4-metric-arcface-aabb.pt",
    "dinov3-vitl16-classifier-aabb.pt",
]
"""Names that follow the grammar."""

OUTSIDE = [
    "checkpoint.pt",
    "classifier.pt",
    "best.pt",
    "model_final.pt",
    "convnext_classifier.pt",
    "resnet50_head.pt",
]
"""Names outside the grammar. They must stay loadable, so they may not raise in `verify`."""

COLLIDING = [
    ("store_efficientnet-b4-metric-arcface-aabb.pt", "store_efficientnet-b4"),
    ("store_efficientnet-b4-metric-supcon-aabb.pt", "store_efficientnet-b4"),
]
"""Names that parse, but to the wrong architecture.

A `store_` prefix is not the grammar's `store` role. Splitting on hyphens leaves the
prefix glued to the arch, so the parse succeeds with `store_efficientnet-b4`, and under
`strict=True` the name is refused as contradicting the blob. The canonical name is
`efficientnet-b4-store-aabb.pt`."""


@pytest.mark.parametrize("name", CANONICAL)
def test_every_real_canonical_name_round_trips(name: str) -> None:
    parsed = parse_artifact_name(name)
    assert artifact_name(**parsed, ext=".pt") == name


@pytest.mark.parametrize("name", OUTSIDE)
def test_pre_convention_names_do_not_parse(name: str) -> None:
    with pytest.raises(ValueError, match="does not match the artifact grammar"):
        parse_artifact_name(name)


@pytest.mark.parametrize(("name", "arch"), COLLIDING)
def test_the_store_prefix_is_absorbed_into_the_arch(name: str, arch: str) -> None:
    assert parse_artifact_name(name)["arch"] == arch
    with pytest.raises(ValueError, match="artifact name lies"):
        verify(name, {"arch": "efficientnet_b4"}, strict=True)


class TestGrammar:
    def test_the_default_input_mode_writes_no_token(self) -> None:
        assert artifact_name(arch="resnet50", role="classifier") == "resnet50-classifier-aabb.pt"
        assert (
            artifact_name(arch="resnet50", role="classifier", input_mode="rgbm")
            == "resnet50-classifier-aabb-rgbm.pt"
        )

    def test_an_arch_spanning_several_tokens_is_recovered_whole(self) -> None:
        name = artifact_name(arch="efficientnet-b4-twotower", role="metric-arcface")
        assert parse_artifact_name(name)["arch"] == "efficientnet-b4-twotower"

    def test_a_role_word_inside_an_arch_name_is_not_mistaken_for_the_role(self) -> None:
        name = artifact_name(arch="head-resnet50", role="classifier")
        assert parse_artifact_name(name) == {
            "arch": "head-resnet50",
            "role": "classifier",
            "dataset": "aabb",
            "input_mode": "aabb",
            "superclass": None,
            "variant": None,
            "proto": False,
        }

    def test_underscores_in_the_arch_become_hyphens(self) -> None:
        assert artifact_name(arch="efficientnet_b4", role="classifier").startswith(
            "efficientnet-b4-"
        )

    def test_the_superclass_enum_and_its_token_agree(self) -> None:
        by_enum = artifact_name(arch="r", role="classifier", superclass=Superclass.SCREW)
        by_token = artifact_name(arch="r", role="classifier", superclass="screw")
        assert by_enum == by_token == "r-classifier-aabb-screw.pt"

    def test_all_slots_together_round_trip(self) -> None:
        name = artifact_name(
            arch="convnext-base",
            role="metric-supcon",
            input_mode="rgbm",
            superclass=Superclass.WASHER,
            variant="seed3",
            proto=True,
        )
        assert name == "convnext-base-metric-supcon-aabb-rgbm-washer-seed3-proto.pt"
        assert artifact_name(**parse_artifact_name(name), ext=".pt") == name

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"role": "classificator"}, "unknown role"),
            ({"role": "classifier", "dataset": "obb"}, "unknown dataset"),
            ({"role": "classifier", "input_mode": "rgb"}, "unknown input_mode"),
            ({"role": "classifier", "superclass": "bolts"}, "unknown superclass"),
            ({"role": "classifier", "variant": "Seed 3"}, "invalid variant"),
        ],
    )
    def test_anything_outside_the_vocabulary_raises(
        self, kwargs: dict[str, str], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            artifact_name(arch="resnet50", **kwargs)  # type: ignore[arg-type]


class TestVerify:
    BLOB: ClassVar[dict[str, str]] = {"arch": "efficientnet_b4"}

    def test_an_agreeing_name_passes_silently(self) -> None:
        verify("efficientnet-b4-classifier-aabb.pt", self.BLOB, strict=True)

    def test_a_lying_name_is_refused_in_production(self) -> None:
        with pytest.raises(ValueError, match="artifact name lies"):
            verify("resnet50-classifier-aabb.pt", self.BLOB, strict=True)

    def test_the_message_names_the_file_it_should_have_been(self) -> None:
        with pytest.raises(ValueError, match=re.escape("efficientnet-b4-classifier-aabb.pt")):
            verify("resnet50-classifier-aabb.pt", self.BLOB, strict=True)

    def test_non_strict_mode_warns_instead_of_raising(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            verify("resnet50-classifier-aabb.pt", self.BLOB, strict=False)
        assert "artifact name lies" in caplog.text

    def test_a_name_outside_the_convention_is_skipped_even_in_production(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            verify("checkpoint.pt", self.BLOB, strict=True)
        assert "outside the naming convention" in caplog.text

    def test_a_blob_without_an_arch_cannot_be_checked_and_says_so(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            verify("efficientnet-b4-classifier-aabb.pt", {}, strict=True)
        assert "carries no 'arch' key" in caplog.text


class TestCheckpointHash:
    @staticmethod
    def _state() -> dict[str, object]:
        return {"fc.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3), "steps": 1200}

    def test_the_same_weights_hash_the_same(self) -> None:
        assert state_dict_sha256(self._state()) == state_dict_sha256(self._state())

    def test_a_changed_value_changes_the_hash(self) -> None:
        changed = self._state()
        changed["fc.weight"] = changed["fc.weight"] + 1  # type: ignore[operator]
        assert state_dict_sha256(changed) != state_dict_sha256(self._state())

    def test_a_non_contiguous_view_hashes_like_its_contiguous_copy(self) -> None:
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        assert state_dict_sha256({"w": base.t()}) == state_dict_sha256({"w": base.t().contiguous()})

    def test_key_order_does_not_matter(self) -> None:
        forward = {"a": torch.ones(2), "b": torch.zeros(2)}
        backward = {"b": torch.zeros(2), "a": torch.ones(2)}
        assert state_dict_sha256(forward) == state_dict_sha256(backward)

    def test_non_tensor_entries_are_part_of_the_identity(self) -> None:
        first = self._state()
        second = {**first, "steps": 1201}
        assert state_dict_sha256(first) != state_dict_sha256(second)
