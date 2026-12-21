"""A gray model gets `GrayscaleInput` from `load_classifier`; RGB blobs are left as they are."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from enaible2_core.artifacts import state_dict_sha256
from enaible2_core.contracts.instances import PreprocSpec
from enaible2_core.modelspec import ModelSpec
from enaible2_core.modelspec.blob import blob
from enaible2_core.modelspec.color import GrayscaleInput
from inference.classifier import build_torchvision, load_classifier
from inference.prototypes import PROTO_KEY

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _spec(color: str) -> ModelSpec:
    return ModelSpec(
        source="torchvision",
        arch="convnext_tiny",
        init="scratch",
        num_classes=3,
        class_ids=(4, 12, 53),
        preprocessing=PreprocSpec(
            mean=MEAN, std=STD, canvas=(64, 64), channels=3, scaling="global", color=color
        ),
        license="BSD-3-Clause",
    )


@pytest.fixture(scope="module")
def weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    model, _, _ = build_torchvision(_spec("rgb"))
    return model.state_dict()


def _write(tmp_path: Path, payload: dict, name: str = "classifier.pt") -> Path:
    path = tmp_path / name
    torch.save(payload, path)
    return path


def _crops() -> torch.Tensor:
    return torch.randint(0, 256, (2, 3, 64, 64), generator=torch.Generator().manual_seed(1))


def test_a_gray_blob_is_fed_gray(tmp_path: Path, weights: dict[str, torch.Tensor]) -> None:
    rgb = load_classifier(_write(tmp_path, blob(_spec("rgb"), weights)), device="cpu")
    gray = load_classifier(_write(tmp_path, blob(_spec("gray"), weights), "gray.pt"), device="cpu")
    logits_gray, features_gray = gray.forward_crops(_crops())

    reference = torch.nn.Sequential(GrayscaleInput(MEAN, STD), rgb.model).eval()
    batch = (_crops().float() / 255.0 - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(
        1, 3, 1, 1
    )
    with torch.no_grad():
        expected = reference(batch)
    assert torch.allclose(logits_gray, expected, atol=1e-5)
    # The head hook still fires inside the wrapped model and sees gray features.
    assert features_gray.shape[0] == 2
    logits_rgb, _ = rgb.forward_crops(_crops())
    assert not torch.allclose(logits_rgb, logits_gray, atol=1e-3)


def test_an_rgb_blob_is_left_alone(tmp_path: Path, weights: dict[str, torch.Tensor]) -> None:
    clf = load_classifier(_write(tmp_path, blob(_spec("rgb"), weights)), device="cpu")
    assert not any(isinstance(m, GrayscaleInput) for m in clf.model.modules())


def test_prototypes_fitted_without_the_stage_are_not_used(
    tmp_path: Path, weights: dict[str, torch.Tensor], caplog: pytest.LogCaptureFixture
) -> None:
    payload = blob(
        _spec("gray"),
        weights,
        **{PROTO_KEY: {"state_dict_sha256": state_dict_sha256(weights)}},
    )
    clf = load_classifier(_write(tmp_path, payload), device="cpu", load_prototypes=True)
    assert clf.prototypes is None
    assert "not fitted under input colour" in caplog.text


def test_a_gray_blob_without_prototypes_loads(tmp_path: Path, weights: dict[str, torch.Tensor]) -> None:
    clf = load_classifier(_write(tmp_path, blob(_spec("gray"), weights)), device="cpu", load_prototypes=True)
    assert clf.prototypes is None
