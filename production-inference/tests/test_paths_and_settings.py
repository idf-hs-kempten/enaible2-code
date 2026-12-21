"""Things that break a deployment silently: SAM3 paths, env parsing, no model switch on load errors."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from enaible2_core.bundle import Registry
from inference.detector import DetectorLoadError, resolve_bpe_path
from inference.settings import ServiceSettings


def test_bpe_vocabulary_resolves_from_the_sam3_checkout() -> None:
    pytest.importorskip("enaible2_core.sam3")
    try:
        path = resolve_bpe_path()
    except DetectorLoadError as error:
        pytest.skip(f"no SAM3 checkout: {error}")
    assert path.is_file() and path.name == "bpe_simple_vocab_16e6.txt.gz"
    assert path.stat().st_size > 1_000_000


def test_env_defaults_follow_the_station_layout() -> None:
    settings = ServiceSettings.from_env({})
    assert str(settings.config_path) == "/station/config/station.toml"
    assert str(settings.models_dir) == "/station/models"
    assert str(settings.captures_dir) == "/station/data/captures"
    assert str(settings.log_dir) == "/station/data/log"
    assert settings.training_url == "http://training:8100" and not settings.allow_cpu
    assert settings.smoke_image is None and settings.sam3_checkpoint is None
    assert settings.errors == ()


def test_optional_paths_are_read_from_the_environment() -> None:
    settings = ServiceSettings.from_env(
        {"PROD_SMOKE_IMAGE": "/data/smoke.jpg", "PROD_SAM3_CHECKPOINT": " /models/sam3.pt "}
    )
    assert settings.smoke_image == Path("/data/smoke.jpg")
    assert settings.sam3_checkpoint == Path("/models/sam3.pt")


def test_env_errors_fall_back_and_are_reported() -> None:
    settings = ServiceSettings.from_env(
        {
            "PROD_STATION_ROOT": "/x",
            "PROD_SHOT_DEADLINE_S": "soon",
            "PROD_ALLOW_CPU": "maybe",
            "PROD_TRAINING_URL": "off",
        }
    )
    assert settings.shot_deadline_s == 30.0 and settings.allow_cpu is False
    assert settings.training_url is None
    assert str(settings.log_dir) == "/x/data/log"
    assert len(settings.errors) == 2


def test_a_classifier_fault_keeps_the_chosen_bundle(make_client: Any, controller: Any, station: Any) -> None:
    from inference.classifier import ClassifierLoadError

    registry = Registry(station / "models")
    first = registry.active_id()
    other = next(b for b in registry.ids() if b != first)
    registry.activate(other, reason="test", deep=False)

    original = controller.factory

    def factory(bundle: Any, settings: Any, device: str) -> Any:
        if bundle.bundle_id == other:
            raise ClassifierLoadError("weights hash does not match the bundle")
        return original(bundle, settings, device)

    controller.factory = factory  # type: ignore[method-assign]
    client = make_client(wait=False)
    service = client.app.state.service
    deadline = time.monotonic() + 15
    while service.host.load_attempts < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert service.host.loaded is None and service.host.load_attempts >= 2
    assert registry.active_id() == other
    assert not any("fallback" in str(r.get("reason")) for r in registry.history())
