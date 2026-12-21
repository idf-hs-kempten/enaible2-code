from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from enaible2_core.station import Backoff, StationConfig, retry
from enaible2_core.station.api import BomLine, InspectionCreate


def test_toml_round_trip() -> None:
    config = StationConfig()
    assert StationConfig.from_toml(config.to_toml()) == config


@pytest.mark.parametrize(
    "changes",
    [
        {"training": {"ema_decay": None}},
        {"pool": {"accept_at": None, "final_at": None}},
        {"pool": {"accept_at": 0.95, "final_at": None}},
    ],
)
def test_an_empty_setting_survives_the_file(changes: dict[str, dict[str, float | None]]) -> None:
    """Left out of the file, it would come back as its default after a restart."""
    config = StationConfig.model_validate(changes)
    again = StationConfig.from_toml(config.to_toml())
    assert again == config and again.config_hash() == config.config_hash()
    assert again != StationConfig()


def test_none_is_refused_where_a_value_is_required() -> None:
    assert StationConfig.from_toml('[training]\nema_decay = "none"\n').training.ema_decay is None
    with pytest.raises(ValidationError):
        StationConfig.from_toml('[training]\nepochs = "none"\n')


def test_partial_file_takes_defaults() -> None:
    config = StationConfig.from_toml("[inspection]\nshake_cycles = 3\nimages_during_shake = 2\n")
    assert config.inspection.max_shots == 1 + 3 * 3
    assert config.pool.w_out == pytest.approx(1 / 100)
    assert (config.pool.accept_at, config.pool.final_at) == (0.9, 0.55)


def test_unknown_keys_are_refused() -> None:
    with pytest.raises(ValidationError):
        StationConfig.from_toml("[pool]\nw_outt = 0.1\n")


def test_the_corpus_grows_with_the_classes_up_to_its_cap() -> None:
    corpus = StationConfig().corpus
    assert (corpus.train_scenes_start, corpus.train_scenes_max, corpus.cal_scenes) == (
        50_000,
        70_000,
        10_000,
    )
    assert corpus.train_scenes(71, 71) == 50_000
    assert corpus.train_scenes(85, 71) == round(50_000 * 85 / 71)
    assert corpus.train_scenes(120, 71) == 70_000
    with pytest.raises(ValidationError):
        StationConfig.from_toml("[corpus]\ntrain_scenes_start = 60000\ntrain_scenes_max = 50000\n")
    roundtrip = StationConfig.from_toml(StationConfig().to_toml())
    assert roundtrip.corpus == corpus and roundtrip.training.ema_decay == 0.999


def test_anchor_training_has_its_own_epochs() -> None:
    config = StationConfig.from_toml("[training]\nepochs = 8\nema_decay = 0.999\n")
    assert config.training.anchor_epochs == 5 and config.training.epochs == 8
    assert StationConfig.from_toml("[training]\nanchor_epochs = 8\n").training.anchor_epochs == 8


def test_job_state_warnings_are_optional() -> None:
    from enaible2_core.station.api import JobState

    assert JobState(job_id="a", status="succeeded").warnings == []
    state = JobState.model_validate(
        {"job_id": "a", "status": "succeeded", "warnings": ["edge close"]}
    )
    assert state.warnings == ["edge close"]


def test_teach_image_budget() -> None:
    config = StationConfig.from_toml(
        "[teach]\nexemplars = 3\nplacements = 2\nshake_cycles = 2\nimages_during_shake = 2\n"
    )
    assert config.teach.images_per_placement == 7
    assert config.teach.images_total == 42


def test_bom_with_a_class_twice_is_refused() -> None:
    with pytest.raises(ValidationError):
        InspectionCreate(
            inspection_id="12345678",
            bag_id="P1",
            bom=[BomLine(class_id=1, qty=1), BomLine(class_id=1, qty=2)],
        )


def test_retry_until_success() -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 4:
            raise ConnectionError("down")
        return "ok"

    result = retry(
        flaky,
        retry_on=(ConnectionError,),
        deadline_s=None,
        backoff=Backoff(initial_s=1, factor=2, max_s=3, jitter=0),
        sleep=sleeps.append,
    )
    assert result == "ok" and sleeps == [1, 2, 3]


def test_retry_gives_up_at_the_deadline() -> None:
    now = {"t": 0.0}

    def sleep(s: float) -> None:
        now["t"] += s

    def down() -> None:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        retry(
            down,
            retry_on=(ConnectionError,),
            deadline_s=5.0,
            backoff=Backoff(initial_s=1, factor=2, max_s=10, jitter=0),
            sleep=sleep,
            clock=lambda: now["t"],
        )
    assert now["t"] <= 5.0


def test_non_retryable_errors_escape_at_once() -> None:
    def bad() -> None:
        raise KeyError("x")

    with pytest.raises(KeyError):
        retry(bad, retry_on=(ConnectionError,), deadline_s=None, sleep=lambda s: None)


def test_catalog_mirror_and_captures_export_are_optional_for_old_clients() -> None:
    from enaible2_core.station.api import CapturesExportManifest, CatalogMirrorOut

    mirror = CatalogMirrorOut.model_validate({"seq": 3, "bytes": 10, "sha256": "ab", "extra": 1})
    assert mirror.unchanged is False and mirror.client_seq is None
    manifest = CapturesExportManifest.model_validate({"captures": 0})
    assert manifest.files == [] and manifest.kind == "captures"


def test_saved_station_toml_names_the_technician_not_the_gui(tmp_path: Path) -> None:
    path = StationConfig().save(tmp_path / "station.toml")
    head = path.read_text(encoding="utf-8").split("\n\n", 1)[0]
    assert "technician" in head and "GUI" not in head
    assert StationConfig.load(path) == StationConfig()
