"""`station.toml`: the station-wide settings, validated in one place.

Stored on the workstation, served by production-inference and cached by the GUI. Hardware
wiring lives in the GUI's own configuration.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import tomli
from pydantic import BaseModel, ConfigDict, Field, model_validator

from enaible2_core.bag.policy import PoolSettings

CONFIG_SCHEMA_VERSION = 1

NONE = "none"
"""How `None` is written in station.toml; TOML has no null. A key left out means its default."""


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class InspectionSettings(_Section):
    """How one bag is photographed: still, then `shake_cycles` times shake (with
    `images_during_shake` frames), settle and still.
    """

    shake_cycles: int = Field(default=2, ge=0, le=10)
    images_during_shake: int = Field(default=4, ge=0, le=10)
    auto_trigger: bool = True
    """Start when a bag is detected on the plate (brightness drop)."""
    trigger_delay_s: float = Field(default=2.0, ge=0.0, le=30.0)
    """Wait after detection so no hand is in the picture."""
    result_hold_s: float = Field(default=0.0, ge=0.0, le=600.0)
    """0 keeps the result until the bag is taken off the plate."""

    @property
    def max_shots(self) -> int:
        return 1 + self.shake_cycles * (self.images_during_shake + 1)


class TeachSettings(_Section):
    """How a new part is captured for training."""

    exemplars: int = Field(default=3, ge=1, le=20)
    """Different physical parts of the new class the operator must provide."""
    placements: int = Field(default=2, ge=1, le=10)
    """How often each exemplar's bag is placed: 1 + re-placements (turn the bag over)."""
    shake_cycles: int = Field(default=2, ge=0, le=10)
    images_during_shake: int = Field(default=2, ge=0, le=10)

    @property
    def images_per_placement(self) -> int:
        return 1 + self.shake_cycles * (self.images_during_shake + 1)

    @property
    def images_total(self) -> int:
        return self.exemplars * self.placements * self.images_per_placement


class ShakerSettings(_Section):
    """Shaker timings."""

    duration_s: float = Field(default=0.5, gt=0.0, le=5.0)
    capture_window_s: float = Field(default=4.0, gt=0.0, le=20.0)
    """Frames during shaking are spread evenly over this window from shake start (shaking plus ringing out)."""
    settle_s: float = Field(default=5.0, ge=0.0, le=30.0)
    """From shake end to the still."""


class CameraSettings(_Section):
    exposure_us: float = Field(default=700.0, gt=0.0)
    gain: float = Field(default=0.0, ge=0.0)
    fps: float = Field(default=30.0, gt=0.0)
    grab_timeout_ms: int = Field(default=1000, ge=50)
    jpg_quality: int = Field(default=95, ge=50, le=100)


class LogSettings(_Section):
    """Disk budget of the data log. When space runs out the oldest images go first, then old values."""

    quota_gb: float = Field(default=1000.0, gt=0.0)
    """Images beyond this are deleted oldest-OK-first."""
    ok_image_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    """Share of accepted inspections whose images are kept. NOK and faults: always."""
    db_quota_gb: float = Field(default=20.0, gt=0.0)
    """The inspection database beyond this loses its oldest inspections."""
    keep_inspections: int = Field(default=5000, ge=0)
    """The newest inspections are never deleted to make room."""
    min_free_gb: float = Field(default=20.0, ge=0.0)
    """Below this no image is written, and old data is deleted until `target_free_gb`."""
    target_free_gb: float = Field(default=40.0, ge=0.0)
    """Deleting for space stops once this much is free again."""
    critical_free_gb: float = Field(default=5.0, ge=0.0)
    """Below this the station reports critical storage; values are still written."""

    # Inconsistent levels (say `min_free_gb = 50` with the default `target_free_gb`) are
    # reconciled through these properties rather than rejected.

    @property
    def target_gb(self) -> float:
        return max(self.target_free_gb, self.min_free_gb)

    @property
    def critical_gb(self) -> float:
        return min(self.critical_free_gb, self.min_free_gb)


class TrainingSettings(_Section):
    keep_bundles: int = Field(default=10, ge=2)
    warn_class_drop: float = Field(default=0.05, ge=0.0, le=1.0)
    """Class report: a known class whose recall falls by more than this against the base
    bundle is listed as degraded. A warning for the operator, not a gate."""
    epochs: int = Field(default=8, ge=1, le=200)
    """Epochs of a full retrain from ImageNet weights, used when the registry has no
    factory bundle to continue from."""
    anchor_epochs: int = Field(default=5, ge=1, le=200)
    """Epochs of anchor training: continuing from the registry's factory bundle on the whole
    corpus. A key of its own because the two procedures need different lengths."""
    ema_decay: float | None = Field(default=0.999, gt=0.0, lt=1.0)
    """Training keeps an exponential moving average of the weights and ships it;
    it varies less from job to job. `None` ships the raw weights (`"none"` in station.toml)."""


class CorpusSettings(_Section):
    """The persistent synthetic corpus that every training job updates."""

    train_scenes_start: int = Field(default=50_000, ge=1000)
    """Training scenes at the class count of the factory model."""
    train_scenes_max: int = Field(default=70_000, ge=1000)
    """Upper bound; below it, training scenes grow with the class count (same target per
    class)."""
    cal_scenes: int = Field(default=10_000, ge=1000)
    """Fixed calibration corpus; each scene is one bag for the evidence-pool fit."""
    recency_half_life: float = Field(default=2.0, gt=0.0)
    """Half-life of the recency weighting, in teach-in rounds: a round two older counts
    half."""
    recency_floor: float = Field(default=0.3, ge=0.0, le=1.0)
    """Share spread evenly over all rounds of a class, so old variants remain."""
    plan_margin: float = Field(default=0.05, ge=0.0, le=1.0)
    """Margin on the planned scenes so SAM3 preferably runs in one batch."""
    rerun_min_deficit: float = Field(default=0.02, ge=0.0, le=1.0)
    """A second SAM3 pass only from this deficit per class and round ..."""
    rerun_min_scenes: int = Field(default=1000, ge=0)
    """... and from this many scenes; otherwise the next job evens it out."""
    sam3_budget_scenes: int = Field(default=10_000, ge=0)
    """Scenes per job for rebalancing the remaining classes (new classes and rounds
    always get their full demand, as in a rebuild)."""
    rebuild_share: float = Field(default=0.8, gt=0.0, le=1.0)
    """From this share of new scenes on, the corpus is rebuilt from scratch."""

    @model_validator(mode="after")
    def _ordered(self) -> CorpusSettings:
        if self.train_scenes_max < self.train_scenes_start:
            raise ValueError("train_scenes_max must be at least train_scenes_start")
        return self

    def train_scenes(self, classes: int, base_classes: int) -> int:
        """Training scene count: grows with the class count up to `train_scenes_max`."""
        grown = round(self.train_scenes_start * classes / max(1, base_classes))
        return int(min(self.train_scenes_max, max(self.train_scenes_start, grown)))


class StationConfig(_Section):
    schema_version: int = CONFIG_SCHEMA_VERSION
    pool: PoolSettings = PoolSettings()
    inspection: InspectionSettings = InspectionSettings()
    teach: TeachSettings = TeachSettings()
    shaker: ShakerSettings = ShakerSettings()
    camera: CameraSettings = CameraSettings()
    log: LogSettings = LogSettings()
    training: TrainingSettings = TrainingSettings()
    corpus: CorpusSettings = CorpusSettings()

    @model_validator(mode="before")
    @classmethod
    def _read_none(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        return {
            name: {k: None if v == NONE else v for k, v in section.items()}
            if isinstance(section, dict)
            else section
            for name, section in data.items()
        }

    def config_hash(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return "sha256:" + hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_toml(cls, text: str) -> StationConfig:
        data = tomli.loads(text)
        version = int(data.get("schema_version", CONFIG_SCHEMA_VERSION))
        if version > CONFIG_SCHEMA_VERSION:
            raise ValueError(f"station.toml schema {version} is newer than this code")
        return cls.model_validate(data)

    @classmethod
    def load(cls, path: str | Path) -> StationConfig:
        return cls.from_toml(Path(path).read_text(encoding="utf-8"))

    def to_toml(self) -> str:
        data = self.model_dump(mode="json")
        for name, section in data.items():
            if isinstance(section, dict):
                data[name] = {k: NONE if v is None else v for k, v in section.items()}
        return dump_toml(data)

    def save(self, path: str | Path) -> Path:
        from enaible2_core.bundle.io import atomic_write_text

        return atomic_write_text(Path(path), HEADER + self.to_toml())


HEADER = (
    "# enaible2 inspection station: station configuration.\n"
    "# Changed only by a technician, through the API (PUT /config) or in this file;\n"
    "# restart inference afterwards. Invalid values are rejected on load and the last\n"
    "# valid configuration stays active.\n\n"
)


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"cannot write {type(value).__name__} to TOML")


def dump_toml(data: dict[str, Any]) -> str:
    """A minimal TOML writer for flat sections, enough for this schema."""
    lines = [f"{k} = {_scalar(v)}" for k, v in data.items() if not isinstance(v, dict)]
    for section, values in data.items():
        if isinstance(values, dict):
            lines.append("")
            lines.append(f"[{section}]")
            for key, value in values.items():
                if isinstance(value, dict):
                    raise TypeError("nested sections are not part of station.toml")
                lines.append(f"{key} = {_scalar(value)}")
    return "\n".join(lines) + "\n"
