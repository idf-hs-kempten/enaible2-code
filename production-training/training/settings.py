"""Service settings from the environment (PTRAIN_*), station.toml and training.toml.

See docs/CONFIGURATION.md.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from enaible2_core.station.config import StationConfig

import tomllib

logger = logging.getLogger(__name__)

SERVICE_ROOT = Path(__file__).resolve().parents[1]
STAGE_ROOT = Path("/opt/train")  # location of train/ in the image

DEFAULT_TIMEOUTS_S: dict[str, int] = {
    "preflight": 2 * 3600,
    "sprites": 2 * 3600,
    "corpus": 48 * 3600,
    "train": 72 * 3600,
    "synth_logits": 8 * 3600,
    "pool_fit": 12 * 3600,
    "evaluate": 3600,
    "bundle": 2 * 3600,
}

DEFAULT_STALL_S = 1800

# Twice the stall limit: SAM3 loading and the first epoch's data loaders are slow and quiet.
LONG_SILENCE_STAGES = frozenset({"corpus", "train"})


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = _env(name)
    try:
        return float(raw) if raw is not None else default
    except ValueError:
        logger.warning("%s=%r is not a number, using %s", name, raw, default)
        return default


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        logger.warning("%s=%r is not an integer, using %s", name, raw, default)
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    station_root: Path = Path("/station")
    config_file: Path = Path("/station/config/station.toml")
    models_dir: Path = Path("/station/models")
    captures_dir: Path = Path("/station/data/captures")
    datasets_dir: Path = Path("/station/datasets")  # see docs/DATASETS.md
    corpus_dir: Path = Path("/station/corpus")
    work_dir: Path = Path("/station/work")
    cache_dir: Path = Path("/station/cache")
    sam3_checkpoint: Path | None = None  # used when no base bundle supplies SAM3

    stage_root: Path = STAGE_ROOT  # working directory of the ML stages
    stage_interpreter: str = str(STAGE_ROOT / ".venv" / "bin" / "python")

    fake_stages: bool = False
    fake_stage_seconds: float = 0.2

    cuda_devices: str | None = None
    gpu_lock_dir: Path = Path("/station/gpu")
    gpu_lock_wait_s: float = 15 * 60.0
    min_free_disk_gb: float = 60.0
    stage_min_free_disk_gb: float = 15.0
    disk_check_s: float = 60.0

    sam3_parallel: int = 4  # SAM3 shards on one GPU, about 7 GiB each
    job_budget_s: float = 12 * 3600.0  # shown duration on an unmeasured GPU
    reference_gpu: str = "RTX 5090"  # GPU the stage defaults were measured on
    datagen_workers: int | None = 16  # about 0.85 GB RAM each
    train_overrides: tuple[str, ...] = ()
    corpus_scenes_override: tuple[int, int] | None = None  # for test runs
    corpus_keep_versions: int = 2

    keep_job_dirs: int = 5
    keep_candidates: int = 3
    timeouts_s: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_TIMEOUTS_S))
    stall_s: dict[str, float] = field(default_factory=lambda: stall_limits(DEFAULT_STALL_S))  # 0: off
    kill_grace_s: float = 20.0
    cancel_wait_s: float = 3.0
    code_commit: str = "unknown"  # train
    ptrain_commit: str = "unknown"
    core_commit: str = "unknown"

    host: str = "0.0.0.0"
    port: int = 8100

    # -- derived ----------------------------------------------------------------------

    @property
    def state_dir(self) -> Path:
        return self.work_dir / "state"

    @property
    def jobs_dir(self) -> Path:
        return self.work_dir / "jobs"

    @property
    def stage_outputs_dir(self) -> Path:
        return self.work_dir / "stage-outputs"

    @property
    def db_path(self) -> Path:
        return self.state_dir / "jobs.sqlite3"

    @property
    def runner_lock(self) -> Path:
        return self.state_dir / "runner.lock"

    @property
    def backgrounds_dir(self) -> Path:
        return self.datasets_dir / "backgrounds"

    def background_files(self) -> list[Path]:
        """Photos of the empty plate: the files the generator in `train` reads (PNG/JPEG,
        any case)."""
        directory = self.backgrounds_dir
        if not directory.is_dir():
            return []
        return sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg")
        )

    @property
    def factory_sprites_dir(self) -> Path:
        return self.datasets_dir / "factory_sprites"

    @property
    def eval_bags_dir(self) -> Path:
        return self.datasets_dir / "eval_bags"

    def stage_python(self) -> str:
        return sys.executable if self.fake_stages else self.stage_interpreter

    def timeout_for(self, stage: str) -> int:
        return int(self.timeouts_s.get(stage, 6 * 3600))

    def stall_for(self, stage: str) -> float | None:
        value = float(self.stall_s.get(stage, DEFAULT_STALL_S))
        return value if value > 0 else None

    # -- passing on to stage processes -----------------------------------------------

    ENV_KEY = "PTRAIN_SETTINGS_JSON"

    def to_json(self) -> str:
        payload = {
            name: (str(value) if isinstance(value, Path) else value) for name, value in self.__dict__.items()
        }
        return json.dumps(payload, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Settings:
        payload = json.loads(text)
        for name in ("station_root", "config_file", "models_dir", "captures_dir", "datasets_dir",
                     "corpus_dir", "work_dir", "cache_dir", "stage_root", "gpu_lock_dir",
                     "sam3_checkpoint"):  # fmt: skip
            if payload.get(name) is not None:
                payload[name] = Path(payload[name])
        payload["train_overrides"] = tuple(payload.get("train_overrides") or ())
        if payload.get("corpus_scenes_override") is not None:
            payload["corpus_scenes_override"] = tuple(payload["corpus_scenes_override"])
        return cls(**{k: v for k, v in payload.items() if k in cls.__dataclass_fields__})

    @classmethod
    def current(cls) -> Settings:
        text = os.environ.get(cls.ENV_KEY)
        return cls.from_json(text) if text else cls.from_env()

    @classmethod
    def from_env(cls) -> Settings:
        root = Path(_env("PTRAIN_STATION_ROOT", "/station") or "/station")

        def path(name: str, default: Path) -> Path:
            return Path(_env(name, str(default)) or default)

        timeouts = dict(DEFAULT_TIMEOUTS_S)
        for stage in timeouts:
            timeouts[stage] = _env_int(f"PTRAIN_TIMEOUT_{stage.upper()}_S", timeouts[stage])
        stalls = stall_limits(_env_float("PTRAIN_STALL_S", DEFAULT_STALL_S))
        for stage in stalls:
            stalls[stage] = _env_float(f"PTRAIN_STALL_{stage.upper()}_S", stalls[stage])
        stage_root = path("PTRAIN_STAGE_ROOT", STAGE_ROOT)
        workers = _env("PTRAIN_DATAGEN_WORKERS")
        sam3 = _env("PTRAIN_SAM3_CHECKPOINT")
        fake = _env_bool("PTRAIN_FAKE_STAGES")
        # Stand-in corpus versions are not readable by the real corpus update: keep them
        # apart, so switching a station back to real stages finds no fake `current`.
        corpus = root / ("corpus-fake" if fake else "corpus")
        return cls(
            station_root=root,
            config_file=path("PTRAIN_CONFIG_FILE", root / "config" / "station.toml"),
            models_dir=path("PTRAIN_MODELS_DIR", root / "models"),
            captures_dir=path("PTRAIN_CAPTURES_DIR", root / "data" / "captures"),
            datasets_dir=path("PTRAIN_DATASETS_DIR", root / "datasets"),
            corpus_dir=path("PTRAIN_CORPUS_DIR", corpus),
            work_dir=path("PTRAIN_WORK_DIR", root / "work"),
            cache_dir=path("PTRAIN_CACHE_DIR", root / "cache"),
            stage_root=stage_root,
            stage_interpreter=_env("PTRAIN_STAGE_PYTHON", str(stage_root / ".venv" / "bin" / "python")) or "",
            sam3_checkpoint=Path(sam3) if sam3 else None,
            fake_stages=fake,
            fake_stage_seconds=_env_float("PTRAIN_FAKE_STAGE_SECONDS", 0.2),
            cuda_devices=_env("PTRAIN_CUDA_DEVICES"),
            gpu_lock_dir=path("PTRAIN_GPU_LOCK_DIR", root / "gpu"),
            gpu_lock_wait_s=max(1.0, _env_float("PTRAIN_GPU_LOCK_WAIT_S", 15 * 60.0)),
            min_free_disk_gb=_env_float("PTRAIN_MIN_FREE_GB", 60.0),
            stage_min_free_disk_gb=_env_float("PTRAIN_STAGE_MIN_FREE_GB", 15.0),
            disk_check_s=_env_float("PTRAIN_DISK_CHECK_S", 60.0),
            sam3_parallel=max(1, _env_int("PTRAIN_SAM3_PARALLEL", 4)),
            job_budget_s=max(60.0, _env_float("PTRAIN_JOB_BUDGET_S", 12 * 3600.0)),
            reference_gpu=_env("PTRAIN_REFERENCE_GPU", "RTX 5090") or "RTX 5090",
            datagen_workers=(int(workers) or None) if workers else 16,
            train_overrides=tuple((_env("PTRAIN_TRAIN_OVERRIDES", "") or "").split()),
            corpus_scenes_override=_scenes(_env("PTRAIN_CORPUS_SCENES")),
            corpus_keep_versions=max(1, _env_int("PTRAIN_CORPUS_KEEP_VERSIONS", 2)),
            keep_job_dirs=max(1, _env_int("PTRAIN_KEEP_JOB_DIRS", 5)),
            keep_candidates=max(1, _env_int("PTRAIN_KEEP_CANDIDATES", 3)),
            timeouts_s=timeouts,
            stall_s=stalls,
            kill_grace_s=_env_float("PTRAIN_KILL_GRACE_S", 20.0),
            cancel_wait_s=_env_float("PTRAIN_CANCEL_WAIT_S", 3.0),
            code_commit=_env("ENAIBLE_CODE_COMMIT", "unknown") or "unknown",
            ptrain_commit=_env("PTRAIN_CODE_COMMIT", "unknown") or "unknown",
            core_commit=_env("ENAIBLE_CORE_COMMIT", "unknown") or "unknown",
            host=_env("PTRAIN_HOST", "0.0.0.0") or "0.0.0.0",
            port=_env_int("PTRAIN_PORT", 8100),
        )


def _scenes(value: str | None) -> tuple[int, int] | None:
    if not value:
        return None
    train, _, cal = value.partition(",")
    return int(train), int(cal or max(100, int(train) // 5))


def stall_limits(base: float) -> dict[str, float]:
    return {stage: base * (2 if stage in LONG_SILENCE_STAGES else 1) for stage in DEFAULT_TIMEOUTS_S}


@dataclass(frozen=True)
class TrainingConfig:
    station: StationConfig
    sam3: dict[str, Any] = field(default_factory=dict)


TRAINING_FILE = "training.toml"
TRAINING_SECTIONS = frozenset({"sam3"})


def parse_station_config(text: str, training_text: str = "") -> TrainingConfig:
    from enaible2_core.station.config import StationConfig

    station = StationConfig.from_toml(text)
    extra = tomllib.loads(training_text) if training_text else {}
    unknown = set(extra) - TRAINING_SECTIONS
    if unknown:
        raise ValueError(f"{TRAINING_FILE}: unknown sections {sorted(unknown)}")
    return TrainingConfig(station=station, sam3=dict(extra.get("sam3", {}) or {}))


def load_station_config(path: Path) -> tuple[TrainingConfig, str | None]:
    """The configuration, or the defaults plus an error message."""
    from enaible2_core.station.config import StationConfig

    training_path = path.with_name(TRAINING_FILE)
    try:
        training_text = training_path.read_text(encoding="utf-8") if training_path.is_file() else ""
        return parse_station_config(path.read_text(encoding="utf-8"), training_text), None
    except FileNotFoundError:
        return TrainingConfig(station=StationConfig()), f"{path} is missing, using the defaults"
    except Exception as error:  # invalid TOML or schema
        return TrainingConfig(station=StationConfig()), f"{path} is invalid ({error}), using the defaults"
