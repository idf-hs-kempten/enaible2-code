"""Process settings from `PROD_*` environment variables (see docs/CONFIGURATION.md).

Parsing never raises: a malformed value falls back to its default and is reported in
`errors`, so a typo in a compose file cannot keep the service from starting.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_STATION_ROOT = Path("/station")
DEFAULT_TRAINING_URL = "http://training:8100"


@dataclass(frozen=True)
class ServiceSettings:
    station_root: Path = DEFAULT_STATION_ROOT
    config_path: Path = DEFAULT_STATION_ROOT / "config" / "station.toml"
    models_dir: Path = DEFAULT_STATION_ROOT / "models"
    captures_dir: Path = DEFAULT_STATION_ROOT / "data" / "captures"
    log_dir: Path = DEFAULT_STATION_ROOT / "data" / "log"
    cache_dir: Path = DEFAULT_STATION_ROOT / "data" / "cache"
    power_dir: Path = DEFAULT_STATION_ROOT / "power"
    """Host handshake of `POST /station/poweroff` (bind mount of a tmpfs directory)."""
    gpu_dir: Path = DEFAULT_STATION_ROOT / "gpu"
    """GPU locks shared with the training service (`training.lock`, `inference.lock`;
    ideally a tmpfs, see `app.gpu_share`)."""
    backup_dir: Path = DEFAULT_STATION_ROOT / "backup"
    """Backups of the data log made by the host (read-only); the source for restoring a
    corrupt log database at start."""
    catalog_mirror_dir: Path | None = None
    """Copies of the GUI catalog (`PUT /catalog/mirror`); defaults to
    `<data>/catalog-mirror` next to the captures (`mirror_dir`)."""
    sprites_dir: Path = DEFAULT_STATION_ROOT / "assets" / "sprites"
    """Optional factory sprites (`<class_id>/<id>.png`, `sprites.records.json` next to the
    directory), read-only: pictures of parts without teach-in captures (`GET /sprites`)."""
    smoke_image: Path | None = None
    """Image for the activation smoke test (`PROD_SMOKE_IMAGE`). Without it the newest
    capture with a detection is used, else a synthetic blank image."""
    sam3_checkpoint: Path | None = None
    """SAM3 checkpoint used to segment teach-in captures while no bundle is active
    (`PROD_SAM3_CHECKPOINT`), so a fresh station can be taught before its first model."""

    device: str = "cuda"
    allow_cpu: bool = False
    training_url: str | None = DEFAULT_TRAINING_URL
    training_timeout_s: float = 5.0
    training_slow_timeout_s: float = 30.0
    """Creating a job, cancelling it, a long log: `PROD_TRAINING_SLOW_TIMEOUT_S`."""
    log_level: str = "INFO"
    station_version: str = "dev"

    max_upload_mb: float = 30.0
    shot_deadline_s: float = 30.0
    capture_deadline_s: float = 60.0
    session_ttl_s: float = 600.0
    """An inspection untouched this long is closed as `aborted`/`expired`; every shot
    refreshes it."""
    janitor_interval_s: float = 300.0
    peer_poll_s: float = 10.0

    stall_shot_s: float = 120.0
    stall_capture_s: float = 180.0
    stall_admin_s: float = 900.0
    """Model load/swap, policy refit and activation smoke test."""
    stall_thread_s: float = 300.0
    watchdog_interval_s: float = 5.0

    sam3_compile: bool = False
    sam3_max_missing_fraction: float = 0.02
    cross_category_nms: bool = False
    classifier_batch_size: int = 32
    conf_score_enabled: bool = True
    verify_sam3_hash: bool = True

    errors: tuple[str, ...] = field(default_factory=tuple)
    """Variables that could not be parsed and fell back to their default."""

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @property
    def mirror_dir(self) -> Path:
        return self.catalog_mirror_dir or self.captures_dir.parent / "catalog-mirror"

    @property
    def boot_path(self) -> Path:
        return self.log_dir.parent / "boot.json"

    @property
    def watchdog_journal(self) -> Path:
        return self.log_dir / "watchdog.jsonl"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> ServiceSettings:
        source = os.environ if env is None else env
        errors: list[str] = []

        def text(key: str, default: str) -> str:
            value = source.get(key)
            return default if value is None or value.strip() == "" else value.strip()

        def number(key: str, default: float, *, minimum: float = 0.0) -> float:
            raw = source.get(key)
            if raw is None or raw.strip() == "":
                return default
            try:
                value = float(raw)
            except ValueError:
                errors.append(f"{key}={raw!r} is not a number; using {default}")
                return default
            if value < minimum:
                errors.append(f"{key}={raw!r} is below {minimum}; using {default}")
                return default
            return value

        def flag(key: str, default: bool) -> bool:
            raw = source.get(key)
            if raw is None or raw.strip() == "":
                return default
            lowered = raw.strip().lower()
            if lowered in ("1", "true", "yes", "on"):
                return True
            if lowered in ("0", "false", "no", "off"):
                return False
            errors.append(f"{key}={raw!r} is not a boolean; using {default}")
            return default

        def optional_path(key: str) -> Path | None:
            value = source.get(key)
            return None if value is None or value.strip() == "" else Path(value.strip())

        root = Path(text("PROD_STATION_ROOT", str(DEFAULT_STATION_ROOT)))
        training = source.get("PROD_TRAINING_URL")
        if training is None:
            training_url: str | None = DEFAULT_TRAINING_URL
        elif training.strip() in ("", "none", "off", "disabled"):
            training_url = None
        else:
            training_url = training.strip().rstrip("/")

        level = text("PROD_LOG_LEVEL", "INFO").upper()
        if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
            errors.append(f"PROD_LOG_LEVEL={level!r} is unknown; using INFO")
            level = "INFO"

        return cls(
            station_root=root,
            config_path=Path(text("PROD_CONFIG_PATH", str(root / "config" / "station.toml"))),
            models_dir=Path(text("PROD_MODELS_DIR", str(root / "models"))),
            captures_dir=Path(text("PROD_CAPTURES_DIR", str(root / "data" / "captures"))),
            log_dir=Path(text("PROD_LOG_DIR", str(root / "data" / "log"))),
            cache_dir=Path(text("PROD_CACHE_DIR", str(root / "data" / "cache"))),
            power_dir=Path(text("PROD_POWER_DIR", str(root / "power"))),
            gpu_dir=Path(text("PROD_GPU_DIR", str(root / "gpu"))),
            backup_dir=Path(text("PROD_BACKUP_DIR", str(root / "backup"))),
            catalog_mirror_dir=Path(text("PROD_CATALOG_MIRROR_DIR", str(root / "data" / "catalog-mirror"))),
            sprites_dir=Path(text("PROD_SPRITES_DIR", str(root / "assets" / "sprites"))),
            smoke_image=optional_path("PROD_SMOKE_IMAGE"),
            sam3_checkpoint=optional_path("PROD_SAM3_CHECKPOINT"),
            device=text("PROD_DEVICE", "cuda"),
            allow_cpu=flag("PROD_ALLOW_CPU", False),
            training_url=training_url,
            training_timeout_s=number("PROD_TRAINING_TIMEOUT_S", 5.0, minimum=0.1),
            training_slow_timeout_s=number("PROD_TRAINING_SLOW_TIMEOUT_S", 30.0, minimum=0.1),
            log_level=level,
            station_version=text("PROD_STATION_VERSION", "dev"),
            max_upload_mb=number("PROD_MAX_UPLOAD_MB", 30.0, minimum=0.1),
            shot_deadline_s=number("PROD_SHOT_DEADLINE_S", 30.0, minimum=1.0),
            capture_deadline_s=number("PROD_CAPTURE_DEADLINE_S", 60.0, minimum=1.0),
            session_ttl_s=number("PROD_SESSION_TTL_S", 600.0, minimum=10.0),
            janitor_interval_s=number("PROD_JANITOR_INTERVAL_S", 300.0, minimum=1.0),
            peer_poll_s=number("PROD_PEER_POLL_S", 10.0, minimum=1.0),
            stall_shot_s=number("PROD_STALL_SHOT_S", 120.0, minimum=5.0),
            stall_capture_s=number("PROD_STALL_CAPTURE_S", 180.0, minimum=5.0),
            stall_admin_s=number("PROD_STALL_ADMIN_S", 900.0, minimum=30.0),
            stall_thread_s=number("PROD_STALL_THREAD_S", 300.0, minimum=30.0),
            watchdog_interval_s=number("PROD_WATCHDOG_INTERVAL_S", 5.0, minimum=0.5),
            sam3_compile=flag("PROD_SAM3_COMPILE", False),
            sam3_max_missing_fraction=number("PROD_SAM3_MAX_MISSING_FRACTION", 0.02),
            cross_category_nms=flag("PROD_CROSS_CATEGORY_NMS", False),
            classifier_batch_size=int(number("PROD_CLASSIFIER_BATCH_SIZE", 32, minimum=1)),
            conf_score_enabled=flag("PROD_CONF_SCORE_ENABLED", True),
            verify_sam3_hash=flag("PROD_VERIFY_SAM3_HASH", True),
            errors=tuple(errors),
        )
