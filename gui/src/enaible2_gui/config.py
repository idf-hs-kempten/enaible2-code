"""Local configuration of the GUI: server URL, GPIO pins, camera, kiosk and directories.

Sources, highest priority first: keyword arguments, `BPS_*` environment variables
(nested with `__`), `.env`, the TOML file in `BPS_CONFIG_FILE`, the bundled
application.toml, the defaults below. Station-wide settings live in `StationConfig` on
the workstation.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Literal

import tomli
from enaible2_core.station.config import StationConfig
from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from .backend.catalog_data import DEFAULT_DATA_DIR
from .hardware.trigger import BAG_RANGE, HAND_RANGE

log = logging.getLogger(__name__)

VirtualKeyboardMode = Literal["auto", "always", "never"]

DEFAULT_CONFIG_FILE = "/etc/enaible2/gui.toml"
APPLICATION_CONFIG_FILE = Path(__file__).parent / "data" / "application.toml"


def default_state_dir() -> Path:
    """``$XDG_STATE_HOME/enaible2-gui`` (``~/.local/state/enaible2-gui``)."""
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "enaible2-gui"


class ServerSettings(BaseModel):
    """How the GUI reaches production-inference on the workstation."""

    url: str = "http://localhost:8000"
    connect_timeout_s: float = Field(default=3.0, gt=0)
    read_timeout_s: float = Field(default=10.0, gt=0)
    """Default read timeout for small calls (health, catalog, config, lists)."""
    shot_timeout_s: float = Field(default=10.0, gt=0)
    """Read timeout of one ``PUT …/shots/{i}`` (SAM3 + classifier on the workstation)."""
    shot_deadline_s: float = Field(default=20.0, gt=0)
    """Total time one shot may take incl. re-sends before the inspection is a fault."""
    capture_timeout_s: float = Field(default=60.0, gt=0)
    health_interval_s: float = Field(default=1.0, gt=0)
    """Health poll, online and offline alike (no back-off)."""
    startup_grace_s: float = Field(default=180.0, ge=0)
    """After boot the GUI shows "Starting up ..." instead of a fault for this long."""
    offline_after_failures: int = Field(default=3, ge=1)
    """Consecutive failed health polls before the connection counts as lost."""
    fault_hold_s: float = Field(default=10.0, ge=0)
    """How long a fault caused by one inspection stays on screen at least."""


class CameraLocalSettings(BaseModel):
    backend: Literal["auto", "pyspin", "bridge", "dummy"] = "auto"
    """``auto``: PySpin in-process, else (JetPack 5) the python3.8 bridge, else a fault
    on the Jetson / the dummy elsewhere. ``bridge`` forces the bridge process."""
    serial: str = ""
    """Serial number of the FLIR camera; empty takes the first one found."""
    dummy_image_dir: str = ""
    """Images the dummy camera shows as a "bag". Empty: production-inference's
    ``data/real_bag_images`` next to this repo if present, else synthetic frames."""
    max_grab_failures: int = Field(default=10, ge=1)
    frame_timeout_s: float = Field(default=5.0, gt=0)
    """Camera watchdog: no new frame for this long → camera fault and reconnect."""
    open_timeout_s: float = Field(default=30.0, gt=0)
    """Opening/closing may take this long before the driver counts as hung."""
    pixel_format: str = "BayerRG8"
    bridge_python: str = "/usr/bin/python3.8"
    """Interpreter of the camera bridge (JetPack 5: the only one FLIR ships PySpin for)."""
    bridge_site_dir: str = ""
    """Unpacked cp38 PySpin + numpy for the bridge. Empty: ``<prefix>/pyspin38`` next to the venv."""


class GpioSettings(BaseModel):
    """Output wiring (BOARD pin numbering)."""

    backend: Literal["auto", "jetson", "mock"] = "auto"
    shaker_pin: int = 23
    red_pin: int = 31
    orange_pin: int = 40
    green_pin: int = 32
    active_low: bool = True
    shaker_guard_s: float = Field(default=0.5, ge=0.0, le=5.0)
    """Hardware watchdog: the shaker is forced off after ``shaker.duration_s`` + this."""


class TriggerSettings(BaseModel):
    """Default trigger thresholds; values set in the GUI are stored in trigger.json and win."""

    poll_interval_s: float = Field(default=0.1, gt=0)
    stale_frame_s: float = Field(default=2.0, gt=0)
    bag_pct: float = Field(default=0.5, ge=BAG_RANGE[0], le=BAG_RANGE[1])
    """Bag on the plate above this share of dark pixels; removed below half of it."""
    hand_pct: float = Field(default=50.0, ge=HAND_RANGE[0], le=HAND_RANGE[1])
    """Hand in view above this share: no start before, abort during an inspection."""
    still_delta_pct: float = Field(default=1.0, gt=0)
    """Still: the dark pixel ratio changes by less than this (percentage points) per measurement."""
    start_count: int = Field(default=5, ge=1)
    """Consecutive "hand gone and still" measurements before the start."""
    abort_count: int = Field(default=3, ge=1)
    """Consecutive "hand in view" measurements during an inspection before the abort."""
    empty_count: int = Field(default=3, ge=1)
    """Consecutive measurements below the off threshold before the bag counts as removed."""

    @model_validator(mode="after")
    def _hand_above_bag(self) -> TriggerSettings:
        if self.hand_pct <= self.bag_pct:
            raise ValueError("hand_pct must be greater than bag_pct")

        return self


class PowerSettings(BaseModel):
    """Switching the workstation off and on together with the Jetson."""

    shutdown_workstation: bool = True
    """"Shut down" powers the workstation off too (``POST /station/poweroff``)."""
    wake_on_lan: bool = True
    """Send a Wake-on-LAN packet while the workstation does not answer."""
    mac: str = ""
    """MAC address of the workstation. Empty: learned from the ARP cache once it has
    answered, kept in ``<state_dir>/workstation_mac.txt``."""
    broadcast: str = ""
    """Target of the packet. Empty: broadcast address of the Jetson interface in the
    workstation's network, plus ``255.255.255.255``."""
    wake_interval_s: float = Field(default=1.0, ge=1.0)
    """Repeat while the workstation stays unreachable; one packet per health poll."""


class BackupSettings(BaseModel):
    """Catalog mirror on the workstation (``core.catalog_mirror``)."""

    mirror: bool = True
    """Mirror the catalog to the workstation after changes and periodically, and restore a
    corrupt catalog from there. ``false``: neither (a corrupt catalog is only rebuilt)."""
    mirror_debounce_s: float = Field(default=30.0, ge=0)
    """Upload this long after the last change."""
    mirror_interval_s: float = Field(default=6 * 3600.0, gt=0)
    """Also once after start and then at this interval (uptime, not wall clock)."""


class AppConfig(BaseSettings):
    """Runtime configuration of the station UI."""

    model_config = SettingsConfigDict(
        env_prefix="BPS_",
        env_file=".env",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Window / kiosk -----------------------------------------------------------------
    fullscreen: bool = False
    screen_width: int = 1366
    screen_height: int = 768
    virtual_keyboard: VirtualKeyboardMode = "auto"

    # Backend ------------------------------------------------------------------------
    backend: Literal["remote", "fake"] = "remote"
    """``remote``: production-inference at ``server.url``. ``fake``: an in-process fake
    server (development and smoke tests without a workstation)."""
    server: ServerSettings = ServerSettings()
    station_config_file: str = ""
    """Optional separate station TOML for the fake backend; default: [station] in application.toml."""
    station: StationConfig = StationConfig()

    # Hardware -----------------------------------------------------------------------
    camera: CameraLocalSettings = CameraLocalSettings()
    gpio: GpioSettings = GpioSettings()
    trigger: TriggerSettings = TriggerSettings()
    power: PowerSettings = PowerSettings()
    backup: BackupSettings = BackupSettings()

    # Files --------------------------------------------------------------------------
    state_dir: str = ""
    """Logs, caches, password and the catalog DB. Empty: ``~/.local/state/enaible2-gui``."""
    db_path: str = ""
    """SQLite catalog. Empty: ``<state_dir>/catalog.db``."""
    data_dir: str = str(DEFAULT_DATA_DIR)
    """Directory with parts_master.json and packages_bom.json (package data by default)."""
    log_level: str = "INFO"

    # Access -------------------------------------------------------------------------
    settings_password: str = "0000"
    """Initial plain password; only used once, to seed the hashed password store. Change it on first start."""

    # Developer aids -----------------------------------------------------------------
    smoke: bool = False
    """Load the QML, report errors and quit (CI/offscreen check)."""
    start_page: str = "pages/HomePage.qml"

    @model_validator(mode="after")
    def _default_data_dir(self) -> AppConfig:
        if not self.data_dir:
            self.data_dir = str(DEFAULT_DATA_DIR)
        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        path = os.environ.get("BPS_CONFIG_FILE", DEFAULT_CONFIG_FILE)
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings, dotenv_settings]
        if path and Path(path).is_file():
            sources.append(TomlConfigSettingsSource(settings_cls, toml_file=path))
        elif path and "BPS_CONFIG_FILE" in os.environ:
            raise FileNotFoundError(f"Configuration file missing: {path}")
        sources.append(TomlConfigSettingsSource(settings_cls, toml_file=APPLICATION_CONFIG_FILE))
        return tuple(sources)

    @property
    def state_path(self) -> Path:
        return Path(self.state_dir).expanduser() if self.state_dir else default_state_dir()

    @property
    def db_file(self) -> Path:
        return Path(self.db_path).expanduser() if self.db_path else self.state_path / "catalog.db"

    @property
    def log_dir(self) -> Path:
        return self.state_path / "logs"

    @property
    def cache_dir(self) -> Path:
        return self.state_path / "cache"

    def describe(self) -> dict[str, Any]:
        """For the startup log line (no password)."""
        return self.model_dump(exclude={"settings_password"})


_fallback_lock = threading.Lock()
_fallback: dict[str, Any] = {"data": None, "env": True}


class _FallbackConfig(AppConfig):
    """``AppConfig`` with the station file replaced by already parsed, cleaned data."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        sources: list[PydanticBaseSettingsSource] = [init_settings]
        if _fallback["env"]:
            sources += [env_settings, dotenv_settings]
        if _fallback["data"] is not None:
            sources.append(InitSettingsSource(settings_cls, init_kwargs=_fallback["data"]))
        sources.append(TomlConfigSettingsSource(settings_cls, toml_file=APPLICATION_CONFIG_FILE))
        return tuple(sources)


def _build(data: dict[str, Any] | None, *, env: bool = True) -> AppConfig:
    with _fallback_lock:
        _fallback["data"], _fallback["env"] = data, env
        try:
            return _FallbackConfig()
        finally:
            _fallback["data"], _fallback["env"] = None, True


def _drop(data: dict[str, Any], loc: tuple[Any, ...]) -> str:
    """Remove the deepest key of ``loc`` that exists in ``data``; its dotted name or ``""``."""
    node: Any = data
    path: list[str] = []
    for key in loc:
        if not isinstance(node, dict) or key not in node:
            break
        path.append(str(key))
        if not isinstance(node[key], dict) or len(path) == len(loc):
            del node[key]
            return ".".join(path)
        node = node[key]
    return ""


def load_app_config() -> tuple[AppConfig, list[str]]:
    """Load the configuration and the warnings to show; never raises for a bad gui.toml.

    Invalid entries fall back to their defaults. Plain `AppConfig()` still raises.
    """
    try:
        return AppConfig(), []
    except Exception as exc:
        first = exc
    path = os.environ.get("BPS_CONFIG_FILE", DEFAULT_CONFIG_FILE)
    log.error("Configuration invalid: %s", first)
    warnings: list[str] = []
    data: dict[str, Any] | None = None
    if path and Path(path).is_file():
        try:
            data = tomli.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            warnings.append(f"{path} is not readable ({exc}); using built-in defaults.")
    elif path:
        warnings.append(f"{path} is missing; using built-in defaults.")
    for _ in range(50):
        try:
            config = _build(data)
        except ValidationError as exc:
            dropped = [
                name for err in exc.errors() if data is not None and (name := _drop(data, tuple(err["loc"])))
            ]
            if not dropped:
                break
            warnings.append(f"Invalid in {path}: {', '.join(dropped)} - using the built-in default.")
            continue
        except Exception:
            break
        for text in warnings:
            log.error("%s", text)
        return config, warnings
    warnings.append(f"Configuration invalid ({first}); using built-in defaults only.")

    for text in warnings:
        log.error("%s", text)
    return _build(None, env=False), warnings
