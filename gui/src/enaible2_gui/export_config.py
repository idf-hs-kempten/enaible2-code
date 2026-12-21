"""Export one developer TOML into the two machines' runtime configurations."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import tomli
from enaible2_core.station.config import StationConfig, dump_toml
from pydantic import ConfigDict, create_model

from .config import APPLICATION_CONFIG_FILE, AppConfig

# The generated gui.toml is the station's (kiosk); application.toml stays the developer
# file, whose runs are windowed (``just run``). The initial password stays as in the
# source ("0000", hashed on first start); change it under Settings → System → Access.
STATION_OVERRIDES = {"fullscreen": True}


def export_config(source: Path, output_dir: Path) -> tuple[Path, Path]:
    data = tomli.loads(source.read_text(encoding="utf-8"))
    station = StationConfig.model_validate(data.pop("station"))
    # Validate independently of this computer's BPS_* and .env overrides.
    fields: dict[str, Any] = {
        name: (field.annotation, field)
        for name, field in AppConfig.model_fields.items()
        if name not in {"station", "station_config_file"}
    }
    local_model = create_model("LocalExportConfig", __config__=ConfigDict(extra="forbid"), **fields)
    local = local_model.model_validate(data)
    local_data = local.model_dump(mode="json")
    local_data.update(STATION_OVERRIDES)
    gui_text = dump_toml(local_data)
    station_text = station.to_toml()
    output_dir.mkdir(parents=True, exist_ok=True)
    gui_path, station_path = output_dir / "gui.toml", output_dir / "station.toml"
    header = "# Generated from application.toml; edit the source and export again.\n"
    gui_path.write_text(header + gui_text, encoding="utf-8")
    station_path.write_text(header + station_text, encoding="utf-8")
    return gui_path, station_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=APPLICATION_CONFIG_FILE)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for path in export_config(args.source, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
