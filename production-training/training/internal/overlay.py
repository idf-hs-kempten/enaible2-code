"""The job's asset tree for train (--root), built from symlinks. See docs/ARCHITECTURE.md."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from enaible2_core.bundle.io import atomic_write_text
from training.commands import EVAL_PART, eval_split
from training.settings import Settings
from training.spec import JobSpec, Layout

FACTORY = "factory"
STATION = "station"


def _link(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def station_records(layout: Layout, class_ids: tuple[int, ...]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for class_id in class_ids:
        path = layout.sprites_dir / str(class_id) / "records.json"
        if not path.is_file():
            continue
        for record in json.loads(path.read_text(encoding="utf-8")):
            entry = dict(record)
            entry["file"] = f"{STATION}/{class_id}/{Path(str(entry['file'])).name}"
            records.append(entry)
    return records


def factory_records(directory: Path) -> list[dict[str, Any]]:
    path = directory / "records.json"
    if not path.is_file():
        return []
    records = []
    for record in json.loads(path.read_text(encoding="utf-8")):
        entry = dict(record)
        entry["file"] = f"{FACTORY}/{entry['file']}"
        entry["round"] = 0
        records.append(entry)
    return records


def eval_split_payload(instances: Path) -> dict[str, Any]:
    captures = sorted(
        {
            str(json.loads(line)["capture_id"])
            for line in instances.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    )
    assignment = dict.fromkeys(captures, EVAL_PART)
    digest = hashlib.sha256(json.dumps(assignment, sort_keys=True).encode()).hexdigest()
    return {
        "name": "eval-bags",
        "grouping_key": "capture_id",
        "assignment": assignment,
        "split_hash": f"sha256:{digest}",
    }


def build(spec: JobSpec, layout: Layout, settings: Settings) -> tuple[Path, int, int]:
    """Returns the datasets root and the number of factory and station sprites."""
    if layout.root.exists():
        shutil.rmtree(layout.root)
    root = layout.overlay_datasets
    assets = root / "assets"
    assets.mkdir(parents=True)
    _link(settings.backgrounds_dir, assets / "backgrounds")
    factory: list[dict[str, Any]] = []
    if spec.factory_sprites:
        source = Path(spec.factory_sprites)
        _link(source, assets / "sprites" / FACTORY)
        factory = factory_records(source)
    _link(layout.sprites_dir, assets / "sprites" / STATION)
    station = station_records(layout, spec.new_class_ids)
    atomic_write_text(assets / "sprites.records.json", json.dumps([*factory, *station], indent=1) + "\n")
    instances = Path(spec.eval_bags) / "instances.jsonl" if spec.eval_bags else None
    if instances is not None and instances.is_file():
        split = eval_split(layout)
        split.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(split, json.dumps(eval_split_payload(instances), indent=1) + "\n")
    return root, len(factory), len(station)


def run(spec: JobSpec, layout: Layout, settings: Settings) -> int:
    root, factory, station = build(spec, layout, settings)
    print(f"asset tree {root}: {factory} factory sprites, {station} station sprites", flush=True)
    if not factory and not station:
        print("ERROR: no sprites at all", flush=True)
        return 1
    return 0
