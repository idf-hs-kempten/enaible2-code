"""Render planned scenes from the sprite library and the background plates.

Writes `images/<stem>.jpg` and `_scene/<stem>.json` (true box, class and sprite per
instance) atomically. Every scene draws from its own seed only.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from enaible2_core.assets import SpriteLibrary

from enaible2_train.datagen.config import Diversity, GeneratorConfig
from enaible2_train.datagen.synthesize import Background, Sprite, Synthesizer

GENERATOR_VERSION = 1
"""Part of the corpus fingerprint (`corpus.station`). Raise it when the same seed with
the same sprites, backgrounds and configuration would give other pixels or boxes
(placement, compositing, encoding); the station then rebuilds its corpus. Comments and
refactoring do not count. `tests/test_datagen_version.py` pins one scene to this number."""

SCENE_DIR = "_scene"
MIN_POLYGON_POINTS = 3


def generator_config(*, class_balanced: bool = True) -> GeneratorConfig:
    """The station corpus configuration (rebuilt identically in `spawn` workers)."""
    return GeneratorConfig(diversity=Diversity(class_balanced=class_balanced))


def config_fingerprint(config: GeneratorConfig) -> str:
    """Hash over everything in the configuration that decides pixels and boxes."""
    payload = {
        name: _as_plain(getattr(config, name))
        for name in sorted(config.__dataclass_fields__)
        if name != "emission" and not (name == "diversity" and not config.diversity.active)
    }
    return (
        "sha256:"
        + hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    )


def _as_plain(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: _as_plain(getattr(value, name)) for name in sorted(value.__dataclass_fields__)
        }
    if isinstance(value, (list, tuple)):
        return [_as_plain(entry) for entry in value]
    if isinstance(value, dict):
        return {str(key): _as_plain(entry) for key, entry in sorted(value.items())}
    return value


def load_sprites(root: Path, config: GeneratorConfig) -> list[Sprite]:
    """Every listed sprite that loads; quality-check flags travel with the record."""
    records = SpriteLibrary.load(root / config.inputs.sprite_records)
    sprites = []
    for record in records.records:
        sprite = Sprite.load(root / config.inputs.sprites / record.file, record, config)
        if sprite is not None:
            sprites.append(sprite)
    return sprites


def background_files(root: Path, config: GeneratorConfig) -> list[Path]:
    """PNG and JPEG files directly in the backgrounds directory."""
    directory = root / config.inputs.backgrounds
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )


def load_backgrounds(root: Path, config: GeneratorConfig) -> list[Background]:
    """Every background image whose bright plate region can be found."""
    backgrounds = []
    for path in background_files(root, config):
        background = Background.load(path, config.contours.polygon_threshold)
        if background is not None:
            backgrounds.append(background)
    return backgrounds


@dataclass(frozen=True)
class PlannedScene:
    """One planned scene: id, file stem, seed and the `(class, sprite file)` slots in order."""

    scene_id: int
    stem: str
    seed: int
    objects: tuple[tuple[int, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "stem": self.stem,
            "seed": self.seed,
            "objects": [list(pair) for pair in self.objects],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlannedScene:
        return cls(
            scene_id=int(data["scene_id"]),
            stem=str(data["stem"]),
            seed=int(data["seed"]),
            objects=tuple((int(c), str(n)) for c, n in data["objects"]),
        )


_STATE: dict[str, Any] = {}


def _worker_init(root: Path, config: GeneratorConfig) -> None:
    _STATE.clear()
    sprites = load_sprites(root, config)
    _STATE["synthesizer"] = Synthesizer(sprites, load_backgrounds(root, config), config)
    _STATE["by_name"] = {sprite.name: sprite for sprite in sprites}


def _generate_one(task: tuple[PlannedScene, Path]) -> dict[str, Any]:
    """Render one scene and write its image and description."""
    from enaible2_train.data import atomic
    from enaible2_train.datagen.synthesize import encoder_params

    entry, out = task
    synthesizer: Synthesizer = _STATE["synthesizer"]
    by_name: dict[str, Sprite] = _STATE["by_name"]
    missing = [name for _, name in entry.objects if name not in by_name]
    if missing:
        raise KeyError(f"scene {entry.stem}: sprite not in the library: {missing[:3]}")
    scene = synthesizer.generate(
        seed=entry.seed, picks=[by_name[name] for _, name in entry.objects]
    )

    emission = synthesizer.config.emission
    file_name = f"{entry.stem}.{emission.image_format}"
    image = out / emission.images_dirname / file_name
    if image.exists():
        raise FileExistsError(f"{image} exists already; a new scene gets a new name")
    ok, encoded = cv2.imencode(
        f".{emission.image_format}", scene.image_bgr, encoder_params(emission)
    )
    if not ok:
        raise RuntimeError(f"could not encode {file_name}")
    image.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_bytes(image, encoded.tobytes())

    height, width = scene.size
    instances = []
    for record in scene.records:
        contour = record.amodal_contour
        if contour is None or len(contour) < MIN_POLYGON_POINTS:
            continue
        x0, y0, x1, y1 = record.aabb
        instances.append(
            {
                "instance_id": record.instance_id,
                "class_id": record.class_id,
                "sprite": record.sprite,
                "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                "area": float(abs(cv2.contourArea(contour))),
            }
        )
    described = {
        **entry.as_dict(),
        "file_name": file_name,
        "width": width,
        "height": height,
        "instances": instances,
    }
    target = out / SCENE_DIR / f"{entry.stem}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(target, json.dumps(described, sort_keys=True) + "\n")
    return described


def generate_plan(
    root: Path,
    out: Path,
    plan: Sequence[PlannedScene],
    *,
    base: GeneratorConfig,
    workers: int = 1,
) -> list[dict[str, Any]]:
    """Render the planned scenes, in the order of `plan`."""
    tasks = [(entry, out) for entry in plan]
    if workers <= 1 or len(tasks) < 2:
        _worker_init(root, base)
        return [_generate_one(task) for task in tasks]
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, initializer=_worker_init, initargs=(root, base)) as pool:
        return list(pool.imap(_generate_one, tasks, chunksize=8))
