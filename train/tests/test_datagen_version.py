from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from enaible2_train.datagen import run
from enaible2_train.datagen.run import PlannedScene
from tests.conftest import _background, _screw_sprite

PINNED = {
    1: "9ca29594eadcf0a11f77a3a37d6de7836b2e3aa1015c81242142cb76cc788202",
}
"""Per generator version: sha256 over the image bytes and the instances of `_pinned()`."""


@pytest.fixture(autouse=True)
def _library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        run, "load_sprites", lambda root, config: [_screw_sprite(3), _screw_sprite(12, length=40)]
    )
    monkeypatch.setattr(run, "load_backgrounds", lambda root, config: [_background()])


def _pinned() -> PlannedScene:
    return PlannedScene(
        scene_id=41,
        stem="c000000041",
        seed=4711,
        objects=((12, "12/x.png"), (3, "3/x.png"), (12, "12/x.png"), (3, "3/x.png")),
    )


def _digest(tmp_path: Path, entry: PlannedScene) -> str:
    described = run.generate_plan(tmp_path, tmp_path, [entry], base=run.generator_config())[0]
    image = (tmp_path / "images" / described["file_name"]).read_bytes()
    payload = json.dumps(described["instances"], sort_keys=True).encode()
    return hashlib.sha256(image + b"\0" + payload).hexdigest()


def test_the_pinned_scene_belongs_to_the_generator_version(tmp_path: Path) -> None:
    assert run.GENERATOR_VERSION in PINNED, "new generator version: record the scene here"
    assert _digest(tmp_path, _pinned()) == PINNED[run.GENERATOR_VERSION], (
        "the rendering changed: raise GENERATOR_VERSION and record the new value"
    )


def test_fixed_objects_are_the_only_sprites_and_keep_their_order(tmp_path: Path) -> None:
    described = run.generate_plan(tmp_path, tmp_path, [_pinned()], base=run.generator_config())[0]
    names = [i["sprite"] for i in described["instances"]]
    planned = [name for _, name in _pinned().objects]
    # A slot can fail as in the free draw; what lands is a subsequence of the plan.
    remaining = iter(planned)
    assert all(any(name == p for p in remaining) for name in names)
    assert len(names) >= 1 and set(names) <= set(planned)


def test_an_unknown_sprite_is_refused(tmp_path: Path) -> None:
    entry = PlannedScene(scene_id=2, stem="c2", seed=2, objects=((3, "3/missing.png"),))
    with pytest.raises(KeyError, match="not in the library"):
        run.generate_plan(tmp_path, tmp_path, [entry], base=run.generator_config())


def test_objects_survive_the_json_form() -> None:
    entry = _pinned()
    assert PlannedScene.from_dict(json.loads(json.dumps(entry.as_dict()))) == entry
