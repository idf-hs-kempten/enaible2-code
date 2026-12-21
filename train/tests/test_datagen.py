from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from enaible2_train.datagen import run
from enaible2_train.datagen.config import Diversity, GeneratorConfig, Placement
from enaible2_train.datagen.run import PlannedScene
from enaible2_train.datagen.synthesize import Background, Sprite, Synthesizer
from tests.conftest import _background, _screw_sprite


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        run, "load_sprites", lambda root, config: [_screw_sprite(3), _screw_sprite(12)]
    )
    monkeypatch.setattr(run, "load_backgrounds", lambda root, config: [_background()])


def _plan() -> list[PlannedScene]:
    return [
        PlannedScene(scene_id=7, stem="c000000007", seed=1234, objects=((12, "12/x.png"),) * 3),
        PlannedScene(
            scene_id=8, stem="c000000008", seed=99, objects=((3, "3/x.png"), (12, "12/x.png"))
        ),
    ]


@pytest.mark.usefixtures("library")
class TestThePlan:
    def test_each_planned_scene_writes_an_image_and_its_description(self, tmp_path: Path) -> None:
        described = run.generate_plan(tmp_path, tmp_path, _plan(), base=GeneratorConfig())

        assert [d["stem"] for d in described] == ["c000000007", "c000000008"]
        for entry in described:
            assert (tmp_path / "images" / entry["file_name"]).is_file()
            on_disk = json.loads((tmp_path / run.SCENE_DIR / f"{entry['stem']}.json").read_text())
            assert on_disk["instances"] == entry["instances"]
            assert all(i["sprite"] for i in entry["instances"])
        assert {i["class_id"] for i in described[0]["instances"]} == {12}

    def test_a_scene_does_not_depend_on_its_neighbours_in_the_plan(self, tmp_path: Path) -> None:
        together = run.generate_plan(
            tmp_path / "a", tmp_path / "a", _plan(), base=GeneratorConfig()
        )
        alone = run.generate_plan(
            tmp_path / "b", tmp_path / "b", _plan()[1:], base=GeneratorConfig()
        )
        assert together[1]["instances"] == alone[0]["instances"]
        image = together[1]["file_name"]
        assert (tmp_path / "a" / "images" / image).read_bytes() == (
            tmp_path / "b" / "images" / image
        ).read_bytes()

    def test_an_existing_image_is_never_overwritten(self, tmp_path: Path) -> None:
        run.generate_plan(tmp_path, tmp_path, _plan()[:1], base=GeneratorConfig())
        with pytest.raises(FileExistsError, match="new name"):
            run.generate_plan(tmp_path, tmp_path, _plan()[:1], base=GeneratorConfig())

    def test_the_plan_survives_its_json_form(self) -> None:
        for entry in _plan():
            assert PlannedScene.from_dict(json.loads(json.dumps(entry.as_dict()))) == entry


def _sprite(class_id: int, index: int = 0, size: int = 40) -> Sprite:
    image = np.zeros((size, size, 4), np.uint8)
    image[5 : size - 5, 5 : size - 5] = (30, 60, 90, 255)
    corners = np.array(
        [[5, 5], [size - 5, 5], [size - 5, size - 5], [5, size - 5]], dtype=np.float32
    )
    return Sprite(
        image_rgba=image,
        class_id=class_id,
        name=f"c{class_id}_{index}.png",
        box_corners=corners,
        center=(size / 2.0, size / 2.0),
    )


def _classes(diversity: Diversity, images: int = 150) -> Counter[int]:
    sprites = [_sprite(1, i) for i in range(10)] + [_sprite(2, 0)]
    config = GeneratorConfig(placement=Placement(max_objects_range=(4, 8)), diversity=diversity)
    synthesizer = Synthesizer(sprites, [_background(700)], config)
    counts: Counter[int] = Counter()
    for seed in range(images):
        counts.update(record.class_id for record in synthesizer.generate(seed).records)
    return counts


class TestClassBalance:
    def test_off_follows_the_sprite_count(self) -> None:
        counts = _classes(Diversity())
        assert counts[1] > 5 * counts[2]

    def test_on_draws_the_classes_evenly(self) -> None:
        counts = _classes(Diversity(class_balanced=True))
        assert 0.75 < counts[1] / counts[2] < 1.33, counts


class TestTheFingerprint:
    def test_it_is_stable_across_calls(self) -> None:
        assert run.config_fingerprint(run.generator_config()) == run.config_fingerprint(
            run.generator_config()
        )

    def test_the_default_diversity_does_not_count(self) -> None:
        plain = GeneratorConfig()
        explicit = GeneratorConfig(diversity=Diversity())
        assert run.config_fingerprint(plain) == run.config_fingerprint(explicit)

    def test_class_balance_and_placement_move_it(self) -> None:
        plain = run.config_fingerprint(GeneratorConfig())
        assert run.config_fingerprint(run.generator_config(class_balanced=True)) != plain
        denser = GeneratorConfig(placement=Placement(max_objects_range=(2, 12)))
        assert run.config_fingerprint(denser) != plain

    def test_the_output_format_is_not_part_of_it(self) -> None:
        config = GeneratorConfig()
        png = GeneratorConfig(emission=type(config.emission)(image_format="png"))
        assert run.config_fingerprint(config) == run.config_fingerprint(png)


class TestTheBackgrounds:
    def test_a_plain_directory_of_plate_photos_is_enough(self, tmp_path: Path) -> None:
        directory = tmp_path / "datasets" / "assets" / "backgrounds"
        directory.mkdir(parents=True)
        plate = np.zeros((300, 400, 3), np.uint8)
        plate[30:270, 30:370] = 220
        cv2.imwrite(str(directory / "plate-1.jpg"), plate)
        cv2.imwrite(str(directory / "plate-2.png"), plate)
        (directory / "notes.txt").write_text("not an image")

        loaded = run.load_backgrounds(tmp_path, GeneratorConfig())
        assert len(loaded) == 2
        assert all(isinstance(b, Background) for b in loaded)
        x, y, width, height = loaded[0].polygon_bbox
        assert (x, y, width, height) == (30, 30, 340, 240)

    def test_a_missing_directory_yields_no_backgrounds(self, tmp_path: Path) -> None:
        assert run.load_backgrounds(tmp_path, GeneratorConfig()) == []

    def test_a_dark_image_without_a_plate_is_skipped(self, tmp_path: Path) -> None:
        directory = tmp_path / "datasets" / "assets" / "backgrounds"
        directory.mkdir(parents=True)
        cv2.imwrite(str(directory / "dark.png"), np.zeros((50, 50, 3), np.uint8))
        assert run.load_backgrounds(tmp_path, GeneratorConfig()) == []


def test_an_impossible_object_range_is_refused() -> None:
    with pytest.raises(ValueError, match="not a range"):
        GeneratorConfig(placement=Placement(max_objects_range=(5, 2)))
