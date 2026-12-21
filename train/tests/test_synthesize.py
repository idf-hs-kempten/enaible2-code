from __future__ import annotations

import cv2
import numpy as np
import pytest

from enaible2_train.datagen import placement, synthesize
from enaible2_train.datagen.config import Emission, GeneratorConfig
from enaible2_train.datagen.synthesize import Synthesizer
from tests.conftest import _background, _screw_sprite


class TestConstruction:
    def test_no_sprites_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no sprites"):
            Synthesizer([], [_background()])

    def test_no_backgrounds_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no backgrounds"):
            Synthesizer([_screw_sprite(3)], [])

    def test_the_classes_are_those_with_sprites(self, synthesizer: Synthesizer) -> None:
        assert synthesizer.class_ids == (3, 12)


class TestDeterminism:
    def test_the_same_seed_gives_the_same_scene(self, synthesizer: Synthesizer) -> None:
        first = synthesizer.generate(seed=7)
        second = synthesizer.generate(seed=7)
        assert np.array_equal(first.image_bgr, second.image_bgr)
        assert [r.aabb for r in first.records] == [r.aabb for r in second.records]

    def test_a_different_seed_gives_a_different_scene(self, synthesizer: Synthesizer) -> None:
        assert not np.array_equal(
            synthesizer.generate(seed=1).image_bgr, synthesizer.generate(seed=2).image_bgr
        )


class TestPlacement:
    def test_instance_ids_are_unique_and_start_at_one(self, synthesizer: Synthesizer) -> None:
        ids = [record.instance_id for record in synthesizer.generate(seed=5).records]
        assert ids and len(set(ids)) == len(ids)
        assert min(ids) == 1

    def test_objects_stay_apart(self, synthesizer: Synthesizer) -> None:
        records = synthesizer.generate(seed=5).records
        for i, first in enumerate(records):
            for second in records[i + 1 :]:
                assert placement.iou_oriented(first.obb_corners, second.obb_corners) <= 0.3 + 1e-6

    def test_every_record_has_its_silhouette_and_sprite(self, synthesizer: Synthesizer) -> None:
        for record in synthesizer.generate(seed=5).records:
            assert record.amodal_contour is not None
            assert record.sprite.endswith("/x.png")

    def test_picks_fix_the_objects_and_their_order(self, synthesizer: Synthesizer) -> None:
        picks = [_screw_sprite(12), _screw_sprite(3), _screw_sprite(12)]
        records = synthesizer.generate(seed=5, picks=picks).records
        assert len(records) <= len(picks)
        remaining = iter(p.class_id for p in picks)
        assert all(any(r.class_id == c for c in remaining) for r in records)


class TestTheImageFormat:
    def test_the_default_is_the_format_of_a_capture(self) -> None:
        emission = GeneratorConfig().emission
        assert emission.image_format == "jpg"
        assert emission.image_quality == 95
        assert emission.jpeg_subsampling == "4:2:0"

    def test_the_encoder_gets_quality_and_subsampling(self) -> None:
        params = synthesize.encoder_params(GeneratorConfig().emission)
        assert params[params.index(cv2.IMWRITE_JPEG_QUALITY) + 1] == 95
        assert cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420 in params

    def test_png_takes_no_parameters(self) -> None:
        assert synthesize.encoder_params(Emission(image_format="png")) == []

    def test_an_unforeseen_subsampling_is_refused(self) -> None:
        with pytest.raises(ValueError, match="subsampling"):
            synthesize.encoder_params(Emission(jpeg_subsampling="4:1:1"))
