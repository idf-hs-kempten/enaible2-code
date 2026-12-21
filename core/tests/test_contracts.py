from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from enaible2_core.contracts import (
    BOM,
    BagObservation,
    BBox,
    BOMEntry,
    ClassifiedInstance,
    Crop,
    CropMode,
    Instance,
    OrientedBox,
    PreprocSpec,
    RLEMask,
)

BOX = BBox(x1=10, y1=20, x2=110, y2=140)
MASK = RLEMask(size=(480, 640), counts="abc123")


def _classified(**overrides: object) -> ClassifiedInstance:
    fields: dict[str, object] = {
        "bbox": BOX,
        "mask": MASK,
        "source": "sam3",
        "probs": (0.7, 0.2, 0.1),
        "class_ids": (3, 12, 41),
    }
    fields.update(overrides)
    return ClassifiedInstance(**fields)  # type: ignore[arg-type]


EXAMPLES = [
    BOX,
    MASK,
    OrientedBox(cx=50, cy=60, width=30, height=10, angle=0.4),
    Instance(bbox=BOX, source="oracle"),
    _classified(),
    BOMEntry(class_id=3, quantity=4),
    BOM(entries=(BOMEntry(class_id=3, quantity=4), BOMEntry(class_id=12, quantity=1))),
    BagObservation(capture_id="c1", shot_index=0, image_id="i1", instances=(_classified(),)),
    PreprocSpec(
        mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), canvas=(768, 768), channels=3
    ),
]


@pytest.mark.parametrize("value", EXAMPLES, ids=lambda v: type(v).__name__)
def test_round_trips_through_python_and_json(value: object) -> None:
    model = type(value)
    assert model.model_validate(value.model_dump()) == value  # type: ignore[attr-defined]
    assert model.model_validate_json(value.model_dump_json()) == value  # type: ignore[attr-defined]


class TestBBox:
    def test_degenerate_raises(self) -> None:
        with pytest.raises(ValueError, match="degenerate"):
            BBox(x1=10, y1=10, x2=10, y2=20)

    def test_clip_keeps_the_part_inside(self) -> None:
        clipped = BBox(x1=-5, y1=-5, x2=50, y2=50).clip_to((480, 640))
        assert (clipped.x1, clipped.y1) == (0.0, 0.0)
        assert (clipped.x2, clipped.y2) == (50.0, 50.0)

    def test_clip_of_a_box_outside_the_image_raises(self) -> None:
        with pytest.raises(ValueError, match="entirely outside"):
            BBox(x1=700, y1=10, x2=800, y2=90).clip_to((480, 640))

    def test_dilate_grows_on_all_sides(self) -> None:
        grown = BOX.dilate(5)
        assert grown.width == BOX.width + 10
        assert grown.center == BOX.center


class TestOrientedBox:
    @given(angle=st.floats(min_value=-100, max_value=100, allow_nan=False))
    def test_angle_is_reduced_to_half_a_turn(self, angle: float) -> None:
        box = OrientedBox(cx=1, cy=2, width=3, height=4, angle=angle)
        assert 0.0 <= box.angle < math.pi

    def test_zero_size_raises(self) -> None:
        with pytest.raises(ValueError):
            OrientedBox(cx=1, cy=2, width=0, height=4, angle=0)


class TestClassifiedInstance:
    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="probabilities for"):
            _classified(probs=(0.5, 0.5), class_ids=(1, 2, 3))

    def test_probabilities_must_sum_to_one(self) -> None:
        with pytest.raises(ValueError, match="sum to"):
            _classified(probs=(0.7, 0.2, 0.2))

    def test_negative_probability_raises(self) -> None:
        with pytest.raises(ValueError, match="negative"):
            _classified(probs=(1.2, -0.2, 0.0))

    def test_duplicate_class_ids_raise(self) -> None:
        with pytest.raises(ValueError, match="duplicates"):
            _classified(class_ids=(3, 3, 41))

    def test_prob_of_an_unknown_class_raises(self) -> None:
        assert _classified().prob_of(12) == 0.2
        with pytest.raises(KeyError, match="class 99"):
            _classified().prob_of(99)


class TestCrop:
    def test_only_obb_records_an_interpolation(self) -> None:
        Crop(
            tensor=torch.zeros(3, 4, 4),
            crop_mode=CropMode.OBB,
            canvas=(768, 768),
            source_size=(100, 120),
            padded=True,
            truncated=False,
            interpolation="bilinear",
        )
        with pytest.raises(ValueError, match="does not resample"):
            Crop(
                tensor=torch.zeros(3, 4, 4),
                crop_mode=CropMode.AABB,
                canvas=(768, 768),
                source_size=(100, 120),
                padded=True,
                truncated=False,
                interpolation="bilinear",
            )

    def test_channel_count_follows_the_mode(self) -> None:
        assert CropMode.RGBM.channels == 4
        assert all(m.channels == 3 for m in CropMode if m is not CropMode.RGBM)
        assert {m for m in CropMode if m.needs_mask} == {CropMode.MASKED, CropMode.RGBM}


class TestBOM:
    def test_a_class_may_appear_only_once(self) -> None:
        with pytest.raises(ValueError, match="appears twice"):
            BOM(entries=(BOMEntry(class_id=3, quantity=1), BOMEntry(class_id=3, quantity=2)))

    def test_empty_bom_raises(self) -> None:
        with pytest.raises(ValueError, match="empty bill"):
            BOM(entries=())

    def test_zero_quantity_raises(self) -> None:
        with pytest.raises(ValueError):
            BOMEntry(class_id=3, quantity=0)

    def test_quantity_of_absent_class_is_zero(self) -> None:
        bom = BOM(entries=(BOMEntry(class_id=3, quantity=4),))
        assert (bom.quantity_of(3), bom.quantity_of(99), bom.total) == (4, 0, 4)


class TestBagObservation:
    def test_an_empty_observation_is_valid(self) -> None:
        assert BagObservation(capture_id="c", shot_index=0, image_id="i").instances == ()


class TestPreprocSpec:
    def test_constants_must_match_the_channel_count(self) -> None:
        with pytest.raises(ValueError, match="normalisation constants"):
            PreprocSpec(mean=(0.5, 0.5, 0.5), std=(0.2, 0.2, 0.2), canvas=(768, 768), channels=4)

    def test_zero_standard_deviation_raises(self) -> None:
        with pytest.raises(ValueError, match="divide by zero"):
            PreprocSpec(mean=(0.5,) * 3, std=(0.2, 0.0, 0.2), canvas=(768, 768), channels=3)
