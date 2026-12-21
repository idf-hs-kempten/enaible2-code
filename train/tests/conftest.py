"""Shared fixtures: synthetic sprites and background plates for the generator tests."""

from __future__ import annotations

import numpy as np
import pytest
from enaible2_core.assets import SpriteQC, SpriteRecord

from enaible2_train.datagen.config import GeneratorConfig, Placement
from enaible2_train.datagen.synthesize import Background, Sprite, Synthesizer


def _record(class_id: int) -> SpriteRecord:
    return SpriteRecord(
        content_hash=f"h{class_id}",
        class_id=class_id,
        scene=f"photo-{class_id}",
        file=f"{class_id}/x.png",
        source_library="test",
        original_path="old.png",
        width=40,
        height=60,
        qc=SpriteQC(
            has_alpha=True, area_px=100, components=1, border_touch_fraction=0.0, fill_fraction=0.5
        ),
    )


def _screw_sprite(class_id: int, length: int = 60, head: int = 18) -> Sprite:
    """A shaft with a wider head."""
    image = np.zeros((40, 90, 4), np.uint8)
    image[18:22, 15 : 15 + length] = (30, 60, 200, 255)
    image[11:29, 15 + length - 12 : 15 + length] = (30, 60, 200, 255)
    alpha = image[:, :, 3]
    ys, xs = np.nonzero(alpha > 0)
    corners = np.array(
        [
            [float(xs.min()), float(ys.min())],
            [float(xs.max() + 1), float(ys.min())],
            [float(xs.max() + 1), float(ys.max() + 1)],
            [float(xs.min()), float(ys.max() + 1)],
        ],
        np.float32,
    )
    return Sprite(
        image_rgba=image,
        class_id=class_id,
        name=f"{class_id}/x.png",
        box_corners=corners,
        center=(45.0, 20.0),
    )


def _background(size: int = 600) -> Background:
    image = np.zeros((size, size, 3), np.uint8)
    image[40 : size - 40, 40 : size - 40] = 230
    loaded = Background(
        image_bgr=image,
        polygon=np.array(
            [[[40, 40]], [[size - 40, 40]], [[size - 40, size - 40]], [[40, size - 40]]], np.int32
        ),
        polygon_bbox=(40, 40, size - 80, size - 80),
    )
    return loaded


@pytest.fixture
def synthesizer() -> Synthesizer:
    return Synthesizer(
        [_screw_sprite(3), _screw_sprite(12)],
        [_background()],
        GeneratorConfig(placement=Placement(max_objects_range=(3, 6))),
    )
