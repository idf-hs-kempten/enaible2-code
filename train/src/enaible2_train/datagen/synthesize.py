"""Scene generator: cut-out sprites placed on a photo of the empty plate.

Everything in a scene is drawn from its own seed. Poses must lie on the plate and not
overlap placed objects above `Placement.iou_threshold`; a failed placement is skipped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from enaible2_core.assets import SpriteRecord

from enaible2_train.datagen import compose, placement
from enaible2_train.datagen.config import Emission, GeneratorConfig

Uint8 = npt.NDArray[np.uint8]


@dataclass
class Sprite:
    """A loaded sprite with what the placement needs precomputed."""

    image_rgba: Uint8
    class_id: int
    name: str
    box_corners: npt.NDArray[np.float32]
    """Tight alpha box in sprite coordinates, not the image rectangle."""
    center: tuple[float, float]
    round: int = 0
    """Teach-in round of the sprite (`SpriteRecord.round`)."""

    @classmethod
    def load(cls, path: Path, record: SpriteRecord, config: GeneratorConfig) -> Sprite | None:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] != 4:
            return None
        alpha = image[:, :, 3]
        ys, xs = np.nonzero(alpha >= config.contours.alpha_threshold)
        if xs.size == 0:
            return None

        x0, x1 = float(xs.min()), float(xs.max() + 1)
        y0, y1 = float(ys.min()), float(ys.max() + 1)
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        centre = (image.shape[1] / 2.0, image.shape[0] / 2.0)
        return cls(
            image_rgba=np.asarray(image, dtype=np.uint8),
            class_id=record.class_id,
            name=record.file,
            box_corners=corners,
            center=centre,
            round=record.round,
        )


@dataclass
class Background:
    """A background plate and the region on it that may receive objects."""

    image_bgr: Uint8
    polygon: npt.NDArray[np.int32]
    polygon_bbox: tuple[int, int, int, int]

    @classmethod
    def load(cls, path: Path, threshold: int) -> Background | None:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            return None
        polygon = compose.extract_largest_white_polygon(np.asarray(image, np.uint8), threshold)
        if polygon is None:
            return None
        x, y, width, height = cv2.boundingRect(polygon)
        return cls(np.asarray(image, np.uint8), polygon, (x, y, width, height))


@dataclass
class Scene:
    image_bgr: Uint8
    records: list[compose.InstanceRecord] = field(default_factory=list)
    attempts: int = 0
    rejected: int = 0

    @property
    def size(self) -> tuple[int, int]:
        return self.image_bgr.shape[0], self.image_bgr.shape[1]


def encoder_params(emission: Emission) -> list[int]:
    """`imwrite` parameters for the image format, with explicit chroma subsampling."""
    if emission.image_format.lower() not in ("jpg", "jpeg"):
        return []
    params = [cv2.IMWRITE_JPEG_QUALITY, emission.image_quality]
    if emission.jpeg_subsampling == "4:2:0":
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    elif emission.jpeg_subsampling == "4:4:4":
        params += [cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    else:
        raise ValueError(f"unsupported JPEG subsampling {emission.jpeg_subsampling!r}")
    return params


class Synthesizer:
    """Composes scenes. One instance per worker; `generate` is deterministic in its seed."""

    def __init__(
        self,
        sprites: list[Sprite],
        backgrounds: list[Background],
        config: GeneratorConfig | None = None,
    ) -> None:
        if not sprites:
            raise ValueError("no sprites: a generator without objects produces backgrounds")
        if not backgrounds:
            raise ValueError("no backgrounds loaded")
        self.sprites = sprites
        self.backgrounds = backgrounds
        self.config = config or GeneratorConfig()
        self._by_class: dict[int, list[Sprite]] = {}
        for sprite in sprites:
            self._by_class.setdefault(sprite.class_id, []).append(sprite)

    @property
    def class_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._by_class))

    def _pick(self, rng: np.random.Generator) -> Sprite:
        """One sprite: uniform over sprites, or over classes first with `class_balanced`."""
        if not self.config.diversity.class_balanced:
            return self.sprites[int(rng.integers(len(self.sprites)))]
        classes = sorted(self._by_class)
        members = self._by_class[classes[int(rng.integers(len(classes)))]]
        return members[int(rng.integers(len(members)))]

    def _overlay(
        self, scene: Scene, sprite: Sprite, angle: float, translation: tuple[float, float]
    ) -> compose.InstanceRecord | None:
        """Draw one sprite and build its record, or `None` if it does not fit."""
        rotated = compose.rotate_bound_rgba(sprite.image_rgba, angle)
        x0, y0, _, _ = placement.rotated_overlay_bounds(
            sprite.image_rgba.shape[:2], sprite.center, angle, translation
        )
        if not compose.overlay(scene.image_bgr, rotated, (x0, y0)):
            return None
        corners = placement.bbox_corners_abs(sprite.box_corners, sprite.center, angle, translation)
        return compose.InstanceRecord(
            instance_id=len(scene.records) + 1,
            class_id=sprite.class_id,
            sprite=sprite.name,
            aabb=placement.aabb_from_corners(corners),
            obb_corners=corners,
            amodal_contour=compose.amodal_contour(rotated, (x0, y0)),
        )

    def _place(
        self,
        rng: np.random.Generator,
        scene: Scene,
        background: Background,
        budget: int,
        picks: Sequence[Sprite] | None = None,
    ) -> None:
        config = self.config.placement
        placed: list[npt.NDArray[np.float32]] = []
        for slot in range(budget):
            sprite = picks[slot] if picks is not None else self._pick(rng)
            pose = placement.find_valid_pose(
                rng,
                sprite.box_corners,
                sprite.center,
                background.polygon,
                background.polygon_bbox,
                config.max_placement_attempts,
            )
            if pose is None:
                scene.rejected += 1
                continue
            angle, translation = pose
            corners = placement.bbox_corners_abs(
                sprite.box_corners, sprite.center, angle, translation
            )
            box = placement.aabb_from_corners(corners)
            scene.attempts += 1
            if any(
                placement.aabb_overlaps(box, placement.aabb_from_corners(other))
                and placement.iou_oriented(corners, other) > config.iou_threshold
                for other in placed
            ):
                scene.rejected += 1
                continue
            record = self._overlay(scene, sprite, angle, translation)
            if record is None:
                scene.rejected += 1
                continue
            placed.append(corners)
            scene.records.append(record)

    def generate(self, seed: int, picks: Sequence[Sprite] | None = None) -> Scene:
        """One scene, deterministic in `seed`.

        `picks` fixes the objects in order and replaces only the choice of sprite; everything
        else runs as in the free draw, including the random budget draw.
        """
        rng = np.random.default_rng(seed)
        background = self.backgrounds[int(rng.integers(len(self.backgrounds)))]
        scene = Scene(image_bgr=background.image_bgr.copy())
        low, high = self.config.placement.max_objects_range
        budget = int(rng.integers(low, high + 1))
        if picks is not None:
            budget = len(picks)
        self._place(rng, scene, background, budget, picks)
        return scene
