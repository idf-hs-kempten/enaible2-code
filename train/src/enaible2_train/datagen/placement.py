"""Where a sprite may go: poses, overlap, and bounds checked before drawing."""

from __future__ import annotations

import math

import cv2
import numpy as np
import numpy.typing as npt

Corners = npt.NDArray[np.float32]


def rotation_matrix_2d(center: tuple[float, float], angle_deg: float) -> npt.NDArray[np.float32]:
    """2x3 affine rotation about `center`, in float32 (float64 changes the pixels)."""
    return np.asarray(cv2.getRotationMatrix2D(center, angle_deg, 1.0), dtype=np.float32)


def bbox_corners_abs(
    corners: Corners,
    center: tuple[float, float],
    angle_deg: float,
    translation: tuple[float, float],
) -> Corners:
    """Rotate and translate the sprite's tight alpha box (not its padded image) into canvas
    coordinates.
    """
    rotation = rotation_matrix_2d(center, angle_deg)
    rotated = cv2.transform(corners.reshape(-1, 1, 2).astype(np.float32), rotation).reshape(-1, 2)
    return np.asarray(
        rotated.astype(np.float32) + np.array(translation, dtype=np.float32), dtype=np.float32
    )


def aabb_from_corners(corners: Corners) -> tuple[int, int, int, int]:
    """Axis-aligned bounds of four corners as `(x0, y0, x1, y1)` integers."""
    xs, ys = corners[:, 0], corners[:, 1]
    return (
        math.floor(float(xs.min())),
        math.floor(float(ys.min())),
        math.ceil(float(xs.max())),
        math.ceil(float(ys.max())),
    )


def aabb_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Cheap test before the oriented one."""
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def iou_oriented(first: Corners, second: Corners) -> float:
    """Intersection over union of two convex quadrilaterals."""
    area_first = abs(float(cv2.contourArea(first)))
    area_second = abs(float(cv2.contourArea(second)))
    intersection, _ = cv2.intersectConvexConvex(first, second)
    union = area_first + area_second - float(intersection)
    return float(intersection) / union if union > 1e-12 else 0.0


def rotated_overlay_bounds(
    size: tuple[int, int],
    center: tuple[float, float],
    angle_deg: float,
    translation: tuple[float, float],
) -> tuple[int, int, int, int]:
    """Where the rotated sprite would land, as `(x0, y0, width, height)`, without warping."""
    height, width = size
    radians = math.radians(angle_deg)
    cos_, sin_ = abs(math.cos(radians)), abs(math.sin(radians))
    new_width = int(height * sin_ + width * cos_)
    new_height = int(height * cos_ + width * sin_)
    target_x = translation[0] + center[0]
    target_y = translation[1] + center[1]
    return (
        round(target_x - new_width / 2.0),
        round(target_y - new_height / 2.0),
        new_width,
        new_height,
    )


def sample_point_in_polygon(
    rng: np.random.Generator,
    polygon: npt.NDArray[np.int32],
    bbox_xywh: tuple[int, int, int, int],
    max_attempts: int = 1000,
) -> tuple[float, float] | None:
    """Rejection-sample a continuous point inside the background polygon."""
    x, y, width, height = bbox_xywh
    for _ in range(max_attempts):
        px = float(rng.uniform(x, x + width))
        py = float(rng.uniform(y, y + height))
        if cv2.pointPolygonTest(polygon, (px, py), False) >= 0:
            return (px, py)
    return None


def find_valid_pose(
    rng: np.random.Generator,
    box: Corners,
    center: tuple[float, float],
    polygon: npt.NDArray[np.int32],
    bbox_xywh: tuple[int, int, int, int],
    max_attempts: int,
) -> tuple[float, tuple[float, float]] | None:
    """A random angle and translation whose box lies entirely on the background."""
    for _ in range(max_attempts):
        angle = float(rng.uniform(0.0, 360.0))
        target = sample_point_in_polygon(rng, polygon, bbox_xywh, max_attempts=100)
        if target is None:
            continue
        translation = (target[0] - center[0], target[1] - center[1])
        corners = bbox_corners_abs(box, center, angle, translation)
        if all(cv2.pointPolygonTest(polygon, (float(x), float(y)), False) >= 0 for x, y in corners):
            return angle, translation
    return None
