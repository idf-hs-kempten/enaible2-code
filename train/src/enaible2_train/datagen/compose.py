"""Drawing a sprite onto the canvas, and the amodal silhouette that describes it.

The silhouette comes from the sprite's own alpha, so parts drawn on top later do not
shrink it. Rings are written as one polygon with a keyhole bridge to the hole.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from enaible2_train.datagen.placement import rotation_matrix_2d

Uint8 = npt.NDArray[np.uint8]
Contour = npt.NDArray[np.int32]


@dataclass(frozen=True)
class InstanceRecord:
    instance_id: int
    class_id: int
    aabb: tuple[int, int, int, int]
    obb_corners: npt.NDArray[np.float32]
    """Corners of the true pose, not of what stayed visible."""
    amodal_contour: Contour | None = None
    """Silhouette in canvas coordinates, independent of occlusion."""
    sprite: str = ""
    """Sprite file in the library; the corpus update finds every scene that carries an
    outdated sprite through it."""


def rotate_bound_rgba(image_rgba: Uint8, angle_deg: float) -> Uint8:
    """Rotate about the centre and grow the canvas so nothing is cut off."""
    height, width = image_rgba.shape[:2]
    centre = (width / 2.0, height / 2.0)
    matrix = rotation_matrix_2d(centre, angle_deg)

    cos, sin = float(abs(matrix[0, 0])), float(abs(matrix[0, 1]))
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))
    matrix[0, 2] += (new_width / 2.0) - centre[0]
    matrix[1, 2] += (new_height / 2.0) - centre[1]

    return np.asarray(
        cv2.warpAffine(
            image_rgba,
            matrix,
            (new_width, new_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        ),
        dtype=np.uint8,
    )


def overlay(canvas_bgr: Uint8, rotated_rgba: Uint8, top_left: tuple[int, int]) -> bool:
    """Alpha-blend one sprite onto the canvas. Returns `False` and draws nothing if it would
    hang off the canvas.
    """
    x0, y0 = top_left
    canvas_height, canvas_width = canvas_bgr.shape[:2]
    height, width = rotated_rgba.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + width > canvas_width or y0 + height > canvas_height:
        return False

    region = canvas_bgr[y0 : y0 + height, x0 : x0 + width]
    colours = rotated_rgba[:, :, :3].astype(np.float32)
    alpha = (rotated_rgba[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    blended = alpha * colours + (1.0 - alpha) * region.astype(np.float32)
    canvas_bgr[y0 : y0 + height, x0 : x0 + width] = np.clip(blended, 0, 255).astype(np.uint8)
    return True


def largest_external_contour(binary: Uint8) -> Contour | None:
    """The biggest outer contour of a binary image, or `None`."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    return np.asarray(max(contours, key=cv2.contourArea), dtype=np.int32)


def outer_and_hole_contours(binary: Uint8) -> tuple[Contour | None, Contour | None]:
    """The largest outer contour and, if there is one, its largest hole (`RETR_CCOMP`)."""
    result = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    contours, hierarchy = result[-2], result[-1]
    if not contours or hierarchy is None:
        return None, None

    # (N, 4): next, prev, first_child, parent. A parent of -1 is a top-level contour.
    levels = hierarchy[0]
    outer_index = max(
        (index for index in range(len(contours)) if levels[index][3] == -1),
        key=lambda index: cv2.contourArea(contours[index]),
        default=None,
    )
    if outer_index is None:
        return None, None

    holes = [index for index in range(len(contours)) if levels[index][3] == outer_index]
    if not holes:
        return np.asarray(contours[outer_index], dtype=np.int32), None
    hole_index = max(holes, key=lambda index: cv2.contourArea(contours[index]))
    return (
        np.asarray(contours[outer_index], dtype=np.int32),
        np.asarray(contours[hole_index], dtype=np.int32),
    )


def bridge_outer_and_hole(outer: Contour, hole: Contour) -> Contour:
    """Join a silhouette and its hole into one closed polygon via a thin bridge."""
    outer_points = outer.reshape(-1, 2).astype(np.float32)
    hole_points = hole.reshape(-1, 2).astype(np.float32)

    distances = np.linalg.norm(outer_points[:, None, :] - hole_points[None, :, :], axis=2)
    at_outer, at_hole = np.unravel_index(np.argmin(distances), distances.shape)

    merged = np.vstack(
        [
            np.roll(outer_points, -int(at_outer), axis=0),
            np.roll(hole_points, -int(at_hole), axis=0),
        ]
    ).astype(np.int32)
    return np.asarray(merged.reshape(-1, 1, 2), dtype=np.int32)


def amodal_contour(rotated_rgba: Uint8, top_left: tuple[int, int]) -> Contour | None:
    """The sprite's silhouette including its hole, in canvas coordinates."""
    binary = ((rotated_rgba[:, :, 3] > 0).astype(np.uint8) * 255).astype(np.uint8)
    outer, hole = outer_and_hole_contours(binary)
    if outer is None:
        return None
    contour = bridge_outer_and_hole(outer, hole) if hole is not None else outer
    shifted = contour.copy()
    shifted[:, 0, 0] += top_left[0]
    shifted[:, 0, 1] += top_left[1]
    return shifted


def extract_largest_white_polygon(background_bgr: Uint8, threshold: int) -> Contour | None:
    """The usable area of a background plate: its largest bright region."""
    grey = cv2.cvtColor(background_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(grey, threshold, 255, cv2.THRESH_BINARY)
    return largest_external_contour(np.asarray(binary, dtype=np.uint8))
