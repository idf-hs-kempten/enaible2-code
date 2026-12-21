"""Oriented box of an instance for `crop_mode=obb`, derived from its mask.

The longer side is always the width, so a screw's length axis has a fixed meaning.
"""

from __future__ import annotations

import math

from enaible2_core.contracts.shapes import BBox, OrientedBox

MARGIN = 2
"""Pixels around the box searched for the mask: the box is rounded, and a mask reaching
one pixel past it must keep its orientation."""

MIN_SIDE = 1.0
"""Below one pixel of edge length an `OrientedBox` cannot be built and the crop would be
empty; such masks fall back to the axis-aligned box."""


def from_mask(counts: str, size: tuple[int, int], fallback: BBox) -> OrientedBox:
    """Minimum-area rectangle around the mask, or the axis-aligned box with angle zero."""
    import cv2
    import numpy as np
    from enaible2_core.geometry import rle

    mask = np.asarray(rle.decode(counts, size), dtype=np.uint8)

    # Search only the window of the box: the mask has the size of the whole image, and
    # `findNonZero` costs the full area for every sample. The offset is added back below.
    height_px, width_px = mask.shape
    x0 = max(0, int(fallback.x1) - MARGIN)
    y0 = max(0, int(fallback.y1) - MARGIN)
    x1 = min(width_px, int(fallback.x2) + MARGIN + 1)
    y1 = min(height_px, int(fallback.y2) + MARGIN + 1)
    window = mask[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else mask

    points = cv2.findNonZero(window)
    if points is None or len(points) < 3:
        return from_bbox(fallback)
    if window is not mask:
        points = points + np.array([[x0, y0]], dtype=points.dtype)

    (cx, cy), (width, height), degrees = cv2.minAreaRect(points)
    if width < MIN_SIDE or height < MIN_SIDE:
        return from_bbox(fallback)

    # The longer side is the width; otherwise OpenCV's order would decide whether a screw
    # comes out along or across.
    if height > width:
        width, height = height, width
        degrees += 90.0
    return OrientedBox(
        cx=float(cx),
        cy=float(cy),
        width=float(width),
        height=float(height),
        angle=math.radians(float(degrees)),
    )


def from_bbox(box: BBox) -> OrientedBox:
    """The axis-aligned box as an oriented one with angle zero (same interpolation path)."""
    return OrientedBox(
        cx=(box.x1 + box.x2) / 2.0,
        cy=(box.y1 + box.y2) / 2.0,
        width=max(box.x2 - box.x1, MIN_SIDE),
        height=max(box.y2 - box.y1, MIN_SIDE),
        angle=0.0,
    )
