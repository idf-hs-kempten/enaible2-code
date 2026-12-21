"""Teach-in preview: red mask, outline and box readable after scaling."""

from __future__ import annotations

import numpy as np
from PIL import Image

from enaible2_core.geometry import rle
from inference.images import MASK_RGB, draw_preview


def _capture(width: int, height: int) -> tuple[Image.Image, list[dict]]:
    grey = Image.new("RGB", (width, height), (200, 200, 200))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[height // 4 : height // 2, width // 4 : width // 2] = 1
    det = {
        "mask": {"counts": rle.encode(mask), "size": [height, width]},
        "box_xywh": [width // 4, height // 4, width // 4, height // 4],
        "superclass": "nut",  # colour no longer depends on the superclass
    }
    return grey, [det]


def test_preview_red_fill_outline_box_after_scaling() -> None:
    image, dets = _capture(3200, 2400)  # scaled by 0.5 to max_side 1600
    out = np.asarray(draw_preview(image, dets))
    assert out.shape == (1200, 1600, 3)
    inside = out[450, 600].astype(int)
    assert inside[0] > 220 and inside[1] < 110 and inside[2] < 110, "strong red fill"
    edge = out[300, 600].astype(int)  # top border of mask and box
    assert tuple(edge) == MASK_RGB or (edge[0] > 240 and edge[1] < 40), "solid red outline"
    assert tuple(out[300 - 6, 600]) == (200, 200, 200), "lines stay a few pixels wide"
    assert tuple(out[100, 100]) == (200, 200, 200), "background untouched"


def test_preview_without_detections_is_the_image() -> None:
    image, _ = _capture(800, 600)
    out = np.asarray(draw_preview(image, []))
    assert out.shape == (600, 800, 3) and (out == 200).all()


def _bar(width: int, height: int, angle_deg: float, length: int = 400, thick: int = 40):
    import cv2

    mask = np.zeros((height, width), dtype=np.uint8)
    centre = (width * 0.7, height * 0.6)
    corners = cv2.boxPoints((centre, (length, thick), -angle_deg)).astype(np.int32)
    cv2.fillPoly(mask, [corners], 1)
    image = np.full((height, width, 3), 200, dtype=np.uint8)
    image[mask == 1] = 0
    # A heavy head at one end (like a screw) moves the centroid, not the extent's centre.
    head = cv2.boxPoints(
        (
            (
                centre[0] - (length / 2 - 30) * np.cos(np.radians(angle_deg)),
                centre[1] + (length / 2 - 30) * np.sin(np.radians(angle_deg)),
            ),
            (60, 3 * thick),
            -angle_deg,
        )
    )
    cv2.fillPoly(mask, [head.astype(np.int32)], 1)
    image[mask == 1] = 0
    x, y, w, h = cv2.boundingRect(mask)
    det = {"mask": {"counts": rle.encode(mask), "size": [height, width]}, "box_xywh": [x, y, w, h]}
    return Image.fromarray(image), det


def test_thumb_lies_flat_at_fixed_scale() -> None:
    from inference.images import crop_thumb

    for angle in (0, 30, 60, 90, 135):
        image, det = _bar(2048, 1536, angle)
        thumb = np.asarray(crop_thumb(image, [det, {"box_xywh": [10, 10, 5, 5]}], side=800, out_px=320))
        assert thumb.shape == (180, 320, 3)
        dark = np.argwhere(thumb[:, :, 0] < 80)
        rows, cols = np.ptp(dark[:, 0]), np.ptp(dark[:, 1])
        # 400 px long, 120 px at the head, at scale 320/800 = 0.4: about 160 × 48 lying flat
        assert 145 <= cols <= 175 and rows <= 60, (angle, rows, cols)
        mid_c = (dark[:, 1].min() + dark[:, 1].max()) / 2
        mid_r = (dark[:, 0].min() + dark[:, 0].max()) / 2
        assert abs(mid_c - 160) < 6 and abs(mid_r - 90) < 6, ("extent centred", angle, mid_c, mid_r)


def test_thumb_without_detection_is_the_image_centre() -> None:
    from inference.images import crop_thumb

    image = Image.new("RGB", (2048, 1536), (200, 200, 200))
    centred = np.asarray(crop_thumb(image, [], side=800, out_px=320))
    assert centred.shape == (180, 320, 3) and (centred > 180).all()
