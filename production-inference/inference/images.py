"""Image IO: decode uploads, write JPEGs.

JPEGs are written with 4:2:0 chroma subsampling and atomically. An upload that already is an
upright JPEG is stored byte for byte.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

Image.MAX_IMAGE_PIXELS = 120_000_000  # 12 Mpx camera with a wide margin; bombs are refused

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ImageDecodeError(ValueError):
    """The upload is not an image this service can read."""


def is_jpeg(data: bytes) -> bool:
    return data[:3] == JPEG_MAGIC


def decode_upload(data: bytes) -> Image.Image:
    """JPEG or PNG bytes to an RGB PIL image, with the EXIF orientation applied."""
    if not data:
        raise ImageDecodeError("empty upload")
    if not (is_jpeg(data) or data[:8] == PNG_MAGIC):
        raise ImageDecodeError("not a JPEG or PNG image")
    try:
        with Image.open(io.BytesIO(data)) as raw:
            raw.load()
            upright = ImageOps.exif_transpose(raw)
            return (upright if upright is not None else raw).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ImageDecodeError(f"cannot decode image: {error}") from error


def has_rotation(data: bytes) -> bool:
    """Whether the bytes carry an EXIF orientation other than 1."""
    try:
        with Image.open(io.BytesIO(data)) as raw:
            return int(raw.getexif().get(0x0112, 1)) not in (0, 1)
    except Exception:
        return False


def encode_jpeg(image: Image.Image | np.ndarray, quality: int = 95) -> bytes:
    """RGB to JPEG bytes at `quality`, 4:2:0."""
    import cv2

    rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(
        ".jpg",
        bgr,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            int(quality),
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
            cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420,
        ],
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return bytes(buffer.tobytes())


def jpeg_for_storage(data: bytes, image: Image.Image, quality: int = 95) -> bytes:
    """The bytes to store: the upload itself if it is an upright JPEG, else a re-encode."""
    if is_jpeg(data) and not has_rotation(data):
        return data
    return encode_jpeg(image, quality)


MASK_RGB = (255, 0, 0)
"""Every mask in strong red, whatever the part: lighter per-superclass tints are hard to see
on a small screen."""
MASK_ALPHA = 0.55
CONTOUR_PX = 4
"""Mask outline and box line in output pixels (after scaling to ``max_side``)."""
BOX_PX = 3


def draw_preview(
    image: Image.Image,
    detections: list[dict[str, Any]],
    *,
    max_side: int = 1600,
) -> Image.Image:
    """The capture with every SAM3 mask filled, outlined and boxed.

    Outline and box are drawn after scaling, so their width is the same at any resolution.
    """
    import cv2

    from enaible2_core.geometry import rle

    base = image.convert("RGB")
    overlay = np.asarray(base).astype(np.float32)
    height, width = overlay.shape[:2]
    colour = np.asarray(MASK_RGB, dtype=np.float32)
    masks: list[np.ndarray] = []
    for det in detections:
        mask_info = det.get("mask")
        if mask_info and mask_info.get("counts"):
            size = tuple(mask_info.get("size", (height, width)))
            try:
                mask = rle.decode(str(mask_info["counts"]), (int(size[0]), int(size[1]))).astype(bool)
            except Exception:
                mask = None
            if mask is not None and mask.shape == (height, width):
                overlay[mask] = (1.0 - MASK_ALPHA) * overlay[mask] + MASK_ALPHA * colour
                masks.append(mask)
    out = Image.fromarray(overlay.clip(0, 255).astype(np.uint8))
    scale = min(1.0, max_side / max(width, height))
    if scale < 1.0:
        out = out.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.Resampling.BILINEAR)
    canvas = np.array(out)  # writable copy for OpenCV
    for mask in masks:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scaled = [np.round(c.astype(np.float32) * scale).astype(np.int32) for c in contours]
        cv2.drawContours(canvas, scaled, -1, MASK_RGB, CONTOUR_PX, lineType=cv2.LINE_AA)
    for det in detections:
        x, y, w, h = (float(v) * scale for v in det["box_xywh"])
        cv2.rectangle(
            canvas,
            (round(x), round(y)),
            (round(x + w), round(y + h)),
            MASK_RGB,
            BOX_PX,
            lineType=cv2.LINE_AA,
        )
    return Image.fromarray(canvas)


def crop_thumb(
    image: Image.Image,
    detections: list[dict[str, Any]],
    *,
    side: int,
    out_px: int = 320,
) -> Image.Image:
    """A horizontal cut-out of the largest part at a fixed scale, `side` by `side * 9/16` pixels.

    The window follows the part's long axis, so screws lie flat in a list row, and the fixed
    scale lets a long screw look longer than a short one.
    """
    import cv2

    from enaible2_core.geometry import rle

    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    cx, cy, angle = width / 2, height / 2, 0.0
    dets = [d for d in detections if d.get("box_xywh")]
    if dets:
        best = max(dets, key=lambda d: float(d["box_xywh"][2]) * float(d["box_xywh"][3]))
        x, y, w, h = (float(v) for v in best["box_xywh"])
        cx, cy = x + w / 2, y + h / 2
        angle = 0.0 if w >= h else 90.0
        mask = None
        info = best.get("mask")
        if info and info.get("counts"):
            try:
                size = tuple(info.get("size", (height, width)))
                mask = rle.decode(str(info["counts"]), (int(size[0]), int(size[1])))
            except Exception:
                mask = None
        if mask is not None and mask.shape == (height, width) and mask.any():
            m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
            if m["m00"] > 0:
                # Orientation of the major axis (image y points down); rotating by it
                # (OpenCV: positive = counter-clockwise on screen) lays the part flat.
                theta = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
                angle = float(np.degrees(theta))
                # Centre of the part's extent along and across that axis, not its centroid,
                # which sits towards a screw's heavy head and would cut the tip off.
                ys, xs = np.nonzero(mask)
                u = xs * np.cos(theta) + ys * np.sin(theta)
                v = -xs * np.sin(theta) + ys * np.cos(theta)
                uc, vc = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
                cx, cy = uc * np.cos(theta) - vc * np.sin(theta), uc * np.sin(theta) + vc * np.cos(theta)
    win_w, win_h = int(side), round(int(side) * 9 / 16)
    rotation = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    # Move the part's centre to the window's centre, then cut the window out.
    rotation[0, 2] += win_w / 2 - cx
    rotation[1, 2] += win_h / 2 - cy
    window = cv2.warpAffine(
        rgb, rotation, (win_w, win_h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
    )
    return Image.fromarray(window).resize((out_px, round(out_px * 9 / 16)), Image.Resampling.LANCZOS)
