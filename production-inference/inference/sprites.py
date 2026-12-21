"""The sprite of a teach-in capture.

The sprite is cut when the capture is stored, from the stored JPEG bytes, as training reads
them. Only masked detections count; two confident ones or one uncertain one give no sprite,
and the reason is stored in the sidecar instead.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MIN_SCORE = 0.5
SUPERCLASSES = ("screw", "washer", "nut")
DEFAULT_SUPERCLASS = "screw"
GRABCUT_SEED = 12345
SPRITE_SUFFIX = ".sprite.png"

OK = "ok"
NO_MASK = "no-mask"
AMBIGUOUS = "ambiguous"
UNCERTAIN = "uncertain"
CUTOUT_FAILED = "cutout-failed"
REASON_TEXT = {
    OK: "",
    NO_MASK: "No part detected",
    AMBIGUOUS: "Two parts detected – not used",
    UNCERTAIN: "Part detected with low confidence – not used",
    CUTOUT_FAILED: "Cut-out failed – not used",
}
"""Text shown in the GUI per reason. Empty: the sprite is used."""


@dataclass(frozen=True)
class CaptureSprite:
    png: bytes | None
    reason: str
    detection: int | None = None
    superclass: str | None = None
    width: int = 0
    height: int = 0

    @property
    def sha256(self) -> str | None:
        return None if self.png is None else hashlib.sha256(self.png).hexdigest()

    def sidecar(self, file_name: str) -> dict[str, Any]:
        out: dict[str, Any] = {"reason": self.reason}
        if self.png is not None:
            out.update(
                file=file_name,
                sha256=self.sha256,
                width=self.width,
                height=self.height,
                detection=self.detection,
                superclass=self.superclass,
            )
        return out


def select(
    detections: Sequence[Mapping[str, Any]], *, min_score: float = MIN_SCORE
) -> tuple[int | None, str]:
    """Index of the one usable detection, or `(None, reason)`."""
    with_mask = [(i, d) for i, d in enumerate(detections) if d.get("mask")]
    if not with_mask:
        return None, NO_MASK
    confident = [i for i, d in with_mask if float(d.get("score", 0.0)) >= min_score]
    if len(confident) > 1:
        return None, AMBIGUOUS
    best, detection = max(with_mask, key=lambda pair: float(pair[1].get("score", 0.0)))
    if float(detection.get("score", 0.0)) < min_score:
        return None, UNCERTAIN
    return best, OK


def superclass_for(detection: Mapping[str, Any]) -> str:
    """The superclass of a detection (its SAM3 prompt); unknown prompts are cut as screws."""
    found = str(detection.get("superclass") or "")
    return found if found in SUPERCLASSES else DEFAULT_SUPERCLASS


def cut_capture(
    jpeg: bytes,
    detections: Sequence[Mapping[str, Any]],
    *,
    min_score: float = MIN_SCORE,
) -> CaptureSprite:
    import cv2

    from enaible2_core.assets import cutout
    from enaible2_core.geometry import rle

    index, reason = select(detections, min_score=min_score)
    if index is None:
        return CaptureSprite(None, reason)
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return CaptureSprite(None, CUTOUT_FAILED)
    detection = detections[index]
    info = detection["mask"]
    size = (int(info["size"][0]), int(info["size"][1]))
    if size != (int(image.shape[0]), int(image.shape[1])):
        return CaptureSprite(None, CUTOUT_FAILED)
    mask = np.asarray(rle.decode(str(info["counts"]), size), dtype=np.uint8)
    superclass = superclass_for(detection)
    cv2.setRNGSeed(GRABCUT_SEED)
    mask = cutout.largest_component((mask > 0).astype(np.uint8) * 255)
    box = cutout.bbox_slice(mask, cutout.CROP_PADDING)
    if box is None:
        return CaptureSprite(None, CUTOUT_FAILED)
    crop_bgr, crop_mask = image[box].copy(), mask[box].copy()
    sprite, _ = cutout.cut_object(np.ascontiguousarray(crop_bgr), crop_mask, None, superclass)
    if sprite is None:
        return CaptureSprite(None, CUTOUT_FAILED)
    ok, encoded = cv2.imencode(".png", sprite)
    if not ok:
        return CaptureSprite(None, CUTOUT_FAILED)
    return CaptureSprite(
        encoded.tobytes(),
        OK,
        detection=index,
        superclass=superclass,
        width=int(sprite.shape[1]),
        height=int(sprite.shape[0]),
    )


def thumbnail(
    png: bytes, *, side_px: int, width: int = 320, height: int = 180, background: int = 236
) -> bytes | None:
    """The sprite on a light grey background at the fixed preview scale, as JPEG."""
    import cv2

    sprite = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if sprite is None or sprite.ndim != 3 or sprite.shape[2] != 4:
        return None
    if sprite.shape[0] > sprite.shape[1]:  # sprites are portrait, the preview is landscape
        sprite = cv2.rotate(sprite, cv2.ROTATE_90_CLOCKWISE)
    scale = width / side_px
    scale = min(scale, (width - 8) / sprite.shape[1], (height - 8) / sprite.shape[0])
    size = (max(1, round(sprite.shape[1] * scale)), max(1, round(sprite.shape[0] * scale)))
    sprite = cv2.resize(sprite, size, interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), background, np.float32)
    y0, x0 = (height - size[1]) // 2, (width - size[0]) // 2
    alpha = sprite[:, :, 3:4].astype(np.float32) / 255.0
    region = canvas[y0 : y0 + size[1], x0 : x0 + size[0]]
    canvas[y0 : y0 + size[1], x0 : x0 + size[0]] = alpha * sprite[:, :, :3] + (1 - alpha) * region
    ok, encoded = cv2.imencode(".jpg", canvas.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return encoded.tobytes() if ok else None
