"""JPEG encoding (quality from config, 4:2:0 chroma)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

SUBSAMPLING_420 = 2


def encode_jpeg(rgb: np.ndarray, quality: int = 95) -> bytes:
    image = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=int(quality), subsampling=SUBSAMPLING_420)
    return buf.getvalue()
