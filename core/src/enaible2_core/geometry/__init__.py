"""Image and instance to a model-ready tensor; the only place crop geometry is decided.

Training and inference must produce bit-identical crops. The guarantees are listed in README.md.
"""

from enaible2_core.geometry.extract import extract, to_tensor
from enaible2_core.geometry.masks import EmptyMaskError
from enaible2_core.geometry.spec import DEFAULT_CANVAS, CropSpec

__all__ = [
    "DEFAULT_CANVAS",
    "CropSpec",
    "EmptyMaskError",
    "extract",
    "to_tensor",
]
