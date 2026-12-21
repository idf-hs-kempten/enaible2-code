"""SAM3 defaults that need no torch: the service side reads them without the ML stack."""

from __future__ import annotations

DEFAULT_CATEGORIES = ["screw", "washer", "nut"]

DEFAULT_OPERATING_POINT: dict[str, tuple[float, float]] = {
    "screw": (0.68, 0.49),
    "washer": (0.64, 0.34),
    "nut": (0.64, 0.34),
}
"""Confidence and NMS-IoU threshold per superclass, chosen for our fine-tuned checkpoint.

Determine your own for the checkpoint you use.
"""
