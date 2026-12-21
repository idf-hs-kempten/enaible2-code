"""Acceptance checks for cut-out sprites. Results are recorded, never used to delete.

Only clear defects count as violations (no alpha, empty mask, several pieces). Border
contact and fill fraction are recorded as properties only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

ALPHA_THRESHOLD = 127
MIN_COMPONENT_AREA = 32


@dataclass(frozen=True)
class SpriteQC:
    """Outcome of the checks; `violations` is empty for a clean sprite."""

    has_alpha: bool
    area_px: int
    components: int
    border_touch_fraction: float
    """Share of the border ring covered by the mask. Recorded, not judged."""
    fill_fraction: float
    """Mask area over frame area. Recorded, not judged."""
    violations: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.violations


def check(rgba: np.ndarray) -> SpriteQC:
    """Run every check on one HWC uint8 RGBA array."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        return SpriteQC(False, 0, 0, 0.0, 0.0, ("no RGBA",))

    mask = rgba[:, :, 3] > ALPHA_THRESHOLD
    area = int(mask.sum())
    if area == 0:
        return SpriteQC(True, 0, 0, 0.0, 0.0, ("empty mask",))

    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    components = int((sizes >= MIN_COMPONENT_AREA).sum())

    border = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    border_fraction = float(border.sum() / border.size)
    fill_fraction = float(area / mask.size)

    violations = (f"{components} components",) if components > 1 else ()
    return SpriteQC(True, area, components, border_fraction, fill_fraction, violations)
