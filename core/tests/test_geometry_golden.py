from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from enaible2_core.contracts import BBox, CropMode, Instance, RLEMask
from enaible2_core.geometry import CropSpec, extract, rle

FIXTURE = Path(__file__).parent / "fixtures/golden_geometry.npz"
MODES = [CropMode.AABB, CropMode.MASKED, CropMode.RGBM]


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    if not FIXTURE.exists():
        pytest.skip(f"{FIXTURE.name} is missing")
    archive = np.load(FIXTURE)
    index = json.loads(str(archive["index"]))
    return {"archive": archive, "canvas": index["canvas"], "cases": index["cases"]}


def _case_ids(golden: dict[str, Any]) -> list[tuple[int, CropMode]]:
    return [(number, mode) for number in range(len(golden["cases"])) for mode in MODES]


def test_the_fixture_covers_the_boundary_cases(golden: dict[str, Any]) -> None:
    names = " ".join(case["name"] for case in golden["cases"])
    for expected in (
        "smaller than the canvas",
        "larger than the canvas",
        "past the right",
        "outside the top left",
        "fractional",
        "one pixel wide",
        "exactly canvas",
    ):
        assert expected in names, f"boundary case missing: {expected}"


@pytest.mark.parametrize("mode", MODES, ids=lambda m: m.value)
def test_every_case_matches_the_reference_bit_for_bit(
    golden: dict[str, Any], mode: CropMode
) -> None:
    archive, canvas = golden["archive"], golden["canvas"]
    for number, case in enumerate(golden["cases"]):
        image = archive[f"image_{number}"]
        mask = archive[f"mask_{number}"]
        expected = archive[f"expected_{number}_{mode.value}"]

        x, y, box_w, box_h = case["bbox"]
        instance = Instance(
            bbox=BBox(x1=x, y1=y, x2=x + box_w, y2=y + box_h),
            mask=RLEMask(size=mask.shape, counts=rle.encode(mask)),
            source="golden",
        )
        crop = extract(image, instance, CropSpec(crop_mode=mode, canvas=(canvas, canvas)))
        actual = crop.tensor.permute(1, 2, 0).numpy()

        assert actual.shape == expected.shape, f"{case['name']} ({mode.value})"
        differing = int(np.count_nonzero(actual != expected))
        assert differing == 0, (
            f"{case['name']} ({mode.value}): {differing} pixels differ, "
            f"by up to {int(np.abs(actual.astype(int) - expected.astype(int)).max())}"
        )
