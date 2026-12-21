import math

import numpy as np
import pytest

from enaible2_gui.hardware.trigger import (
    EDGE_INSET,
    STEP,
    Thresholds,
    TriggerError,
    TriggerLogic,
    calibrate,
    locate_plate,
)

LEVEL = 212


def full(green):
    rgb = np.zeros((green.shape[0] * STEP, green.shape[1] * STEP, 3), np.uint8)
    rgb[::STEP, ::STEP, 1] = green
    return rgb


def test_calibration_refuses_a_large_bag_or_darkness():
    green = synthetic()
    green[100:300, 250:480] = 20  # a large bag over the right edge
    with pytest.raises(TriggerError, match="Plate"):
        calibrate(full(green))
    with pytest.raises(TriggerError, match="dark"):
        calibrate(np.zeros((1536, 2048, 3), np.uint8))


def synthetic(dy=0, dx=0, angle_deg=0.0, size=(232, 415), shape=(384, 512)):
    h, w = size
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(float)
    cy, cx = shape[0] / 2 + dy, shape[1] / 2 + dx
    a = math.radians(angle_deg)
    u = (xx - cx) * math.cos(a) + (yy - cy) * math.sin(a)
    v = -(xx - cx) * math.sin(a) + (yy - cy) * math.cos(a)
    return np.where((abs(u) <= w / 2) & (abs(v) <= h / 2), LEVEL, 20).astype(np.uint8)


@pytest.mark.parametrize(("dy", "dx", "angle"), [(0, 0, 0.0), (40, -30, 0.0), (-50, 20, 4.0), (30, 10, -6.0)])
def test_locate_plate_follows_shift_and_tilt(dy, dx, angle):
    plate = locate_plate(synthetic(dy, dx, angle), LEVEL // 2, (232, 415))
    assert plate.found
    assert plate.tilt_deg == pytest.approx(angle, abs=0.5)
    green = synthetic(dy, dx, angle)
    crop = green[plate.y0 : plate.y0 + 232, plate.x0 : plate.x0 + 415]
    window = plate.window()
    assert np.count_nonzero(window) > 0.6 * window.size
    assert np.count_nonzero((crop < LEVEL // 2) & window) == 0  # no joint in the window


def test_bag_over_the_edge_disturbs_the_edges_and_reads_as_bag():
    green = synthetic()
    green[150:300, 300:470] = 20  # a dark bag over the right edge
    plate = locate_plate(green, LEVEL // 2, (232, 415))
    assert not plate.found
    logic = TriggerLogic(Thresholds())
    crop = green[plate.y0 : plate.y0 + 232, plate.x0 : plate.x0 + 415]
    r = logic.update(crop < LEVEL // 2, plate.window(), plate.found)
    assert r.events == ("present",) and r.dark_pct > 5


def test_window_keeps_its_distance_to_the_edges():
    green = synthetic()
    plate = locate_plate(green, LEVEL // 2, (232, 415))
    lit_rows = np.nonzero((green >= LEVEL // 2).any(axis=1))[0]
    rows = np.nonzero(plate.window().any(axis=1))[0] + plate.y0
    assert rows[0] - lit_rows[0] >= EDGE_INSET - 1 and lit_rows[-1] - rows[-1] >= EDGE_INSET - 1


def test_unfound_plate_never_counts_as_empty():
    logic = TriggerLogic(Thresholds(), empty_count=3)
    bag = np.zeros(1000, bool)
    bag[:50] = True
    assert logic.update(bag).events == ("present",)
    empty = np.zeros(1000, bool)
    for _ in range(10):
        r = logic.update(empty, found=False)
    assert logic.present and r.events == ()
    assert logic.update(empty).events == ()
    assert logic.update(empty).events == ()
    assert logic.update(empty).events == ("gone",)
    assert logic.update(empty, found=False).state == "unclear"
