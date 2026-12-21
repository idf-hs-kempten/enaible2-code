from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt
import pytest

from enaible2_train.datagen import compose


def _sprite(height: int = 40, width: int = 60, alpha: int = 255) -> np.ndarray:
    sprite = np.zeros((height, width, 4), np.uint8)
    sprite[5 : height - 5, 10 : width - 10] = (10, 20, 30, alpha)
    return sprite


class TestOverlay:
    def test_a_sprite_hanging_off_the_canvas_writes_nothing(self) -> None:
        canvas = np.zeros((100, 100, 3), np.uint8)
        assert not compose.overlay(canvas, _sprite(), (90, 90))
        assert not canvas.any()

    def test_the_alpha_blends_with_the_background(self) -> None:
        canvas = np.full((100, 100, 3), 200, np.uint8)
        assert compose.overlay(canvas, _sprite(alpha=40), (10, 10))
        # Lightly tinted, not replaced.
        assert 100 < canvas[20, 30].max() < 200
        assert canvas[0, 0].tolist() == [200, 200, 200]


class TestAmodalContour:
    def test_it_survives_being_drawn_over(self) -> None:
        rotated = compose.rotate_bound_rgba(_sprite(), 0.0)
        before = compose.amodal_contour(rotated, (30, 30))
        canvas = np.zeros((200, 200, 3), np.uint8)
        compose.overlay(canvas, rotated, (30, 30))
        compose.overlay(canvas, rotated, (35, 35))
        after = compose.amodal_contour(rotated, (30, 30))
        assert before is not None and after is not None
        assert np.array_equal(before, after)

    def test_it_is_expressed_in_canvas_coordinates(self) -> None:
        rotated = compose.rotate_bound_rgba(_sprite(), 0.0)
        at_origin = compose.amodal_contour(rotated, (0, 0))
        shifted = compose.amodal_contour(rotated, (17, 23))
        assert at_origin is not None and shifted is not None
        assert np.array_equal(shifted[:, 0, 0] - at_origin[:, 0, 0], np.full(len(at_origin), 17))

    def test_an_empty_sprite_has_no_contour(self) -> None:
        assert compose.amodal_contour(np.zeros((20, 20, 4), np.uint8), (0, 0)) is None


def _ring(outer: int = 80, inner: int = 30) -> npt.NDArray[np.uint8]:
    """A washer: opaque ring, transparent hole."""
    sprite = np.zeros((outer * 2 + 20, outer * 2 + 20, 4), np.uint8)
    centre = (sprite.shape[1] // 2, sprite.shape[0] // 2)
    cv2.circle(sprite, centre, outer, (200, 200, 200, 255), -1)
    cv2.circle(sprite, centre, inner, (0, 0, 0, 0), -1)
    return sprite


class TestTheHoleOfAWasher:
    def test_the_hole_is_found(self) -> None:
        binary = ((_ring()[:, :, 3] > 0).astype(np.uint8) * 255).astype(np.uint8)
        outer, hole = compose.outer_and_hole_contours(binary)
        assert outer is not None and hole is not None
        assert cv2.contourArea(hole) > 0
        assert cv2.contourArea(outer) > cv2.contourArea(hole)

    def test_a_solid_sprite_has_no_hole(self) -> None:
        binary = ((_sprite()[:, :, 3] > 0).astype(np.uint8) * 255).astype(np.uint8)
        outer, hole = compose.outer_and_hole_contours(binary)
        assert outer is not None
        assert hole is None

    def test_the_filled_polygon_leaves_the_hole_open(self) -> None:
        sprite = _ring()
        contour = compose.amodal_contour(sprite, (0, 0))
        assert contour is not None

        canvas = np.zeros(sprite.shape[:2], np.uint8)
        cv2.fillPoly(canvas, [contour.reshape(-1, 2)], 1)
        alpha = sprite[:, :, 3] > 0

        filled_but_transparent = int((canvas.astype(bool) & ~alpha).sum())
        assert filled_but_transparent / max(1, int(alpha.sum())) < 0.02

    def test_the_polygon_still_covers_the_ring_itself(self) -> None:
        sprite = _ring()
        contour = compose.amodal_contour(sprite, (0, 0))
        assert contour is not None

        canvas = np.zeros(sprite.shape[:2], np.uint8)
        cv2.fillPoly(canvas, [contour.reshape(-1, 2)], 1)
        alpha = sprite[:, :, 3] > 0
        assert int((canvas.astype(bool) & alpha).sum()) / int(alpha.sum()) > 0.97


class TestRotation:
    def test_the_canvas_grows_so_nothing_is_cut_off(self) -> None:
        rotated = compose.rotate_bound_rgba(_sprite(40, 60), 45.0)
        assert rotated.shape[0] > 40 and rotated.shape[1] > 60

    def test_a_full_turn_preserves_the_covered_area(self) -> None:
        sprite = _sprite()
        turned = compose.rotate_bound_rgba(sprite, 360.0)
        assert (turned[:, :, 3] > 0).sum() == pytest.approx((sprite[:, :, 3] > 0).sum(), rel=0.02)
