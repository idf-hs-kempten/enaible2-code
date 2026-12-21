from __future__ import annotations

import cv2
import numpy as np
import pytest

from enaible2_train.datagen import placement

BOX = np.array([[10.0, 20.0], [90.0, 20.0], [90.0, 60.0], [10.0, 60.0]], dtype=np.float32)
CENTRE = (50.0, 40.0)
POLYGON = np.array([[[10, 10]], [[200, 10]], [[200, 150]], [[10, 150]]], dtype=np.int32)


class TestCorners:
    def test_no_rotation_and_no_shift_is_the_identity(self) -> None:
        assert np.allclose(placement.bbox_corners_abs(BOX, CENTRE, 0.0, (0.0, 0.0)), BOX)

    def test_a_shift_moves_every_corner_equally(self) -> None:
        moved = placement.bbox_corners_abs(BOX, CENTRE, 0.0, (7.0, -3.0))
        assert np.allclose(moved - BOX, np.array([7.0, -3.0], dtype=np.float32))

    def test_a_full_turn_returns_the_box(self) -> None:
        turned = placement.bbox_corners_abs(BOX, CENTRE, 360.0, (0.0, 0.0))
        assert np.allclose(turned, BOX, atol=1e-3)

    def test_rotation_preserves_the_area(self) -> None:
        for angle in (0.0, 17.0, 90.0, 213.0):
            turned = placement.bbox_corners_abs(BOX, CENTRE, angle, (0.0, 0.0))
            assert abs(cv2.contourArea(turned)) == pytest.approx(80 * 40, rel=1e-3)


class TestOverlap:
    def test_a_box_fully_overlaps_itself(self) -> None:
        assert placement.iou_oriented(BOX, BOX) == pytest.approx(1.0, abs=1e-6)

    def test_disjoint_boxes_have_no_overlap(self) -> None:
        far = BOX + np.array([500.0, 0.0], dtype=np.float32)
        assert placement.iou_oriented(BOX, far) == 0.0

    def test_the_cheap_test_never_rejects_a_real_overlap(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            other = BOX + np.array(rng.uniform(-120, 120, 2), dtype=np.float32)
            if placement.iou_oriented(BOX, other) > 0:
                assert placement.aabb_overlaps(
                    placement.aabb_from_corners(BOX), placement.aabb_from_corners(other)
                )


class TestBoundsBeforeDrawing:
    def test_an_unrotated_sprite_keeps_its_size(self) -> None:
        _, _, width, height = placement.rotated_overlay_bounds((40, 100), CENTRE, 0.0, (0.0, 0.0))
        assert (width, height) == (100, 40)

    def test_a_quarter_turn_swaps_the_sides(self) -> None:
        _, _, width, height = placement.rotated_overlay_bounds((40, 100), CENTRE, 90.0, (0.0, 0.0))
        assert (width, height) == (40, 100)


class TestSampling:
    def test_sampled_points_are_continuous_not_grid_snapped(self) -> None:
        rng = np.random.default_rng(1)
        points = [
            placement.sample_point_in_polygon(rng, POLYGON, (10, 10, 190, 140)) for _ in range(20)
        ]
        assert all(point is not None for point in points)
        assert any(point[0] != int(point[0]) for point in points if point)

    def test_a_pose_is_found_inside_the_polygon(self) -> None:
        found = placement.find_valid_pose(
            np.random.default_rng(2), BOX, CENTRE, POLYGON, (10, 10, 190, 140), 200
        )
        assert found is not None
        angle, translation = found
        assert 0.0 <= angle < 360.0
        corners = placement.bbox_corners_abs(BOX, CENTRE, angle, translation)
        assert all(
            cv2.pointPolygonTest(POLYGON, (float(x), float(y)), False) >= 0 for x, y in corners
        )

    def test_an_impossible_polygon_gives_up_instead_of_looping(self) -> None:
        tiny = np.array([[[0, 0]], [[2, 0]], [[2, 2]], [[0, 2]]], dtype=np.int32)
        assert (
            placement.find_valid_pose(np.random.default_rng(3), BOX, CENTRE, tiny, (0, 0, 2, 2), 50)
            is None
        )
