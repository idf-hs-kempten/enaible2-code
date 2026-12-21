from __future__ import annotations

import cv2
import numpy as np
import pytest
from enaible2_core.assets import cutout


def ring(size: int = 120, outer: int = 40, inner: int = 16) -> np.ndarray:
    """A washer: filled circle minus its hole."""
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), outer, 255, -1)
    cv2.circle(mask, (size // 2, size // 2), inner, 0, -1)
    return mask


def disc(size: int = 120, radius: int = 40) -> np.ndarray:
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (size // 2, size // 2), radius, 255, -1)
    return mask


def scene(mask: np.ndarray, background: int = 90, foreground: int = 200) -> np.ndarray:
    image = np.full((*mask.shape, 3), background, np.uint8)
    image[mask > 0] = foreground
    return image


def test_only_the_largest_component_survives_and_the_hole_stays() -> None:
    mask = ring()
    mask[5:9, 5:9] = 255  # a speck somewhere else
    cleaned = cutout.largest_component(mask)
    assert cleaned[7, 7] == 0
    assert cleaned[60, 60] == 0  # the hole is background, not a component to drop
    assert cleaned[60, 30] == 255


def test_a_hole_lowers_the_fill_ratio_and_a_solid_disc_does_not() -> None:
    assert cutout.hull_fill_ratio(ring()) < cutout.HULL_FILL_THRESHOLD
    assert cutout.hull_fill_ratio(disc()) > cutout.HULL_FILL_THRESHOLD


def test_a_slotted_ring_is_recognised_too() -> None:
    mask = ring()
    mask[58:62, 60:] = 0
    assert cutout.hull_fill_ratio(mask) < cutout.HULL_FILL_THRESHOLD


def test_a_filled_washer_gets_its_hole_back() -> None:
    hole = np.zeros((120, 120), np.uint8)
    cv2.circle(hole, (60, 60), 16, 255, -1)
    image = scene(disc())
    image[hole > 0] = 90  # the hole shows the background through it

    reworked, reconstructed = cutout.remove_inner_area(image, disc())
    assert reconstructed
    assert reworked[60, 60] == 0
    assert reworked[60, 30] == 255


def test_a_correctly_annotated_washer_is_left_alone() -> None:
    image = scene(ring())
    reworked, reconstructed = cutout.remove_inner_area(image, ring())
    assert not reconstructed
    assert np.array_equal(reworked, ring())


def test_the_background_colour_is_measured_beside_the_object_not_on_it() -> None:
    image = scene(disc(), background=90, foreground=200)
    measured = cutout.background_colour(image, disc())
    assert measured is not None
    assert measured.tolist() == [90.0, 90.0, 90.0]


def test_the_ring_avoids_the_neighbours_when_it_can() -> None:
    mask = disc(radius=20)
    neighbour = np.zeros((120, 120), np.uint8)
    cv2.circle(neighbour, (60, 105), 20, 255, -1)
    with_neighbour = cutout.background_ring(mask, neighbour)
    without = cutout.background_ring(mask, None)
    assert np.count_nonzero(with_neighbour) < np.count_nonzero(without)
    assert np.count_nonzero(with_neighbour & neighbour) == 0


def test_the_ring_falls_back_when_the_exclusion_leaves_too_little() -> None:
    mask = disc(radius=20)
    everything = np.full((120, 120), 255, np.uint8)
    assert np.array_equal(
        cutout.background_ring(mask, everything), cutout.background_ring(mask, None)
    )


def test_the_soft_edge_is_a_gradient_and_the_core_stays_opaque() -> None:
    image = cv2.GaussianBlur(scene(disc()), (7, 7), 0)
    alpha, _ = cutout.soft_matte(image, disc())
    assert alpha.max() == pytest.approx(1.0)
    assert alpha[60, 60] == pytest.approx(1.0)
    assert alpha[0, 0] == pytest.approx(0.0)
    # A soft edge has partial pixels between the opaque core and the outside.
    partial = alpha[(alpha > 0.0) & (alpha < 1.0)]
    assert partial.size > 0


def test_the_cut_is_tight_upright_and_transparent_outside_the_object() -> None:
    mask = np.zeros((160, 160), np.uint8)
    cv2.rectangle(mask, (40, 70), (120, 90), 255, -1)  # a lying bar
    result = cutout.align_and_cut(scene(mask), mask)
    assert result is not None
    assert result.shape[2] == 4
    # Upright: the rotation turns the long axis vertical.
    assert result.shape[0] > result.shape[1]
    assert result[0, 0, 3] in (0, 255)
    assert result[result.shape[0] // 2, result.shape[1] // 2, 3] == 255


def test_the_hole_stays_transparent_after_the_cut() -> None:
    result = cutout.align_and_cut(scene(ring()), ring())
    assert result is not None
    assert result[result.shape[0] // 2, result.shape[1] // 2, 3] == 0


def test_an_empty_mask_produces_nothing_rather_than_an_empty_image() -> None:
    empty = np.zeros((60, 60), np.uint8)
    assert cutout.align_and_cut(scene(empty), empty) is None
    assert cutout.bbox_slice(empty) is None
