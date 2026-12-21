"""Cut a part out of a capture: image plus SAM3 mask in, BGRA sprite out.

GrabCut moves the mask edge onto the object boundary, a soft matte unmixes the edge from the
background, and holes of washers and nuts are reconstructed. Inference and training share
this module, so the operator sees the sprite that is trained on.

Needs OpenCV, which the core does not depend on: import this module only where
`opencv-python-headless` is installed.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

HOLLOW_SUPERCLASSES = {"washer", "nut"}

HULL_FILL_THRESHOLD = 0.92
"""Mask area over convex-hull area. Above this the hole was annotated as part of the
object; washers and nuts whose hole is left out stay well below it (tuned on our data)."""

PADDING = 20
CROP_PADDING = 40
"""Larger than `PADDING`: GrabCut needs background around the object to build a colour
model from."""

MATTE_BAND = 4
MATTE_GROW = 1
MATTE_MIN_ALPHA = 0.15

REFINE_BAND = 14
REFINE_CORE = 6
REFINE_ITERATIONS = 3
NOISE_HOLE_RATIO = 0.02


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component; holes stay background."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    biggest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    cleaned = np.zeros_like(mask, dtype=np.uint8)
    cleaned[labels == biggest] = 255
    return cleaned


def keep_object_component(
    mask: np.ndarray, reference: np.ndarray, noise_hole_ratio: float = NOISE_HOLE_RATIO
) -> np.ndarray:
    """Keep the component that overlaps the input mask most and close small interior gaps.

    Gaps smaller than `noise_hole_ratio` of the object are highlights, not bores.
    """
    count, labels, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return mask
    best = max(
        range(1, count),
        key=lambda i: int(np.count_nonzero((labels == i) & (reference > 0))),
    )
    obj = np.zeros_like(mask, dtype=np.uint8)
    obj[labels == best] = 255

    area = int(np.count_nonzero(obj))
    height, width = obj.shape
    holes, hole_labels, hole_stats, _ = cv2.connectedComponentsWithStats(255 - obj, connectivity=8)
    for i in range(1, holes):
        x, y = int(hole_stats[i, cv2.CC_STAT_LEFT]), int(hole_stats[i, cv2.CC_STAT_TOP])
        w, h = int(hole_stats[i, cv2.CC_STAT_WIDTH]), int(hole_stats[i, cv2.CC_STAT_HEIGHT])
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        if int(hole_stats[i, cv2.CC_STAT_AREA]) < noise_hole_ratio * area:
            obj[hole_labels == i] = 255
    return obj


def refine(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    other_objects: np.ndarray | None = None,
    band: int = REFINE_BAND,
    core: int = REFINE_CORE,
    iterations: int = REFINE_ITERATIONS,
) -> np.ndarray:
    """Snap the mask edge to the object boundary with GrabCut.

    Neighbouring objects are marked as background so GrabCut does not grow onto a touching
    part. On failure the input is returned unchanged.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_foreground = cv2.erode(mask, kernel, iterations=core)
    if np.count_nonzero(sure_foreground) == 0:
        return mask

    state = np.full(mask.shape, cv2.GC_BGD, np.uint8)
    state[cv2.dilate(mask, kernel, iterations=band) > 0] = cv2.GC_PR_BGD
    state[cv2.dilate(mask, kernel, iterations=3) > 0] = cv2.GC_PR_FGD
    state[sure_foreground > 0] = cv2.GC_FGD
    if other_objects is not None and np.count_nonzero(other_objects):
        contact = cv2.dilate(other_objects, kernel, iterations=band)
        state[(contact > 0) & (mask == 0)] = cv2.GC_BGD

    background_model = np.zeros((1, 65), np.float64)
    foreground_model = np.zeros((1, 65), np.float64)
    try:
        # `rect` is an empty rectangle rather than None: with GC_INIT_WITH_MASK it is
        # unused, and None is not part of the signature.
        cv2.grabCut(
            image_bgr,
            state,
            (0, 0, 0, 0),
            background_model,
            foreground_model,
            iterations,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return mask

    refined = np.where((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    refined = np.asarray(cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel), dtype=np.uint8)
    if np.count_nonzero(refined) == 0:
        return mask
    return keep_object_component(refined, mask)


def outer_contour(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest: np.ndarray = max(contours, key=cv2.contourArea)
    return largest


def hull_fill_ratio(mask: np.ndarray) -> float:
    """Mask area over its convex hull area. Rings and nuts with their hole cut out are well below 1.

    Also works for slotted spring washers, whose hole forms no inner contour.
    """
    contour = outer_contour(mask)
    if contour is None:
        return 1.0
    hull = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(hull, [cv2.convexHull(contour)], 0, 255, thickness=cv2.FILLED)
    area = int(np.count_nonzero(hull))
    if area == 0:
        return 1.0
    return int(np.count_nonzero(mask)) / area


def background_ring(mask: np.ndarray, exclude: np.ndarray | None = None) -> np.ndarray:
    """Background pixels in a ring around the object, kept clear of the blurred edge.

    Masks of neighbouring parts are excluded unless too little of the ring would remain.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring = cv2.subtract(
        cv2.dilate(mask, kernel, iterations=8), cv2.dilate(mask, kernel, iterations=3)
    )
    if exclude is None or np.count_nonzero(exclude) == 0:
        return ring
    cleaned = cv2.subtract(ring, cv2.dilate(exclude, kernel, iterations=3))
    if np.count_nonzero(cleaned) < 0.1 * np.count_nonzero(ring):
        return ring
    return cleaned


def background_colour(
    image_bgr: np.ndarray, mask: np.ndarray, exclude: np.ndarray | None = None
) -> np.ndarray | None:
    """Median colour of the ring (a highlight would pull a mean too far)."""
    ring = background_ring(mask, exclude)
    if np.count_nonzero(ring) == 0:
        return None
    median: np.ndarray = np.median(image_bgr[ring > 0].reshape(-1, 3), axis=0).astype(np.float32)
    return median


def reconstruct_hole(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    colour_tolerance: float = 45.0,
    min_area_ratio: float = 0.02,
    max_area_ratio: float = 0.70,
) -> np.ndarray:
    """Cut the hole of a washer or nut back out of a mask that filled it.

    A background-coloured interior region of plausible size is taken as the hole.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    background = background_colour(image_bgr, mask)
    if background is None:
        return mask

    distance = np.linalg.norm(image_bgr.astype(np.float32) - background, axis=2)
    candidate = np.zeros_like(mask, dtype=np.uint8)
    candidate[(distance < colour_tolerance) & (mask > 0)] = 255
    candidate = np.asarray(
        cv2.morphologyEx(candidate, cv2.MORPH_OPEN, kernel, iterations=2), dtype=np.uint8
    )

    mask_area = int(np.count_nonzero(mask))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    holes = np.zeros_like(mask, dtype=np.uint8)
    height, width = mask.shape
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (min_area_ratio * mask_area <= area <= max_area_ratio * mask_area):
            continue
        x, y = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP])
        w, h = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        holes[labels == i] = 255

    if np.count_nonzero(holes) == 0:
        return mask
    return cv2.subtract(mask, holes)


def remove_inner_area(image_bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, bool]:
    """Hole rework for washers and nuts. Returns the mask and whether it changed."""
    if hull_fill_ratio(mask) < HULL_FILL_THRESHOLD:
        return mask, False
    reworked = reconstruct_hole(image_bgr, mask)
    return reworked, bool(np.count_nonzero(reworked) != np.count_nonzero(mask))


# -- soft edge ------------------------------------------------------------------


def _nearest_foreground_colour(image_bgr: np.ndarray, core: np.ndarray) -> np.ndarray:
    _, labels = cv2.distanceTransformWithLabels(
        (core == 0).astype(np.uint8), cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL
    )
    core_pixels = np.flatnonzero(core.ravel() > 0)
    lookup = np.zeros(int(labels.max()) + 1, np.int64)
    lookup[labels.ravel()[core_pixels]] = core_pixels
    nearest: np.ndarray = image_bgr.reshape(-1, 3)[lookup[labels.ravel()]].reshape(image_bgr.shape)
    return nearest


def soft_matte(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    other_objects: np.ndarray | None = None,
    band: int = MATTE_BAND,
    grow: int = MATTE_GROW,
    min_alpha: float = MATTE_MIN_ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha gradient at the edge, with the background colour unmixed.

    Alpha is the projection of `C-B` onto `F-B`; the object colour is `B + (C-B)/a`. Below
    `min_alpha` the division would turn rounding noise into bright specks. Returns alpha in
    0..1 and the unmixed BGR image.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core = cv2.erode(mask, kernel, iterations=band)
    outer = cv2.dilate(mask, kernel, iterations=grow)
    background = background_colour(image_bgr, mask, other_objects)
    if np.count_nonzero(core) == 0 or background is None:
        return mask.astype(np.float32) / 255.0, image_bgr

    image = image_bgr.astype(np.float32)
    foreground = _nearest_foreground_colour(image_bgr, core).astype(np.float32)

    direction = foreground - background
    denominator = np.sum(direction * direction, axis=2)
    denominator[denominator < 1e-3] = 1e-3
    alpha = np.sum((image - background) * direction, axis=2) / denominator
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha[core > 0] = 1.0
    alpha[outer == 0] = 0.0

    unmixed = np.clip(
        background + (image - background) / np.maximum(alpha, min_alpha)[..., None], 0, 255
    )
    decontaminated = np.where(alpha[..., None] > 0, unmixed, image).astype(np.uint8)
    return alpha.astype(np.float32), decontaminated


# -- aligning and cutting -------------------------------------------------------


def bbox_slice(mask: np.ndarray, padding: int = PADDING) -> tuple[slice, slice] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    height, width = mask.shape[:2]
    return (
        slice(max(0, int(ys.min()) - padding), min(height, int(ys.max()) + padding + 1)),
        slice(max(0, int(xs.min()) - padding), min(width, int(xs.max()) + padding + 1)),
    )


def _rotate_channel(image: np.ndarray, centre: Any, angle: float) -> np.ndarray:
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(
        image, matrix, (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REPLICATE
    )


def rotate_image(image: np.ndarray, centre: Any, angle: float) -> np.ndarray:
    """Rotate channel by channel so the warp does not blend across channels at the edge."""
    if image.ndim == 2:
        return _rotate_channel(image, centre, angle)
    return cv2.merge(
        [_rotate_channel(image[:, :, i], centre, angle) for i in range(image.shape[2])]
    )


def rotate_mask(
    mask: np.ndarray, centre: Any, angle: float, flags: int = cv2.INTER_NEAREST
) -> np.ndarray:
    """Nearest for a binary mask, bilinear for an alpha gradient."""
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    return cv2.warpAffine(
        mask,
        matrix,
        (mask.shape[1], mask.shape[0]),
        flags=flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def angle_from_contour(contour: np.ndarray) -> float:
    line = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    angle = float(np.rad2deg(np.arctan2(float(line[1]), float(line[0]))))
    if angle < 0:
        angle += 90
    return angle


def align_and_cut(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    alpha: np.ndarray | None = None,
) -> np.ndarray | None:
    """Rotate upright, crop tightly and make everything outside the object transparent.

    The angle comes from the filled outer contour so a hole cannot tilt the axis. Returns BGRA.
    """
    box = bbox_slice(mask)
    if box is None:
        return None
    crop_bgr = image_bgr[box].copy()
    crop_mask = mask[box].copy()
    crop_alpha = (
        np.clip(alpha[box] * 255, 0, 255).astype(np.uint8) if alpha is not None else crop_mask
    )

    contour = outer_contour(crop_mask)
    if contour is None:
        return None
    filled = np.zeros_like(crop_mask, dtype=np.uint8)
    cv2.drawContours(filled, [contour], 0, 255, thickness=cv2.FILLED)

    centre = cv2.minAreaRect(contour)[0]
    rotation = angle_from_contour(contour)
    interpolation = cv2.INTER_LINEAR if alpha is not None else cv2.INTER_NEAREST

    # `warpAffine` keeps the canvas, so the corners have to fit inside it first.
    pad = int(max(crop_bgr.shape[:2]) // 2) + 10
    image_padded = cv2.copyMakeBorder(crop_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    filled_padded = cv2.copyMakeBorder(filled, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    alpha_padded = cv2.copyMakeBorder(crop_alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    centre_padded = (centre[0] + pad, centre[1] + pad)

    image_rotated = rotate_image(image_padded, centre_padded, rotation)
    filled_rotated = rotate_mask(filled_padded, centre_padded, rotation)
    alpha_rotated = rotate_mask(alpha_padded, centre_padded, rotation, interpolation)

    contour_rotated = outer_contour(filled_rotated)
    if contour_rotated is None:
        return None
    x, y, width, height = cv2.boundingRect(contour_rotated)

    if width > height:
        centre_rotated = (x + width // 2, y + height // 2)
        image_rotated = rotate_image(image_rotated, centre_rotated, -90)
        filled_rotated = rotate_mask(filled_rotated, centre_rotated, -90)
        alpha_rotated = rotate_mask(alpha_rotated, centre_rotated, -90, interpolation)
        contour_rotated = outer_contour(filled_rotated)
        if contour_rotated is None:
            return None
        x, y, width, height = cv2.boundingRect(contour_rotated)

    cut = image_rotated[y : y + height, x : x + width]
    cut_alpha = alpha_rotated[y : y + height, x : x + width].copy()

    result = cv2.cvtColor(cut, cv2.COLOR_BGR2BGRA)
    result[:, :, 3] = cut_alpha
    return result


def cut_object(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    others: np.ndarray | None,
    superclass: str,
    *,
    refine_edges: bool = True,
    soft_edges: bool = True,
) -> tuple[np.ndarray | None, bool]:
    """Cut one object into a finished sprite. Returns it and whether a hole was reconstructed."""
    reconstructed = False
    working = mask
    if refine_edges:
        working = refine(image_bgr, working, other_objects=others)
    if superclass in HOLLOW_SUPERCLASSES:
        working, reconstructed = remove_inner_area(image_bgr, working)

    alpha = None
    image = image_bgr
    if soft_edges:
        alpha, image = soft_matte(image_bgr, working, others)
    return align_and_cut(image, working, alpha), reconstructed
