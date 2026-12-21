"""Image plus instance to a model-ready tensor.

Fixed order: box transform, crop, mask transform, channel assembly, pad or centre-crop.
Normalisation is not done here; its constants travel with the checkpoint. Scaling modes:
`pad` never resizes, `fit` scales the longer side to the canvas, `global` scales the whole
reference canvas by one factor.
"""

from __future__ import annotations

import math

import torch
from torchvision.transforms.v2 import functional as tvf

from enaible2_core.contracts.enums import BoxTransform, CropMode
from enaible2_core.contracts.instances import Crop, Image, Instance
from enaible2_core.contracts.shapes import BBox
from enaible2_core.geometry import masks, rle
from enaible2_core.geometry.spec import CropSpec

_INTERPOLATION = {
    "nearest": tvf.InterpolationMode.NEAREST,
    "bilinear": tvf.InterpolationMode.BILINEAR,
    "bicubic": tvf.InterpolationMode.BICUBIC,
}


def to_tensor(image: Image) -> torch.Tensor:
    """HWC uint8 array to CHW uint8 tensor. Read-only arrays are copied to avoid a torch warning."""
    source = image if image.flags.writeable else image.copy()
    return torch.from_numpy(source).permute(2, 0, 1).contiguous()


def _pixel_window(box: BBox, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Integer crop window, clipped to the image. Changing the rounding invalidates trained checkpoints."""
    height, width = size
    x0 = max(0, round(box.x1))
    y0 = max(0, round(box.y1))
    x1 = min(width, round(box.x2))
    y1 = min(height, round(box.y2))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"box {box} has no overlap with an image of size {size}")
    return x0, y0, x1, y1


def _fit_to_canvas(
    patch: torch.Tensor, canvas_size: tuple[int, int], interpolation: str
) -> torch.Tensor:
    """Scale so the longer side fills the canvas, aspect preserved, at least one pixel."""
    _, height, width = patch.shape
    target_h, target_w = canvas_size
    factor = min(target_h / height, target_w / width)
    scaled = (max(1, round(height * factor)), max(1, round(width * factor)))
    if scaled == (height, width):
        return patch
    resized = torch.nn.functional.interpolate(
        patch.unsqueeze(0).float(),
        size=scaled,
        mode=interpolation,
        align_corners=False if interpolation in ("bilinear", "bicubic") else None,
    )
    return resized.squeeze(0).round().clamp_(0, 255).to(patch.dtype)


def _scale_canvas(
    canvas: torch.Tensor, target: tuple[int, int], interpolation: str
) -> torch.Tensor:
    """Scale the whole canvas to `target` by one factor; unchanged at equal size."""
    _, height, width = canvas.shape
    if (height, width) == target:
        return canvas
    resized = torch.nn.functional.interpolate(
        canvas.unsqueeze(0).float(),
        size=target,
        mode=interpolation,
        align_corners=False if interpolation in ("bilinear", "bicubic") else None,
    )
    return resized.squeeze(0).round().clamp_(0, 255).to(canvas.dtype)


def _place_on_canvas(patch: torch.Tensor, canvas_size: tuple[int, int], fill: int) -> torch.Tensor:
    """Centre without scaling: pad if smaller, centre-crop if larger."""
    channels, height, width = patch.shape
    target_h, target_w = canvas_size
    canvas = torch.full((channels, target_h, target_w), fill, dtype=patch.dtype)

    source_x = max(0, (width - target_w) // 2)
    source_y = max(0, (height - target_h) // 2)
    take_w = min(width, target_w)
    take_h = min(height, target_h)
    dest_x = (target_w - take_w) // 2
    dest_y = (target_h - take_h) // 2
    canvas[:, dest_y : dest_y + take_h, dest_x : dest_x + take_w] = patch[
        :, source_y : source_y + take_h, source_x : source_x + take_w
    ]
    return canvas


def _transformed_box(box: BBox, spec: CropSpec, generator: torch.Generator | None) -> BBox:
    if spec.box_transform is BoxTransform.IDENTITY:
        return box
    if spec.box_transform is BoxTransform.DILATE:
        return box.dilate(spec.dilate_pixels)
    if generator is None:
        raise ValueError("box_transform=jitter is stochastic and needs a generator")
    offsets = (torch.rand(4, generator=generator) * 2 - 1) * spec.jitter_pixels
    jittered = BBox(
        x1=box.x1 + float(offsets[0]),
        y1=box.y1 + float(offsets[1]),
        x2=box.x2 + float(offsets[2]),
        y2=box.y2 + float(offsets[3]),
    )
    return jittered


def _mask_for(instance: Instance, image_size: tuple[int, int]) -> torch.Tensor:
    """Full-image mask as a float tensor. Raises on a size mismatch."""
    if instance.mask is None:
        raise ValueError("this crop mode needs a mask, but the instance carries none")
    if tuple(instance.mask.size) != image_size:
        raise ValueError(
            f"mask is {tuple(instance.mask.size)} but the image is {image_size}; "
            "the annotation does not belong to this image"
        )
    return torch.from_numpy(rle.decode(instance.mask.counts, instance.mask.size)).float()


def _rectify(
    image: torch.Tensor, instance: Instance, spec: CropSpec
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Rotate the oriented box upright and return its patch (the only resampling here)."""
    obb = instance.obb
    if obb is None:
        raise ValueError("crop_mode=obb needs an oriented box, but the instance carries none")
    height, width = image.shape[1], image.shape[2]
    # A square of the box's diagonal, not its enclosing rectangle: rotating inside a
    # tighter crop pulls fill into the corners and clips the object at larger angles.
    half = math.hypot(obb.width, obb.height) / 2
    around = BBox(x1=obb.cx - half, y1=obb.cy - half, x2=obb.cx + half, y2=obb.cy + half)
    x0, y0, x1, y1 = _pixel_window(around.clip_to((height, width)), (height, width))
    patch = image[:, y0:y1, x0:x1]

    degrees = float(torch.rad2deg(torch.tensor(obb.angle)))
    centre = [float(obb.cx) - x0, float(obb.cy) - y0]
    upright = tvf.rotate(
        patch,
        angle=degrees,
        interpolation=_INTERPOLATION[spec.interpolation],
        center=centre,
        fill=[float(spec.fill)] * patch.shape[0],
    )

    box_w, box_h = round(obb.width), round(obb.height)
    left = max(0, round(centre[0] - box_w / 2))
    top = max(0, round(centre[1] - box_h / 2))
    window = upright[:, top : top + box_h, left : left + box_w]
    if window.numel() == 0:
        raise ValueError(f"oriented box {obb} rectifies to an empty patch")
    return window, (window.shape[1], window.shape[2])


def extract(
    image: Image,
    instance: Instance,
    spec: CropSpec | None = None,
    *,
    generator: torch.Generator | None = None,
) -> Crop:
    """The single entry point. Returns a uint8 CHW tensor on the spec's canvas."""
    spec = spec or CropSpec()
    if spec.is_stochastic and generator is None:
        raise ValueError(f"{spec} is stochastic; pass a generator so the crop is reproducible")

    tensor = to_tensor(image)
    image_size = (tensor.shape[1], tensor.shape[2])

    if spec.crop_mode is CropMode.OBB:
        patch, source_size = _rectify(tensor, instance, spec)
    else:
        box = _transformed_box(instance.bbox, spec, generator).clip_to(image_size)
        x0, y0, x1, y1 = _pixel_window(box, image_size)
        patch = tensor[:, y0:y1, x0:x1]
        source_size = (y1 - y0, x1 - x0)

        if spec.crop_mode.needs_mask:
            mask = _mask_for(instance, image_size)[y0:y1, x0:x1]
            mask = masks.apply(
                mask,
                spec.mask_transform,
                radius=spec.mask_radius,
                dropout_fraction=spec.dropout_fraction,
                noise_fraction=spec.noise_fraction,
                generator=generator,
            )
            if spec.crop_mode is CropMode.MASKED:
                patch = (patch.float() * mask).round().clamp(0, 255).to(torch.uint8)
            else:
                alpha = (mask * 255).round().clamp(0, 255).to(torch.uint8)
                patch = torch.cat([patch, alpha[None]], dim=0)

    if spec.scaling == "fit":
        patch = _fit_to_canvas(patch, spec.canvas, spec.interpolation)
    # Under `global` the reference canvas decides padding and truncation; the whole
    # canvas is downscaled by one factor afterwards.
    reference = spec.reference if spec.scaling == "global" else spec.canvas
    canvas = _place_on_canvas(patch, reference, spec.fill)
    if spec.scaling == "global":
        canvas = _scale_canvas(canvas, spec.canvas, spec.interpolation)

    # `truncated` and `padded` describe the patch after `fit` scaling, not the raw crop,
    # so `fit` never reports truncation it did not do.
    placed = (patch.shape[1], patch.shape[2])
    # Factor 1 is not resampling: `global` at the reference size is identical to `pad`.
    resampled = spec.scaling == "fit" or (spec.scaling == "global" and spec.canvas != reference)
    return Crop(
        tensor=canvas,
        crop_mode=spec.crop_mode,
        canvas=spec.canvas,
        source_size=source_size,
        padded=placed[0] < reference[0] or placed[1] < reference[1],
        truncated=placed[0] > reference[0] or placed[1] > reference[1],
        scaled=resampled,
        interpolation=(spec.interpolation if spec.crop_mode is CropMode.OBB or resampled else None),
    )
