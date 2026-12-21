"""Mask transforms on tensors.

Morphology uses max-pooling (exact for square kernels, no OpenCV). Random transforms draw
only from the generator passed in.
"""

from __future__ import annotations

import torch
from torchvision.transforms.v2 import functional as tvf

from enaible2_core.contracts.enums import MaskTransform


class EmptyMaskError(ValueError):
    """A transform removed the object. A black crop downstream would look like data."""


def _kernel(radius: int) -> int:
    return 2 * radius + 1


def dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Grow the mask by `radius` pixels in every direction."""
    size = _kernel(radius)
    grown = torch.nn.functional.max_pool2d(
        mask[None, None].float(), kernel_size=size, stride=1, padding=radius
    )
    return grown[0, 0]


def erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Shrink the mask. Raises if nothing survives (`EmptyMaskError`)."""
    shrunk = 1.0 - dilate(1.0 - mask.float(), radius)
    if not bool(shrunk.any()):
        raise EmptyMaskError(f"erode with radius {radius} removed the whole mask")
    return shrunk


def feather(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Soften the edge. The result is no longer binary, which is the point."""
    size = _kernel(radius)
    sigma = max(radius / 2.0, 0.1)
    blurred: torch.Tensor = tvf.gaussian_blur(
        mask[None].float(), kernel_size=[size, size], sigma=[sigma, sigma]
    )
    return blurred[0]


def dropout(mask: torch.Tensor, fraction: float, generator: torch.Generator) -> torch.Tensor:
    """Remove a fraction of the foreground, as a model of partial occlusion."""
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"dropout fraction {fraction} must lie strictly between 0 and 1")
    keep = torch.rand(mask.shape, generator=generator, device=mask.device) >= fraction
    result = mask * keep
    if not bool(result.any()):
        raise EmptyMaskError(f"dropout of {fraction:.0%} removed the whole mask")
    return result


def noise(mask: torch.Tensor, fraction: float, generator: torch.Generator) -> torch.Tensor:
    """Flip a fraction of all pixels, so spurious foreground can appear as well."""
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"noise fraction {fraction} must lie strictly between 0 and 1")
    flip = torch.rand(mask.shape, generator=generator, device=mask.device) < fraction
    result = torch.where(flip, 1.0 - mask.float(), mask.float())
    if not bool(result.any()):
        raise EmptyMaskError(f"noise at {fraction:.0%} removed the whole mask")
    return result


def apply(
    mask: torch.Tensor,
    transform: MaskTransform,
    *,
    radius: int = 1,
    dropout_fraction: float = 0.0,
    noise_fraction: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Dispatch. Stochastic transforms without a generator raise rather than guess."""
    if transform is MaskTransform.IDENTITY:
        return mask
    if transform is MaskTransform.ERODE:
        return erode(mask, radius)
    if transform is MaskTransform.DILATE:
        return dilate(mask, radius)
    if transform is MaskTransform.FEATHER:
        return feather(mask, radius)
    if generator is None:
        raise ValueError(f"mask_transform={transform.value} is stochastic and needs a generator")
    if transform is MaskTransform.DROPOUT:
        return dropout(mask, dropout_fraction, generator)
    return noise(mask, noise_fraction, generator)
