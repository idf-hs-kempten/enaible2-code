"""Photometric augmentation of training crops, reproducible per sample.

Only the RGB channels are touched (under `rgbm` the fourth is the mask). The generator is
seeded per sample, so results do not depend on batch order or worker count.
"""

from __future__ import annotations

import torch
from torchvision.transforms.v2 import functional as tvf

from enaible2_train.training.config import PhotometricConfig

SEED_MULTIPLIER = 7_919_003
"""Different from the crop's own multiplier, so the two streams do not advance together."""

SEED_OFFSET = 2_654_435_761
"""Added, not only multiplied: multiplying alone collapses at `run_seed = 0`, and the
photometry would then draw from the same seed as the crop jitter for every instance."""


EPOCH_STRIDE = 1_000_000_007
"""Distance between the seeds of two epochs of one instance. Larger than any
`annotation_id`, so epoch e+1 of one instance never lands on the seed of epoch e of
another."""


def seed_for(run_seed: int, annotation_id: int, epoch: int = 0) -> int:
    """A seed per (run, instance), distinct from the crop's seed. `epoch` only counts with
    `reseed_per_epoch`.
    """
    return (run_seed * SEED_MULTIPLIER + annotation_id + SEED_OFFSET + epoch * EPOCH_STRIDE) % (
        2**63 - 1
    )


def apply(
    image: torch.Tensor, config: PhotometricConfig, generator: torch.Generator
) -> torch.Tensor:
    """One `uint8` crop through the photometry, in camera order: exposure and colour, optics,
    sensor and codec.
    """
    if config.preset == "none" or not config.probability:
        return image
    if _draw(generator) >= config.probability:
        return image

    colour, mask = image[:3], image[3:]

    if config.brightness:
        colour = tvf.adjust_brightness(colour, 1.0 + _symmetric(generator, config.brightness))
    if config.contrast:
        colour = tvf.adjust_contrast(colour, 1.0 + _symmetric(generator, config.contrast))
    if config.saturation:
        colour = tvf.adjust_saturation(colour, 1.0 + _symmetric(generator, config.saturation))
    if config.hue:
        colour = tvf.adjust_hue(colour, _symmetric(generator, config.hue))

    low, high = config.blur_sigma
    if high > 0.0:
        sigma = low + (high - low) * _draw(generator)
        if sigma > 0.0:
            # An odd kernel covering three sigma; an even one shifts the image by half a
            # pixel, which reads as a tiny registration error rather than as blur.
            radius = max(1, int(3.0 * sigma))
            colour = tvf.gaussian_blur(colour, kernel_size=[2 * radius + 1] * 2, sigma=[sigma] * 2)

    if config.noise_std > 0.0:
        noise = torch.randn(colour.shape, generator=generator, dtype=torch.float32)
        colour = (colour.float() + noise * config.noise_std).clamp_(0, 255).to(torch.uint8)

    worst, best = config.jpeg_quality
    if worst < 100:
        quality = int(worst + (best - worst) * _draw(generator))
        # The codec is the last stage and the only one that is not a smooth function of
        # its input: it is what a stored photograph actually went through.
        colour = tvf.jpeg(colour, quality=max(1, min(100, quality)))

    return torch.cat([colour, mask], dim=0) if mask.numel() else colour


def _draw(generator: torch.Generator) -> float:
    return float(torch.rand(1, generator=generator).item())


def _symmetric(generator: torch.Generator, magnitude: float) -> float:
    return (2.0 * _draw(generator) - 1.0) * magnitude
