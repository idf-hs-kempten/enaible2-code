from __future__ import annotations

import pytest
import torch

from enaible2_train.training import photometric as photometry
from enaible2_train.training.config import PhotometricConfig

CROP_MULTIPLIER = 1_000_003
# Copied from `InstanceDataset` instead of imported: the test checks that the two seeds differ.

HEAVY = PhotometricConfig(
    preset="heavy",
    probability=1.0,
    brightness=0.2,
    contrast=0.2,
    saturation=0.25,
    hue=0.03,
    noise_std=10.0,
    blur_sigma=(0.4, 1.6),
    jpeg_quality=(45, 92),
)


@pytest.fixture
def rgb() -> torch.Tensor:
    return (torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(0)) * 255).to(torch.uint8)


@pytest.fixture
def rgbm(rgb: torch.Tensor) -> torch.Tensor:
    mask = torch.where(torch.rand(1, 64, 64) > 0.5, 255, 0).to(torch.uint8)
    return torch.cat([rgb, mask], dim=0)


def generator(seed: int = 1) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


class TestWhenItDoesNothing:
    def test_the_none_preset_returns_the_crop_untouched(self, rgb: torch.Tensor) -> None:
        assert torch.equal(photometry.apply(rgb, PhotometricConfig(), generator()), rgb)

    def test_a_zero_probability_returns_the_crop_untouched(self, rgb: torch.Tensor) -> None:
        never = PhotometricConfig(preset="light", probability=0.0, brightness=0.2)
        assert torch.equal(photometry.apply(rgb, never, generator()), rgb)

    def test_the_probability_governs_how_often_it_fires(self, rgb: torch.Tensor) -> None:
        half = PhotometricConfig(preset="light", probability=0.5, brightness=0.3)
        fired = sum(
            1
            for seed in range(400)
            if not torch.equal(photometry.apply(rgb, half, generator(seed)), rgb)
        )
        assert 150 < fired < 250


class TestTheMaskChannel:
    def test_the_fourth_channel_is_left_alone(self, rgbm: torch.Tensor) -> None:
        out = photometry.apply(rgbm, HEAVY, generator())
        assert out.shape == rgbm.shape
        assert torch.equal(out[3], rgbm[3])

    def test_the_colour_channels_do_change(self, rgbm: torch.Tensor) -> None:
        out = photometry.apply(rgbm, HEAVY, generator())
        assert not torch.equal(out[:3], rgbm[:3])

    def test_the_mask_stays_binary(self, rgbm: torch.Tensor) -> None:
        out = photometry.apply(rgbm, HEAVY, generator())
        assert set(out[3].flatten().tolist()) <= {0, 255}

    def test_a_three_channel_crop_comes_back_three_channel(self, rgb: torch.Tensor) -> None:
        assert photometry.apply(rgb, HEAVY, generator()).shape == rgb.shape


class TestTheSeeding:
    def test_the_same_instance_gets_the_same_photometry(self, rgb: torch.Tensor) -> None:
        seed = photometry.seed_for(0, 42)
        first = photometry.apply(rgb, HEAVY, torch.Generator().manual_seed(seed))
        second = photometry.apply(rgb, HEAVY, torch.Generator().manual_seed(seed))
        assert torch.equal(first, second)

    def test_two_instances_get_different_photometry(self, rgb: torch.Tensor) -> None:
        first = photometry.apply(
            rgb, HEAVY, torch.Generator().manual_seed(photometry.seed_for(0, 42))
        )
        other = photometry.apply(
            rgb, HEAVY, torch.Generator().manual_seed(photometry.seed_for(0, 43))
        )
        assert not torch.equal(first, other)

    def test_the_stream_differs_from_the_crops_at_seed_zero(self) -> None:
        assert all(
            photometry.seed_for(0, annotation) != (0 * CROP_MULTIPLIER + annotation)
            for annotation in range(1, 5000)
        )

    def test_the_stream_differs_from_the_crops_at_other_seeds(self) -> None:
        assert all(
            photometry.seed_for(seed, annotation) != (seed * CROP_MULTIPLIER + annotation)
            for seed in range(5)
            for annotation in range(1, 1000)
        )

    def test_each_instance_gets_its_own_seed(self) -> None:
        assert len({photometry.seed_for(0, a) for a in range(5000)}) == 5000


class TestTheOutput:
    def test_it_stays_uint8_and_in_range(self, rgb: torch.Tensor) -> None:
        out = photometry.apply(rgb, HEAVY, generator())
        assert out.dtype == torch.uint8
        assert int(out.min()) >= 0 and int(out.max()) <= 255

    def test_noise_alone_changes_the_crop(self, rgb: torch.Tensor) -> None:
        only_noise = PhotometricConfig(preset="noise", probability=1.0, noise_std=12.0)
        assert not torch.equal(photometry.apply(rgb, only_noise, generator()), rgb)

    def test_blur_alone_changes_the_crop(self, rgb: torch.Tensor) -> None:
        only_blur = PhotometricConfig(preset="blur", probability=1.0, blur_sigma=(1.0, 1.5))
        assert not torch.equal(photometry.apply(rgb, only_blur, generator()), rgb)

    def test_jpeg_alone_changes_the_crop(self, rgb: torch.Tensor) -> None:
        only_jpeg = PhotometricConfig(preset="jpeg", probability=1.0, jpeg_quality=(20, 30))
        assert not torch.equal(photometry.apply(rgb, only_jpeg, generator()), rgb)
