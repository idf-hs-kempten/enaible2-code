from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torchvision.transforms.v2 import functional as tvf

from enaible2_core.contracts import (
    BBox,
    BoxTransform,
    CropMode,
    Instance,
    MaskTransform,
    OrientedBox,
    RLEMask,
)
from enaible2_core.geometry import CropSpec, EmptyMaskError, extract, rle
from enaible2_core.geometry import masks as mask_ops

IMAGE_SIZE = (64, 64)


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _image(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (*IMAGE_SIZE, 3), dtype=np.uint8)


def _instance(box: tuple[float, float, float, float] = (10, 12, 30, 28)) -> Instance:
    mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
    mask[int(box[1]) : int(box[3]), int(box[0]) : int(box[2])] = 1
    return Instance(
        bbox=BBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
        mask=RLEMask(size=IMAGE_SIZE, counts=rle.encode(mask)),
        source="test",
    )


class TestG1NoScaling:
    def test_the_source_pixels_survive_padding_unchanged(self) -> None:
        image, instance = _image(), _instance()
        crop = extract(image, instance, CropSpec(canvas=(48, 48)))
        source = torch.from_numpy(image[12:28, 10:30]).permute(2, 0, 1)
        top, left = (48 - 16) // 2, (48 - 20) // 2
        assert torch.equal(crop.tensor[:, top : top + 16, left : left + 20], source)

    def test_a_crop_larger_than_the_canvas_is_truncated_and_says_so(self) -> None:
        crop = extract(_image(), _instance((2, 2, 62, 62)), CropSpec(canvas=(16, 16)))
        assert crop.truncated and not crop.padded
        assert crop.tensor.shape == (3, 16, 16)
        assert crop.source_size == (60, 60)

    def test_an_exactly_fitting_crop_is_neither_padded_nor_truncated(self) -> None:
        crop = extract(_image(), _instance((10, 10, 42, 42)), CropSpec(canvas=(32, 32)))
        assert not crop.padded and not crop.truncated

    @given(
        left=st.integers(min_value=0, max_value=40),
        top=st.integers(min_value=0, max_value=40),
        width=st.integers(min_value=1, max_value=20),
        height=st.integers(min_value=1, max_value=20),
    )
    @settings(max_examples=40, deadline=None)
    def test_padding_never_alters_the_pixels_inside_the_source_region(
        self, left: int, top: int, width: int, height: int
    ) -> None:
        image = _image(1)
        instance = _instance((left, top, left + width, top + height))
        crop = extract(image, instance, CropSpec(canvas=(48, 48)))
        source = torch.from_numpy(image[top : top + height, left : left + width]).permute(2, 0, 1)
        take_h, take_w = min(height, 48), min(width, 48)
        dest_y, dest_x = (48 - take_h) // 2, (48 - take_w) // 2
        placed = crop.tensor[:, dest_y : dest_y + take_h, dest_x : dest_x + take_w]
        assert torch.equal(placed, source[:, :take_h, :take_w])


class TestG2Determinism:
    def test_the_same_inputs_give_a_bit_identical_tensor(self) -> None:
        image, instance = _image(), _instance()
        first = extract(image, instance, CropSpec(crop_mode=CropMode.RGBM))
        second = extract(image, instance, CropSpec(crop_mode=CropMode.RGBM))
        assert torch.equal(first.tensor, second.tensor)

    def test_a_stochastic_spec_without_a_generator_raises(self) -> None:
        spec = CropSpec(box_transform=BoxTransform.JITTER, jitter_pixels=3)
        assert spec.is_stochastic
        with pytest.raises(ValueError, match="stochastic"):
            extract(_image(), _instance(), spec)

    def test_the_same_seed_gives_the_same_jitter(self) -> None:
        spec = CropSpec(box_transform=BoxTransform.JITTER, jitter_pixels=4, canvas=(40, 40))
        image, instance = _image(), _instance()
        outputs = [extract(image, instance, spec, generator=_generator(7)).tensor for _ in range(2)]
        assert torch.equal(*outputs)
        other = extract(image, instance, spec, generator=_generator(8)).tensor
        assert not torch.equal(outputs[0], other)


class TestChannelAssembly:
    @pytest.mark.parametrize(
        ("mode", "channels"),
        [(CropMode.AABB, 3), (CropMode.MASKED, 3), (CropMode.RGBM, 4), (CropMode.OBB, 3)],
    )
    def test_channel_count_follows_the_mode(self, mode: CropMode, channels: int) -> None:
        instance = _instance()
        if mode is CropMode.OBB:
            instance = instance.model_copy(
                update={"obb": OrientedBox(cx=20, cy=20, width=18, height=14, angle=0.3)}
            )
        crop = extract(_image(), instance, CropSpec(crop_mode=mode, canvas=(40, 40)))
        assert crop.tensor.shape[0] == channels == mode.channels

    def test_masked_blacks_out_the_background_rgbm_keeps_it(self) -> None:
        image = np.full((*IMAGE_SIZE, 3), 200, dtype=np.uint8)
        mask = np.zeros(IMAGE_SIZE, dtype=np.uint8)
        mask[14:20, 12:18] = 1
        instance = Instance(
            bbox=BBox(x1=10, y1=12, x2=30, y2=28),
            mask=RLEMask(size=IMAGE_SIZE, counts=rle.encode(mask)),
            source="test",
        )
        masked = extract(image, instance, CropSpec(crop_mode=CropMode.MASKED, canvas=(32, 32)))
        rgbm = extract(image, instance, CropSpec(crop_mode=CropMode.RGBM, canvas=(32, 32)))

        # Crop 20x16 centred on 32x32 -> rows 8:24, cols 6:26; the object sits at
        # rows 10:16, cols 8:14 within that.
        crop = (slice(8, 24), slice(6, 26))
        obj = (slice(10, 16), slice(8, 14))

        assert int(masked.tensor[(slice(None), *obj)].min()) == 200
        off_object = int((masked.tensor[(slice(None), *crop)] > 0).sum())
        assert off_object == 6 * 6 * 3, "masked must leave nothing but the object"

        assert int(rgbm.tensor[(slice(0, 3), *crop)].min()) == 200, "rgbm keeps the colour"
        assert int(rgbm.tensor[(3, *obj)].min()) == 255
        assert int((rgbm.tensor[(3, *crop)] > 0).sum()) == 6 * 6


class TestEdgeCases:
    def test_a_box_outside_the_image_raises(self) -> None:
        instance = Instance(bbox=BBox(x1=100, y1=100, x2=120, y2=120), source="test")
        with pytest.raises(ValueError, match="entirely outside"):
            extract(_image(), instance, CropSpec())

    def test_a_mask_of_the_wrong_size_raises_instead_of_being_skipped(self) -> None:
        instance = _instance().model_copy(
            update={"mask": RLEMask(size=(10, 10), counts=rle.encode(np.ones((10, 10), np.uint8)))}
        )
        with pytest.raises(ValueError, match="does not belong to this image"):
            extract(_image(), instance, CropSpec(crop_mode=CropMode.MASKED))

    def test_masked_without_a_mask_raises(self) -> None:
        instance = Instance(bbox=BBox(x1=10, y1=10, x2=20, y2=20), source="test")
        with pytest.raises(ValueError, match="needs a mask"):
            extract(_image(), instance, CropSpec(crop_mode=CropMode.MASKED))

    def test_obb_without_an_oriented_box_raises(self) -> None:
        with pytest.raises(ValueError, match="needs an oriented box"):
            extract(_image(), _instance(), CropSpec(crop_mode=CropMode.OBB))

    def test_a_transform_without_its_parameter_raises_at_construction(self) -> None:
        with pytest.raises(ValueError, match="does nothing"):
            CropSpec(box_transform=BoxTransform.DILATE)


class TestMaskTransforms:
    @staticmethod
    def _square() -> torch.Tensor:
        mask = torch.zeros(20, 20)
        mask[6:14, 6:14] = 1.0
        return mask

    def test_dilate_grows_and_erode_shrinks_by_the_radius(self) -> None:
        square = self._square()
        assert int(mask_ops.dilate(square, 2).sum()) == 12 * 12
        assert int(mask_ops.erode(square, 2).sum()) == 4 * 4

    def test_erode_that_removes_everything_raises(self) -> None:
        with pytest.raises(EmptyMaskError, match="removed the whole mask"):
            mask_ops.erode(self._square(), 5)

    def test_feather_softens_the_edge_without_moving_the_centre(self) -> None:
        softened = mask_ops.feather(self._square(), 2)
        assert float(softened[10, 10]) == pytest.approx(1.0, abs=1e-3)
        assert 0.0 < float(softened[5, 10]) < 1.0

    def test_dropout_and_noise_are_reproducible_from_the_generator(self) -> None:
        square = self._square()
        calls: list[Callable[[torch.Generator], torch.Tensor]] = [
            lambda g: mask_ops.dropout(square, 0.3, g),
            lambda g: mask_ops.noise(square, 0.1, g),
        ]
        for call in calls:
            assert torch.equal(call(_generator(3)), call(_generator(3)))

    def test_noise_can_add_foreground_dropout_cannot(self) -> None:
        square = self._square()
        background = square == 0

        thinned = mask_ops.dropout(square, 0.5, _generator(1))
        assert float(thinned.sum()) < float(square.sum())
        assert float(thinned[background].sum()) == 0.0

        noisy = mask_ops.noise(square, 0.2, _generator(1))
        assert float(noisy[background].sum()) > 0.0

    def test_a_stochastic_transform_without_a_generator_raises(self) -> None:
        with pytest.raises(ValueError, match="needs a generator"):
            mask_ops.apply(self._square(), MaskTransform.DROPOUT, dropout_fraction=0.2)


class TestG5OrientedBoxes:
    @staticmethod
    def _bar() -> np.ndarray:
        image = np.zeros((200, 200, 3), dtype=np.uint8)
        image[88:112, 60:140] = 255
        return image

    @staticmethod
    def _spec() -> CropSpec:
        return CropSpec(crop_mode=CropMode.OBB, canvas=(32, 96))

    def _rectified(self, degrees: float) -> torch.Tensor:
        rotated = tvf.rotate(
            torch.from_numpy(self._bar()).permute(2, 0, 1),
            angle=-degrees,
            center=[100.0, 100.0],
        )
        instance = Instance(
            bbox=BBox(x1=40, y1=40, x2=160, y2=160),
            obb=OrientedBox(cx=100, cy=100, width=80, height=24, angle=math.radians(degrees)),
            source="test",
        )
        image = rotated.permute(1, 2, 0).numpy().copy()
        return extract(image, instance, self._spec()).tensor.float()

    @pytest.mark.parametrize("degrees", [0.0, 10.0, 45.0, 70.0, 89.0])
    def test_rectification_recovers_the_upright_object_at_every_angle(self, degrees: float) -> None:
        reference = self._rectified(0.0)
        recovered = self._rectified(degrees)
        filled = float((recovered > 127).float().mean())
        assert filled == pytest.approx(float((reference > 127).float().mean()), abs=0.02)
        assert float((recovered - reference).abs().mean()) < 8.0

    def test_only_obb_records_an_interpolation(self) -> None:
        instance = _instance().model_copy(
            update={"obb": OrientedBox(cx=20, cy=20, width=18, height=14, angle=0.2)}
        )
        assert extract(_image(), instance, self._spec()).interpolation == "bilinear"
        assert extract(_image(), _instance(), CropSpec()).interpolation is None


class TestTheScalingPolicy:
    def test_pad_is_the_default_and_unchanged(self) -> None:
        image, instance = _image(), _instance((10, 12, 60, 50))
        default = extract(image, instance, CropSpec(canvas=(64, 64)))
        explicit = extract(image, instance, CropSpec(canvas=(64, 64), scaling="pad"))
        assert torch.equal(default.tensor, explicit.tensor)
        assert default.scaled is False
        assert default.interpolation is None

    def test_fit_never_truncates(self) -> None:
        image, instance = _image(), _instance((5, 5, 90, 70))
        padded = extract(image, instance, CropSpec(canvas=(32, 32)))
        fitted = extract(image, instance, CropSpec(canvas=(32, 32), scaling="fit"))
        assert padded.truncated is True
        assert fitted.truncated is False

    def test_fit_preserves_the_aspect_ratio(self) -> None:
        image, instance = _image(), _instance((10, 10, 50, 40))  # 40 x 30
        fitted = extract(image, instance, CropSpec(canvas=(64, 64), scaling="fit"))
        rows = int((fitted.tensor.sum(dim=(0, 2)) > 0).sum())
        columns = int((fitted.tensor.sum(dim=(0, 1)) > 0).sum())
        assert columns == 64
        assert abs(columns / rows - 40 / 30) < 0.05

    def test_fit_records_that_it_resampled(self) -> None:
        fitted = extract(_image(), _instance(), CropSpec(canvas=(64, 64), scaling="fit"))
        assert fitted.scaled is True
        assert fitted.interpolation == "bilinear"

    def test_fit_stays_uint8_and_in_range(self) -> None:
        fitted = extract(_image(), _instance(), CropSpec(canvas=(64, 64), scaling="fit"))
        assert fitted.tensor.dtype == torch.uint8
        assert int(fitted.tensor.min()) >= 0 and int(fitted.tensor.max()) <= 255

    def test_fit_keeps_the_mask_channel_of_an_rgbm_crop(self) -> None:
        fitted = extract(
            _image(),
            _instance((10, 10, 50, 40)),
            CropSpec(crop_mode=CropMode.RGBM, canvas=(64, 64), scaling="fit"),
        )
        assert fitted.tensor.shape[0] == 4
        assert fitted.tensor[3].max() > 0, "the mask must not be scaled away"

    def test_a_crop_already_at_the_canvas_size_is_not_resampled_twice(self) -> None:
        image, instance = _image(), _instance((0, 0, 64, 64))
        fitted = extract(image, instance, CropSpec(canvas=(64, 64), scaling="fit"))
        padded = extract(image, instance, CropSpec(canvas=(64, 64), scaling="pad"))
        assert torch.equal(fitted.tensor, padded.tensor)


class TestTheGlobalScalingPolicy:
    def test_at_the_reference_it_is_bit_identical_to_pad(self) -> None:
        image, instance = _image(), _instance((10, 12, 40, 38))
        padded = extract(image, instance, CropSpec(canvas=(64, 64)))
        global_ = extract(
            image, instance, CropSpec(canvas=(64, 64), scaling="global", reference=(64, 64))
        )
        assert torch.equal(global_.tensor, padded.tensor)
        assert global_.scaled is False
        assert global_.interpolation is None

    def test_it_is_pad_on_the_reference_and_then_one_resize(self) -> None:
        image, instance = _image(), _instance((10, 12, 40, 38))
        on_reference = extract(image, instance, CropSpec(canvas=(64, 64), scaling="pad"))
        expected = (
            torch.nn.functional.interpolate(
                on_reference.tensor.unsqueeze(0).float(),
                size=(32, 32),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze(0)
            .round()
            .clamp_(0, 255)
            .to(torch.uint8)
        )
        global_ = extract(
            image, instance, CropSpec(canvas=(32, 32), scaling="global", reference=(64, 64))
        )
        assert torch.equal(global_.tensor, expected)
        assert global_.scaled is True
        assert global_.interpolation == "bilinear"

    def test_two_objects_keep_their_size_ratio(self) -> None:
        image = _image()
        small, large = _instance((10, 10, 20, 20)), _instance((10, 10, 40, 40))  # 10 vs 30

        def width(instance: Instance, **kwargs: object) -> int:
            crop = extract(image, instance, CropSpec(canvas=(32, 32), **kwargs))  # type: ignore[arg-type]
            return int((crop.tensor.sum(dim=(0, 1)) > 0).sum())

        g_small = width(small, scaling="global", reference=(64, 64))
        g_large = width(large, scaling="global", reference=(64, 64))
        f_small = width(small, scaling="fit")
        f_large = width(large, scaling="fit")

        assert abs(g_large / g_small - 3.0) < 0.35, "under global the ratio stays 3:1"
        assert f_small == f_large == 32, "under fit both fill the canvas"

    def test_truncation_is_decided_on_the_reference_and_not_on_the_canvas(self) -> None:
        image, instance = _image(), _instance((0, 0, 60, 60))  # larger than the reference 32
        truncated = {
            side: extract(
                image,
                instance,
                CropSpec(canvas=(side, side), scaling="global", reference=(32, 32)),
            ).truncated
            for side in (8, 16, 32)
        }
        assert set(truncated.values()) == {True}, f"inconsistent: {truncated}"

    def test_a_canvas_larger_than_the_reference_is_refused(self) -> None:
        with pytest.raises(ValueError, match="only downscales"):
            CropSpec(canvas=(128, 128), scaling="global", reference=(64, 64))

    def test_a_mismatched_aspect_ratio_is_refused(self) -> None:
        with pytest.raises(ValueError, match="one aspect ratio"):
            CropSpec(canvas=(32, 16), scaling="global", reference=(64, 64))

    def test_the_reference_is_ignored_by_the_other_policies(self) -> None:
        image, instance = _image(), _instance()
        without = extract(image, instance, CropSpec(canvas=(32, 32)))
        with_reference = extract(image, instance, CropSpec(canvas=(32, 32), reference=(64, 64)))
        assert torch.equal(without.tensor, with_reference.tensor)

    def test_it_keeps_the_mask_channel_of_an_rgbm_crop(self) -> None:
        crop = extract(
            _image(),
            _instance(),
            CropSpec(
                crop_mode=CropMode.RGBM, canvas=(32, 32), scaling="global", reference=(64, 64)
            ),
        )
        assert crop.tensor.shape == (4, 32, 32)
        assert crop.tensor.dtype == torch.uint8
