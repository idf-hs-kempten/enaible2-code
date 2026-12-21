from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")
pytest.importorskip("timm", reason="needs the [sam3] extra")

from enaible2_core import sam3  # noqa: E402
from enaible2_core.sam3 import compat, detector, source  # noqa: E402


def _sam3_available() -> bool:
    try:
        source.source_dir()
    except ModuleNotFoundError:
        return False
    return True


needs_sam3_source = pytest.mark.skipif(
    not _sam3_available(), reason="SAM3 checkout missing (run scripts/fetch_sam3.sh)"
)


@pytest.fixture
def tf32_restored() -> Iterator[None]:
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before[0]
        torch.backends.cudnn.allow_tf32 = before[1]


class TestSourceLookup:
    def _fake_checkout(self, root: Path) -> Path:
        (root / "sam3").mkdir(parents=True)
        (root / "sam3" / "__init__.py").write_text("")
        return root

    def test_the_environment_variable_wins(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checkout = self._fake_checkout(tmp_path / "sam3-src")
        monkeypatch.setenv(source.ENV_VAR, str(checkout))
        assert source.source_dir() == checkout

    def test_a_configured_path_without_a_checkout_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(source.ENV_VAR, str(tmp_path / "missing"))
        with pytest.raises(ModuleNotFoundError, match=source.ENV_VAR):
            source.source_dir()

    def test_a_configured_path_does_not_fall_back_to_the_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(source.ENV_VAR, str(tmp_path))
        with pytest.raises(ModuleNotFoundError, match=str(tmp_path)):
            source.source_dir()

    def test_the_bpe_vocabulary_is_located_in_the_checkout(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        checkout = self._fake_checkout(tmp_path / "sam3-src")
        monkeypatch.setenv(source.ENV_VAR, str(checkout))
        assert source.bpe_vocab_path() == (
            checkout / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
        )
        assert detector.bpe_vocab_path() == source.bpe_vocab_path()

    @needs_sam3_source
    def test_the_real_checkout_carries_the_bpe_vocabulary(self) -> None:
        assert source.bpe_vocab_path().is_file()


@needs_sam3_source
class TestCompat:
    def test_apply_is_idempotent(self) -> None:
        source.ensure_importable()
        compat.apply()
        from sam3.model import decoder, vitdet
        from sam3.perflib import fused

        patched = (
            fused.addmm_act,
            vitdet.addmm_act,
            vitdet.Mlp.forward,
            decoder.TransformerDecoderLayer.forward_ffn,
        )
        compat.apply()
        assert patched == (
            fused.addmm_act,
            vitdet.addmm_act,
            vitdet.Mlp.forward,
            decoder.TransformerDecoderLayer.forward_ffn,
        )

    def test_the_patched_mlp_runs_in_fp32_on_the_cpu(self) -> None:
        source.ensure_importable()
        compat.apply()
        from sam3.perflib import fused

        linear = torch.nn.Linear(4, 3)
        x = torch.randn(2, 4)
        found = fused.addmm_act(torch.nn.GELU, linear, x)
        torch.testing.assert_close(found, torch.nn.functional.gelu(linear(x)))


class TestTheContract:
    def test_the_detector_has_a_detect_method(self) -> None:
        assert hasattr(sam3.Sam3Detector, "detect")

    def test_a_detection_carries_what_the_crop_stage_needs(self) -> None:
        fields = set(sam3.Detection.__dataclass_fields__)
        assert {"superclass", "box_xywh", "box_xyxy", "score", "mask", "mask_coverage"} <= fields

    def test_the_prompts_are_the_three_superclasses(self) -> None:
        assert sam3.DEFAULT_CATEGORIES == ["screw", "washer", "nut"]


class TestTheNumericsFence:
    def test_the_fence_restores_both_flags(self, tf32_restored: None) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with sam3.isolated():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False

    def test_the_fence_restores_them_after_a_failure_too(self, tf32_restored: None) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        with pytest.raises(RuntimeError), sam3.isolated():
            torch.backends.cuda.matmul.allow_tf32 = True
            raise RuntimeError("detection aborted")
        assert torch.backends.cuda.matmul.allow_tf32 is False

    @needs_sam3_source
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="TF32 needs CUDA")
    def test_importing_sam3_inside_the_fence_leaves_the_flags_alone(
        self, tf32_restored: None
    ) -> None:
        source.ensure_importable()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with sam3.isolated():
            import sam3 as upstream  # noqa: F401
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_every_pass_sees_the_same_flags(self, tf32_restored: None) -> None:
        seen = []
        for _ in range(3):
            with sam3.isolated():
                seen.append(
                    (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
                )
        assert len(set(seen)) == 1, f"the fence is not repeatable: {seen}"

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_properties(0).major < 8,
        reason="TF32 needs Ampere or newer",
    )
    def test_it_switches_tf32_on_rather_than_only_saving_it(self, tf32_restored: None) -> None:
        torch.backends.cuda.matmul.allow_tf32 = False
        with sam3.isolated():
            assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cuda.matmul.allow_tf32 is False


def test_the_floor_still_forbids_importing_timm_in_source() -> None:
    from tools.dependency_floor import FORBIDDEN, PERMITTED_AS_DISTRIBUTION, scan_imports

    assert "timm" in FORBIDDEN
    assert "timm" in PERMITTED_AS_DISTRIBUTION
    assert not scan_imports(REPO / "src")


class TestTheDeviceIsHonoured:
    def test_the_source_moves_the_model_after_loading(self) -> None:
        text = (REPO / "src" / "enaible2_core" / "sam3" / "detector.py").read_text()
        assert "model.to(self.device)" in text

    @needs_sam3_source
    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="needs two GPUs",
    )
    def test_every_parameter_lands_on_the_requested_device(self) -> None:
        configured = os.environ.get("ENAIBLE2_SAM3_CHECKPOINT")
        if not configured or not Path(configured).is_file():
            pytest.skip("set ENAIBLE2_SAM3_CHECKPOINT to a SAM3 checkpoint")

        with sam3.isolated():
            found = sam3.Sam3Detector(
                checkpoint_path=configured,
                bpe_path=source.bpe_vocab_path(),
                device="cuda:1",
            )
            wrong = {
                name: str(parameter.device)
                for name, parameter in found.model.named_parameters()
                if parameter.device != torch.device("cuda:1")
            }
        assert not wrong, f"{len(wrong)} parameters on the wrong device: {list(wrong)[:3]}"


class TestTheOperatingPointPerSuperclass:
    def test_the_default_point(self) -> None:
        assert detector.DEFAULT_OPERATING_POINT == {
            "screw": (0.68, 0.49),
            "washer": (0.64, 0.34),
            "nut": (0.64, 0.34),
        }

    def test_a_scalar_applies_to_every_category(self) -> None:
        assert detector._per_category(0.7, ["a", "b"], "x") == {"a": 0.7, "b": 0.7}

    def test_a_mapping_must_name_every_category(self) -> None:
        with pytest.raises(ValueError, match="nut"):
            detector._per_category({"screw": 0.6}, ["screw", "nut"], "confidence")

    def test_the_categories_decide_which_entries_are_needed(self) -> None:
        found = detector._per_category({"a": 0.1, "b": 0.2, "c": 0.3}, ["a", "c"], "x")
        assert found == {"a": 0.1, "c": 0.3}


class TestReadingACheckpoint:
    def test_a_training_checkpoint_is_unwrapped(self) -> None:
        state = {"backbone.weight": torch.zeros(1)}
        ckpt = {"model": state, "optimizer": {}, "epoch": 7}
        assert detector._state_dict_of(ckpt) == state

    def test_a_flat_state_dict_is_taken_as_it_is(self) -> None:
        state = {"detector.backbone.weight": torch.zeros(1)}
        assert detector._state_dict_of(state) is state

    def test_something_that_is_neither_says_so(self) -> None:
        with pytest.raises(ValueError, match="no state dict"):
            detector._state_dict_of({"epoch": 7, "loss": 0.1})

    def test_a_prefix_is_stripped_only_from_the_keys_that_carry_it(self) -> None:
        state = {
            "detector.backbone.weight": torch.zeros(1),
            "tracker.mask_downsample.weight": torch.zeros(1),
        }
        assert detector._strip_prefix(state) == {
            "backbone.weight": state["detector.backbone.weight"]
        }

    def test_names_without_a_known_prefix_are_left_alone(self) -> None:
        state = {"backbone.weight": torch.zeros(1), "transformer.weight": torch.zeros(1)}
        assert detector._strip_prefix(state) == state
