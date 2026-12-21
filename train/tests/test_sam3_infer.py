from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from enaible2_core.sam3.detector import DEFAULT_OPERATING_POINT

from enaible2_train.data import sam3_infer as stage


def _shard(path: Path, names: list[str], *, confidence: float = 0.68) -> None:
    point = stage.OperatingPoint(
        superclasses=tuple(
            (name, stage.Superclass(name, confidence, 0.5)) for name in ("nut", "screw", "washer")
        )
    )
    head = {"record": "header", "sam3_checkpoint": "sha256:x", "operating_point": point.as_dict()}
    lines = [json.dumps(head)]
    lines += [json.dumps({"file_name": name, "detections": []}) for name in names]
    path.write_text("\n".join(lines) + "\n")


def _ref(tmp_path: Path, point: dict[str, Any], resolution: int = 1008) -> Path:
    path = tmp_path / "sam3.ref.json"
    path.write_text(
        json.dumps(
            {"checkpoint": "sam3/sam3.pt", "sha256": "x", "operating_point": point,
             "resolution": resolution}
        )
    )  # fmt: skip
    return path


class TestTheOperatingPoint:
    def test_the_default_is_the_core_point(self) -> None:
        point = stage.OperatingPoint()
        assert {name: (e.confidence, e.nms_iou) for name, e in point.superclasses} == dict(
            DEFAULT_OPERATING_POINT
        )

    def test_the_prompts_are_the_superclass_names(self) -> None:
        assert dict(stage.OperatingPoint().prompts) == {
            "nut": "nut",
            "screw": "screw",
            "washer": "washer",
        }

    def test_without_a_bundle_the_default_applies(self) -> None:
        assert stage.point_from_ref(None) == stage.OperatingPoint()

    def test_a_bundle_point_is_read_per_superclass(self, tmp_path: Path) -> None:
        ref = _ref(
            tmp_path,
            {
                "screw": {"conf": 0.5, "nms": 0.4},
                "washer": {"conf": 0.6, "nms": 0.3},
                "nut": {"conf": 0.7, "nms": 0.2},
            },
            resolution=896,
        )
        point = stage.point_from_ref(ref)
        assert point.confidence_by_prompt() == {"nut": 0.7, "screw": 0.5, "washer": 0.6}
        assert point.resolution == 896

    def test_a_missing_superclass_is_refused(self, tmp_path: Path) -> None:
        ref = _ref(tmp_path, {"screw": {"conf": 0.5, "nms": 0.4}})
        with pytest.raises(ValueError, match="no point"):
            stage.point_from_ref(ref)

    def test_an_unknown_superclass_is_refused(self, tmp_path: Path) -> None:
        point = {name: {"conf": 0.5, "nms": 0.4} for name in ("screw", "washer", "nut", "bolt")}
        with pytest.raises(ValueError, match="unknown"):
            stage.point_from_ref(_ref(tmp_path, point))

    def test_the_fingerprint_moves_with_the_point(self) -> None:
        base = stage.OperatingPoint()
        assert base.fingerprint() == stage.OperatingPoint().fingerprint()
        assert base.fingerprint() != stage.OperatingPoint(resolution=896).fingerprint()


class TestTheHeader:
    def test_it_names_the_checkpoint_by_hash(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "weights.pt"
        payload = b"a" * (1 << 21)
        checkpoint.write_bytes(payload)
        head = stage.header(checkpoint, stage.OperatingPoint())
        assert head["sam3_checkpoint"] == "sha256:" + hashlib.sha256(payload).hexdigest()
        assert head["operating_point"] == stage.OperatingPoint().as_dict()


class TestTheMaskEncoding:
    def test_a_mask_survives_the_round_trip(self) -> None:
        from enaible2_core.geometry import rle

        mask = np.zeros((40, 30), dtype=bool)
        mask[10:25, 5:20] = True
        encoded = stage.encode_mask(mask)
        assert encoded["size"] == [40, 30]
        assert np.array_equal(rle.decode(encoded["counts"], (40, 30)).astype(bool), mask)


class TestTheShardPlan:
    IMAGES: ClassVar[list[Path]] = [Path(f"i{n:03d}.jpg") for n in range(10)]

    def test_every_image_lands_in_exactly_one_shard(self) -> None:
        plan = stage.shard_plan(self.IMAGES, ["cuda:0", "cuda:1"], 2, Path("d.jsonl"))
        assert len(plan) == 4
        assert sum(shard.expected for shard in plan) == 10
        assert [shard.device for shard in plan] == ["cuda:0", "cuda:1", "cuda:0", "cuda:1"]
        assert plan[3].out == Path("d-3.jsonl")

    def test_fewer_images_than_shards_yield_no_empty_shard(self) -> None:
        plan = stage.shard_plan(self.IMAGES[:3], ["cuda:0"], 8, Path("d.jsonl"))
        assert len(plan) == 3 and all(shard.expected == 1 for shard in plan)

    def test_no_devices_are_refused(self) -> None:
        with pytest.raises(ValueError, match="no devices"):
            stage.shard_plan(self.IMAGES, [], 2, Path("d.jsonl"))

    def test_the_worker_gets_the_operating_point(self) -> None:
        args = SimpleNamespace(
            images=Path("img"), checkpoint=Path("c.pt"), bpe=None, resolution=1008,
            operating_point=Path("sam3.ref.json"), no_masks=True,
        )  # fmt: skip
        argv = stage.child_argv(args, stage.Shard(1, 2, "cuda:0", Path("d-1.jsonl"), 5))
        assert argv[argv.index("--operating-point") + 1] == "sam3.ref.json"
        assert argv[argv.index("--shard") + 1] == "1/2"
        assert "--no-masks" in argv and "--bpe" not in argv


class TestTheComplaintsAboutTheShards:
    def _plan(self, tmp_path: Path) -> list[stage.Shard]:
        return [
            stage.Shard(
                index=i, total=2, device="cuda:0", out=tmp_path / f"d-{i}.jsonl", expected=3
            )
            for i in range(2)
        ]

    def test_complete_shards_draw_no_complaint(self, tmp_path: Path) -> None:
        plan = self._plan(tmp_path)
        for shard in plan:
            _shard(shard.out, ["a", "b", "c"])
        assert stage.complaints(plan, {0: 0, 1: 0}) == []

    def test_a_truncated_shard_is_caught_by_its_count(self, tmp_path: Path) -> None:
        plan = self._plan(tmp_path)
        _shard(plan[0].out, ["a", "b", "c"])
        _shard(plan[1].out, ["a", "b"])
        found = stage.complaints(plan, {0: 0, 1: 0})
        assert len(found) == 1 and "2 records instead of 3" in found[0]

    def test_mixed_operating_points_are_reported(self, tmp_path: Path) -> None:
        plan = self._plan(tmp_path)
        _shard(plan[0].out, ["a", "b", "c"], confidence=0.75)
        _shard(plan[1].out, ["a", "b", "c"], confidence=0.59)
        assert any("operating points" in line for line in stage.complaints(plan, {0: 0, 1: 0}))

    def test_all_problems_are_reported_and_not_just_the_first(self, tmp_path: Path) -> None:
        plan = self._plan(tmp_path)
        _shard(plan[0].out, ["a", "b"])
        found = stage.complaints(plan, {0: 0, 1: 1})
        assert len(found) == 3  # exit code, missing file, wrong count


class TestTheDistributor:
    def test_one_shard_and_a_distribution_are_not_both(self) -> None:
        argv = ["--images", ".", "--out", "d.jsonl", "--checkpoint", "c.pt"]
        assert stage.main([*argv, "--shard", "0/16", "--devices", "cuda:0"]) == 1

    def test_it_starts_one_process_per_shard_and_never_loads_the_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        images = tmp_path / "images"
        images.mkdir()
        for index in range(4):
            (images / f"s{index}.jpg").write_bytes(b"")
        (tmp_path / "ckpt.pt").write_bytes(b"")
        started: list[list[str]] = []

        def as_worker(argv: list[str], **kwargs: object) -> object:
            started.append(argv)
            out = Path(argv[argv.index("--out") + 1])
            offset, _, total = argv[argv.index("--shard") + 1].partition("/")
            _shard(out, [f"s{i}.jpg" for i in range(int(offset), 4, int(total))])
            return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)

        monkeypatch.setattr("subprocess.Popen", as_worker)
        monkeypatch.setattr(
            "enaible2_core.sam3.isolated", lambda: pytest.fail("the distributor touched SAM3")
        )
        code = stage.main(
            ["--images", str(images), "--out", str(tmp_path / "d.jsonl"),
             "--checkpoint", str(tmp_path / "ckpt.pt"), "--devices", "cuda:1,cuda:2",
             "--per-device", "2"]
        )  # fmt: skip
        assert code == 0
        assert [a[a.index("--device") + 1] for a in started] == ["cuda:1", "cuda:2"] * 2

    def test_a_worker_that_dies_fails_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        images = tmp_path / "images"
        images.mkdir()
        for index in range(2):
            (images / f"s{index}.jpg").write_bytes(b"")
        (tmp_path / "ckpt.pt").write_bytes(b"")

        def dies(argv: list[str], **kwargs: object) -> object:
            if argv[argv.index("--shard") + 1] == "0/2":
                _shard(Path(argv[argv.index("--out") + 1]), ["s0.jpg"])
                return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)
            return SimpleNamespace(wait=lambda: 137, poll=lambda: 137)

        monkeypatch.setattr("subprocess.Popen", dies)
        code = stage.main(
            ["--images", str(images), "--out", str(tmp_path / "d.jsonl"),
             "--checkpoint", str(tmp_path / "ckpt.pt"), "--devices", "cuda:0",
             "--per-device", "2"]
        )  # fmt: skip
        assert code == 1
