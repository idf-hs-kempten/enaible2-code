from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from enaible2_train.corpus.backends import Sam3Detector

OOM = "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.20 GiB"


def _images(tmp_path: Path, n: int = 8) -> tuple[Path, list[str]]:
    images = tmp_path / "scenes"
    images.mkdir()
    names = [f"c{i:09d}.jpg" for i in range(n)]
    for name in names:
        (images / name).write_bytes(b"x")
    return images, names


class FakeSam3:
    """Plays `sam3_infer --devices`: per call one outcome from `plan` (exit code, log, done)."""

    def __init__(self, plan: Sequence[tuple[int, str, int | None]]) -> None:
        self.plan = plan
        self.calls: list[dict[str, Any]] = []

    def __call__(self, command: list[str], **_: Any) -> int:
        args = dict(zip(command[3::2], command[4::2], strict=False))
        stage = Path(args["--images"]).parent
        names = sorted(p.name for p in Path(args["--images"]).iterdir())
        self.calls.append({"per_device": int(args["--per-device"]), "images": names})
        code, log, finished = self.plan[len(self.calls) - 1]
        done = names if finished is None else names[:finished]
        lines = [json.dumps({"record": "header"})]
        lines += [
            json.dumps({"file_name": n, "detections": [{"box_xywh": [1, 2, 3, 4], "score": 0.9}]})
            for n in done
        ]
        text = "\n".join(lines) + "\n"
        if code != 0:
            text += '{"file_name": "torn'  # the process died in the middle of the line
        (stage / "detections-0.jsonl").write_text(text)
        (stage / "detections-0.log").write_text(log)
        return code


def _detector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: Sequence[tuple[int, str, int | None]],
) -> tuple[Sam3Detector, FakeSam3]:
    fake = FakeSam3(plan)
    monkeypatch.setattr("subprocess.call", fake)
    work = tmp_path / "work"
    work.mkdir()
    return Sam3Detector(work, checkpoint=tmp_path / "sam3.pt", per_device=4), fake


def test_out_of_memory_repeats_only_the_open_images_with_one_shard_less(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images, names = _images(tmp_path)
    detector, fake = _detector(tmp_path, monkeypatch, [(1, OOM, 3), (0, "", None), (0, "", None)])
    found = detector.detect(images, names)
    assert sorted(found) == names
    assert [c["per_device"] for c in fake.calls] == [4, 3]
    assert fake.calls[1]["images"] == names[3:], "finished images do not run again"
    assert detector.per_device == 3, "the smaller value holds for the following rounds"
    detector.detect(images, names[:2])
    assert fake.calls[-1]["per_device"] == 3


def test_another_failure_stops_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images, names = _images(tmp_path)
    detector, fake = _detector(tmp_path, monkeypatch, [(1, "FileNotFoundError: sam3.pt", 3)])
    with pytest.raises(RuntimeError, match="exited with 1"):
        detector.detect(images, names)
    assert len(fake.calls) == 1


def test_out_of_memory_with_a_single_shard_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    images, names = _images(tmp_path)
    plan = [(1, OOM, 2), (1, OOM, 2), (1, OOM, 2), (1, OOM, 1)]
    detector, fake = _detector(tmp_path, monkeypatch, plan)
    with pytest.raises(RuntimeError, match="exited with 1"):
        detector.detect(images, names)
    assert [c["per_device"] for c in fake.calls] == [4, 3, 2, 1]
