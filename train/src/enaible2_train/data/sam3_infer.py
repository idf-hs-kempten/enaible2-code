"""SAM3 over a directory of images: boxes (and optionally masks) per image as JSONL.

The first line of every output file records the checkpoint hash and operating point.
With `--devices` this process starts `--per-device` shard processes per GPU and checks
their output; without it one shard runs here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enaible2_core.sam3.detector import DEFAULT_OPERATING_POINT

RESOLUTION = 1008
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class Superclass:
    """Text prompt and thresholds of one superclass."""

    prompt: str
    confidence: float
    nms_iou: float


SUPERCLASSES: dict[str, Superclass] = {
    name: Superclass(name, confidence, nms_iou)
    for name, (confidence, nms_iou) in DEFAULT_OPERATING_POINT.items()
}
"""The core's default operating point; the prompt is the superclass name. An operating
point belongs to a checkpoint: with a bundle, its `sam3.ref.json` wins."""


@dataclass(frozen=True)
class OperatingPoint:
    """What decides the detections besides the checkpoint."""

    superclasses: tuple[tuple[str, Superclass], ...] = tuple(sorted(SUPERCLASSES.items()))
    resolution: int = RESOLUTION

    @property
    def prompts(self) -> tuple[tuple[str, str], ...]:
        return tuple((name, entry.prompt) for name, entry in self.superclasses)

    def confidence_by_prompt(self) -> dict[str, float]:
        return {entry.prompt: entry.confidence for _, entry in self.superclasses}

    def nms_by_prompt(self) -> dict[str, float]:
        return {entry.prompt: entry.nms_iou for _, entry in self.superclasses}

    def as_dict(self) -> dict[str, Any]:
        """The point as written to the file header and the corpus fingerprint."""
        return {
            "resolution": self.resolution,
            "by_superclass": {
                name: {
                    "prompt": entry.prompt,
                    "confidence": entry.confidence,
                    "nms_iou": entry.nms_iou,
                }
                for name, entry in self.superclasses
            },
        }

    def fingerprint(self) -> str:
        return (
            "sha256:"
            + hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()
        )


def point_from_ref(path: Path | None) -> OperatingPoint:
    """The operating point of a bundle's `sam3.ref.json`, or the default without one.

    An unknown or missing superclass is an error.
    """
    if path is None:
        return OperatingPoint()
    payload = json.loads(path.read_text(encoding="utf-8"))
    given = payload.get("operating_point")
    if not isinstance(given, dict) or not given:
        raise ValueError(f"{path}: no operating_point")
    entries: dict[str, Superclass] = {}
    for name, value in given.items():
        if name not in SUPERCLASSES:
            raise ValueError(f"{path}: unknown superclass {name!r}")
        entries[name] = Superclass(name, float(value["conf"]), float(value["nms"]))
    missing = sorted(set(SUPERCLASSES) - set(entries))
    if missing:
        raise ValueError(f"{path}: no point for {missing}")
    return OperatingPoint(
        superclasses=tuple(sorted(entries.items())),
        resolution=int(payload.get("resolution", RESOLUTION)),
    )


def file_sha256(path: Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def encode_mask(mask: Any) -> dict[str, Any]:
    """A boolean mask as COCO RLE."""
    import numpy as np
    from enaible2_core.geometry import rle

    array = np.asarray(mask)
    height, width = array.shape[-2], array.shape[-1]
    return {"size": [height, width], "counts": rle.encode(array.astype(np.uint8))}


def header(checkpoint: Path, point: OperatingPoint) -> dict[str, Any]:
    """First line of an output file: checkpoint and operating point."""
    return {
        "record": "header",
        "stage": "sam3-infer",
        "sam3_checkpoint": file_sha256(checkpoint),
        "sam3_checkpoint_path": str(checkpoint),
        "operating_point": point.as_dict(),
        "sam3_prompts_hash": point.fingerprint(),
        "code_commit": os.environ.get("ENAIBLE_CODE_COMMIT", "").strip(),
    }


def _provenance(head: dict[str, Any]) -> tuple[Any, ...]:
    """What in a header decides the numbers: weights and operating point."""
    point = head.get("operating_point", {})
    return (head.get("sam3_checkpoint"), json.dumps(point, sort_keys=True))


@dataclass(frozen=True)
class Shard:
    """One shard: which images, on which GPU, into which file."""

    index: int
    total: int
    device: str
    out: Path
    expected: int
    """How many records the file must hold, computed by the distributor from the same
    selection rule the worker applies, not reported by the worker."""


def part_path(out: Path, index: int) -> Path:
    """`detections.jsonl` and shard 3 give `detections-3.jsonl`."""
    return out.with_name(f"{out.stem}-{index}{out.suffix}")


def shard_plan(images: list[Path], devices: list[str], per_device: int, out: Path) -> list[Shard]:
    """Round-robin split over the GPUs, never more shards than images."""
    if per_device < 1:
        raise ValueError(f"{per_device} shards per device is not a number of shards")
    if not devices:
        raise ValueError("no devices to distribute over")
    total = max(1, min(len(devices) * per_device, len(images)))
    return [
        Shard(
            index=index,
            total=total,
            device=devices[index % len(devices)],
            out=part_path(out, index),
            expected=len(images[index::total]),
        )
        for index in range(total)
    ]


def child_argv(args: Any, shard: Shard) -> list[str]:
    """Command line of one shard process."""
    argv = [
        sys.executable,
        "-m",
        "enaible2_train.data.sam3_infer",
        "--images",
        str(args.images),
        "--out",
        str(shard.out),
        "--checkpoint",
        str(args.checkpoint),
        "--resolution",
        str(args.resolution),
        "--device",
        shard.device,
        "--shard",
        f"{shard.index}/{shard.total}",
    ]
    if args.bpe is not None:
        argv += ["--bpe", str(args.bpe)]
    if args.operating_point is not None:
        argv += ["--operating-point", str(args.operating_point)]
    if args.no_masks:
        argv.append("--no-masks")
    return argv


def records_in(path: Path) -> int:
    """Records in a shard file, without the header line."""
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip()) - 1


def complaints(plan: list[Shard], codes: dict[int, int]) -> list[str]:
    """All problems with the shards: exit codes and record counts."""
    found: list[str] = []
    heads: dict[tuple[Any, ...], list[int]] = {}
    for shard in plan:
        code = codes.get(shard.index, -1)
        if code != 0:
            found.append(f"shard {shard.index} ({shard.device}): exit code {code}")
        if not shard.out.exists():
            found.append(f"shard {shard.index}: {shard.out} is missing")
            continue
        try:
            head = json.loads(shard.out.read_text(encoding="utf-8").split("\n", 1)[0])
        except (ValueError, OSError) as problem:
            found.append(f"shard {shard.index}: header unreadable ({problem})")
            continue
        if head.get("record") != "header":
            found.append(f"shard {shard.index}: the first line is not a header")
            continue
        heads.setdefault(_provenance(head), []).append(shard.index)
        written = records_in(shard.out)
        if written != shard.expected:
            found.append(
                f"shard {shard.index}: {written} records instead of {shard.expected} "
                "(aborted or overwritten)"
            )
    if len(heads) > 1:
        groups = " vs ".join(str(sorted(indices)) for indices in heads.values())
        found.append(f"different operating points or checkpoints: {groups}")
    return found


def fan_out(args: Any, images: list[Path]) -> int:
    """Start all shards, wait for them and check each one.

    Several shards per GPU help because the per-mask CPU work is the bottleneck. Each shard
    holds its own model copy (about 7 GiB).
    """
    plan = shard_plan(images, args.devices, args.per_device, args.out)
    print(
        f"{len(plan)} shards over {len(args.devices)} devices "
        f"({args.per_device} per device), {len(images)} images"
    )
    running: dict[int, Any] = {}
    logs: dict[int, Any] = {}
    codes: dict[int, int] = {}
    try:
        for shard in plan:
            # One log per shard: sixteen progress counters in one stream hide the reason
            # of a failure.
            handle = shard.out.with_suffix(".log").open("w", encoding="utf-8")
            logs[shard.index] = handle
            running[shard.index] = subprocess.Popen(
                child_argv(args, shard), stdout=handle, stderr=subprocess.STDOUT
            )
        for index, process in running.items():
            codes[index] = process.wait()
    finally:
        for process in running.values():
            if process.poll() is None:
                process.terminate()
        for handle in logs.values():
            handle.close()

    problems = complaints(plan, codes)
    total = sum(records_in(shard.out) for shard in plan if shard.out.exists())
    print(f"{total} records in {len(plan)} shards")
    if problems:
        print(f"{len(problems)} problems:")
        for line in problems:
            print(f"  {line}")
        print("Each shard's log lies next to its file as .log")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SAM3 detections for every image under a directory, as JSONL"
    )
    parser.add_argument("--images", type=Path, required=True, help="directory with images")
    parser.add_argument("--out", type=Path, required=True, help="output JSONL")
    parser.add_argument("--checkpoint", type=Path, required=True, help="SAM3 weights")
    parser.add_argument(
        "--bpe",
        type=Path,
        default=None,
        help="BPE vocabulary of the text encoder; default: the one of the SAM3 source tree",
    )
    parser.add_argument("--resolution", type=int, default=RESOLUTION)
    parser.add_argument(
        "--operating-point",
        type=Path,
        default=None,
        metavar="SAM3_REF_JSON",
        help="thresholds per superclass and resolution from a bundle's sam3.ref.json; "
        "default: enaible2_core.sam3.detector.DEFAULT_OPERATING_POINT",
    )
    parser.add_argument("--device", default="cuda:0", help="GPU for an in-process run")
    parser.add_argument(
        "--shard", default=None, metavar="I/N", help="only every N-th image from offset I"
    )
    parser.add_argument(
        "--devices",
        default=None,
        metavar="cuda:0,cuda:1",
        help="GPUs for a distributed run: this call starts --per-device shard processes "
        "per GPU and checks them afterwards",
    )
    parser.add_argument(
        "--per-device", type=int, default=4, help="shards per GPU, only with --devices"
    )
    parser.add_argument("--no-masks", action="store_true", help="write boxes only")
    args = parser.parse_args(argv)

    if args.shard and args.devices:
        print("--shard and --devices exclude each other")
        return 1
    args.devices = (
        [name.strip() for name in args.devices.split(",") if name.strip()] if args.devices else []
    )
    for path in (args.images, args.checkpoint):
        if not path.exists():
            print(f"missing: {path}")
            return 1
    # Before the detector: a missing target directory should not fail the run after the
    # weights have been loaded.
    args.out.parent.mkdir(parents=True, exist_ok=True)

    try:
        point = point_from_ref(args.operating_point)
    except (OSError, ValueError, KeyError) as error:
        print(f"operating point unreadable: {error}")
        return 1
    if args.operating_point is not None:
        if args.resolution not in (RESOLUTION, point.resolution):
            print(f"--resolution {args.resolution} contradicts the bundle ({point.resolution})")
            return 1
        args.resolution = point.resolution
    else:
        point = OperatingPoint(resolution=args.resolution)

    images = sorted(
        path for path in args.images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        print(f"no images under {args.images}")
        return 1
    if args.devices:
        # The distributor loads no weights; every shard does that for itself.
        return fan_out(args, images)
    if args.shard:
        offset, _, total = args.shard.partition("/")
        try:
            index, count = int(offset), int(total)
        except ValueError:
            print(f"invalid shard {args.shard!r}: expected I/N")
            return 1
        if not 0 <= index < count:
            print(f"invalid shard {args.shard!r}: expected 0 <= I < N")
            return 1
        images = images[index::count]
        print(f"shard {index} of {count}: {len(images)} images")
    if not images:
        print(f"empty selection: {args.shard or 'all'} of {args.images}")
        return 1

    from enaible2_core.sam3 import isolated

    with isolated():
        return _detect_all(args, point, images)


def _detect_all(args: Any, point: OperatingPoint, images: list[Path]) -> int:
    from enaible2_core.sam3 import Sam3Detector
    from enaible2_core.sam3.source import bpe_vocab_path
    from PIL import Image

    detector = Sam3Detector(
        checkpoint_path=args.checkpoint,
        bpe_path=args.bpe or bpe_vocab_path(),
        device=args.device,
        resolution=point.resolution,
        confidence_threshold=point.confidence_by_prompt(),
        nms_iou_thresh=point.nms_by_prompt(),
        categories=[prompt for _, prompt in point.prompts],
    )
    # About twenty progress lines per run: a stall watchdog that looks at the log needs
    # to see movement even for a small shard.
    interval = max(1, min(500, len(images) // 20))

    written = detections = empty = 0
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(header(args.checkpoint, point), ensure_ascii=False) + "\n")
        for path in images:
            found = detector.detect(Image.open(path))
            # An image without detections is written as such: a missing record would look
            # the same as an empty image.
            record: dict[str, Any] = {
                "file_name": str(path.relative_to(args.images)),
                "detections": [
                    {
                        "box_xywh": list(entry.box_xywh),
                        "score": entry.score,
                        "superclass": entry.superclass,
                        **({} if args.no_masks else {"mask": encode_mask(entry.mask)}),
                    }
                    for entry in found
                ],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            detections += len(found)
            empty += not found
            if written % interval == 0:
                print(f"  {written}/{len(images)} images, {detections} detections", flush=True)

    print(f"{written} images, {detections} detections, {empty} without any")
    print(f"operating point, resolution {point.resolution}:")
    for name, entry in point.superclasses:
        print(f"  {name:8} conf {entry.confidence} / NMS {entry.nms_iou}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
