"""The two expensive steps of a corpus update, rendering and SAM3, behind protocols so the
tests can replace them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from enaible2_train.datagen.run import PlannedScene


class Generator(Protocol):
    def generate(self, plan: Sequence[PlannedScene], out: Path) -> list[dict[str, Any]]:
        """Write scenes to `out/images` and `out/_scene`; return their descriptions."""


class Detector(Protocol):
    def detect(self, images: Path, files: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        """Detections per image file (`box_xywh`, `score`)."""


class DatagenGenerator:
    """`datagen.run.generate_plan` with the station corpus configuration."""

    def __init__(self, root: Path, *, workers: int = 1, class_balanced: bool = True) -> None:
        from enaible2_train.datagen.run import generator_config

        self.root = root
        self.workers = workers
        self.config = generator_config(class_balanced=class_balanced)

    def generate(self, plan: Sequence[PlannedScene], out: Path) -> list[dict[str, Any]]:
        from enaible2_train.datagen.run import generate_plan

        return generate_plan(self.root, out, plan, base=self.config, workers=self.workers)


class Sam3Detector:
    """SAM3 as a subprocess over the new images of a job, hard-linked into a staging directory.

    On a CUDA out-of-memory the finished images are kept and the rest runs again with one
    shard per GPU less, down to one. Any other failure stops the update.
    """

    def __init__(
        self,
        work: Path,
        *,
        checkpoint: Path,
        devices: str = "cuda:0",
        per_device: int = 4,
        operating_point: Path | None = None,
        python: str = sys.executable,
        stream: bool = False,
    ) -> None:
        self.work = work
        self.checkpoint = checkpoint
        self.devices = devices
        self.per_device = per_device
        self.operating_point = operating_point
        """The bundle's `sam3.ref.json`, so the corpus is annotated the way the station
        detects; `None` uses the default operating point."""
        self.python = python
        self.stream = stream
        """Pass the SAM3 output through instead of only into `sam3.log`, so a stall
        watchdog reading the job log sees progress."""
        self.calls = 0

    def detect(self, images: Path, files: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        self.calls += 1
        found: dict[str, list[dict[str, Any]]] = {}
        todo = list(files)
        attempt = 0
        while True:
            name = f"sam3-{self.calls:02d}" + (f"-r{attempt}" if attempt else "")
            stage, code = self._run(self.work / name, images, todo)
            found.update(read_detections(stage.glob("detections*.jsonl"), tolerant=code != 0))
            todo = [f for f in todo if f not in found]
            if code == 0:
                if todo:
                    raise RuntimeError(
                        f"sam3_infer left {len(todo)} images without a result, see {stage}"
                    )
                return {f: found[f] for f in files}
            if not out_of_memory(stage) or self.per_device <= 1:
                raise RuntimeError(f"sam3_infer exited with {code}, see {stage}")
            self.per_device -= 1
            attempt += 1
            print(
                f"SAM3: out of GPU memory; {len(todo)} open images again with "
                f"{self.per_device} shards per GPU ({len(files) - len(todo)} done)",
                flush=True,
            )

    def _run(self, stage: Path, images: Path, files: Sequence[str]) -> tuple[Path, int]:
        (stage / "images").mkdir(parents=True, exist_ok=False)
        for name in files:
            os.link(images / name, stage / "images" / name)
        out = stage / "detections.jsonl"
        command = [
            self.python, "-m", "enaible2_train.data.sam3_infer",
            "--images", str(stage / "images"), "--checkpoint", str(self.checkpoint),
            "--devices", self.devices, "--per-device", str(self.per_device),
            "--no-masks", "--out", str(out),
        ]  # fmt: skip
        if self.operating_point is not None:
            command += ["--operating-point", str(self.operating_point)]
        if self.stream:
            sys.stdout.flush()
            code = subprocess.call(command)
        else:
            with (stage / "sam3.log").open("w") as handle:
                code = subprocess.call(command, stdout=handle, stderr=subprocess.STDOUT)
        return stage, code


OUT_OF_MEMORY = ("CUDA out of memory", "OutOfMemoryError", "CUDA error: out of memory")
"""How a shard log shows that the GPU ran out of memory (torch, CUDA runtime)."""


def out_of_memory(stage: Path) -> bool:
    """Whether a shard log (`detections-<i>.log`) reports a CUDA OOM."""
    for log in stage.glob("*.log"):
        try:
            text = log.read_text(errors="replace")
        except OSError:
            continue
        if any(marker in text for marker in OUT_OF_MEMORY):
            return True
    return False


def read_detections(paths: Any, *, tolerant: bool = False) -> dict[str, list[dict[str, Any]]]:
    """All shards of a detection run without header lines. `tolerant` skips torn lines."""
    found: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(paths):
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if tolerant:
                    continue
                raise
            if "file_name" not in record:
                continue
            found[str(record["file_name"])] = list(record["detections"])
    return found
