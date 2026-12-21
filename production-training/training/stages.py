"""The job stages: titles, default durations and output checks.

A stage is done when its .done.json marker exists and its outputs are readable. The
checks are cheap (headers and ZIP directories, no model loading) and run at every start.
"""

from __future__ import annotations

import json
import math
import os
import stat
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training.commands import find_blob
from training.spec import STAGE_ORDER, JobSpec, Layout, read_json


@dataclass(frozen=True)
class Part:
    """A piece of a stage's duration with its own default and measured rate.

    Training has two parts, the epochs and the fixed work after them, so changing the
    number of epochs only affects one of them.
    """

    key: str  # measured rates are stored under this key; change it when the unit changes
    fixed_s: float
    per_unit_s: float
    unit: str = ""

    def units(self, spec: JobSpec) -> float:
        if self.unit == "image":
            return float(spec.corpus.train_scenes)
        if self.unit == "image_epoch":
            return float(spec.corpus.train_scenes * spec.epochs)
        if self.unit == "cal":
            return float(spec.corpus.cal_scenes)
        if self.unit == "scene":
            return expected_new_scenes(spec)
        return 1.0

    def default_for(self, units: float) -> float:
        return self.fixed_s + self.per_unit_s * units

    def default_s(self, spec: JobSpec) -> float:
        return self.default_for(self.units(spec))

    def plausible(self, seconds: float, units: float) -> bool:
        """Within PLAUSIBLE_FACTOR of the default; anything further off is a measuring error."""
        expected = self.default_for(units)
        return units > 0 and expected > 0 and 1 / PLAUSIBLE_FACTOR <= seconds / expected <= PLAUSIBLE_FACTOR


PLAUSIBLE_FACTOR = 2.0


@dataclass(frozen=True)
class StageDef:
    name: str
    title: str
    parts: tuple[Part, ...]

    def default_s(self, spec: JobSpec) -> float:
        return sum(part.default_s(spec) for part in self.parts)


SCENES_PER_CLASS_SHARE = 5.1  # new scenes per changed class, in multiples of its corpus share


def expected_new_scenes(spec: JobSpec) -> float:
    """Estimated number of scenes the corpus update will render and annotate."""
    total = float(spec.corpus.train_scenes + spec.corpus.cal_scenes)
    if spec.base is None:
        return total
    changed = max(1, len(spec.new_class_ids))
    columns = max(1, len(spec.class_order))
    return min(total, SCENES_PER_CLASS_SHARE * changed * total / columns)


def measured_units(part: Part, spec: JobSpec, layout: Layout) -> float:
    """Units a finished part actually processed; for the corpus, the scenes SAM3 saw."""
    if part.unit == "scene":
        job = read_json(layout.corpus_result).get("job")
        found = job.get("sam3_scenes") if isinstance(job, dict) else None
        if isinstance(found, int | float) and found > 0:
            return float(found)
    return part.units(spec)


def train_progress(layout: Layout) -> dict[str, Any] | None:
    return read_json(layout.train_progress) or None


def measurements(name: str, spec: JobSpec, layout: Layout, seconds: float) -> list[tuple[Part, float, float]]:
    """(part, seconds, units) for a stage that ran in one go.

    Training is split into epochs and the rest using its progress file; without a complete
    progress file nothing is measured.
    """
    definition = STAGES[name]
    if name != "train":
        return [(part, seconds, measured_units(part, spec, layout)) for part in definition.parts]
    progress = train_progress(layout)
    try:
        epochs = (
            [float(s) for s in progress["epoch_seconds"]] if progress and progress.get("fit_done") else []
        )
    except (TypeError, ValueError, KeyError):
        epochs = []
    if len(epochs) != spec.epochs or not 0 < sum(epochs) < seconds:
        return []
    epoch_part, rest_part = definition.parts
    scenes = float(spec.corpus.train_scenes)
    return [(epoch_part, sum(epochs), scenes * len(epochs)), (rest_part, seconds - sum(epochs), scenes)]


def corpus_stage(cores: int) -> StageDef:
    # Per scene: generator 0.46 s per core, SAM3 about 9.2 images/s with four shards.
    return StageDef(
        "corpus",
        "Corpus update",
        (Part("corpus.sam3_scene", 120.0, 0.46 / cores + 1 / 9.2, "scene"),),
    )


# Defaults measured on an RTX 5090 with a 16-core CPU. They are also the lower bound of
# every estimate.
STAGES: dict[str, StageDef] = {
    s.name: s
    for s in (
        StageDef("preflight", "Preflight", (Part("preflight", 30.0, 0.0),)),
        StageDef("sprites", "Sprites", (Part("sprites", 30.0, 0.0),)),
        corpus_stage(min(16, max(1, (os.cpu_count() or 2) - 1))),
        # Epochs with validation, then EMA evaluation, prototypes and checks.
        StageDef(
            "train",
            "Training",
            (
                Part("train.epoch", 0.0, 0.0286, "image_epoch"),
                Part("train.rest", 600.0, 0.0485, "image"),
            ),
        ),
        StageDef("synth_logits", "Synthetic logits", (Part("synth_logits", 60.0, 0.01, "cal"),)),
        StageDef("pool_fit", "Pool fit", (Part("pool_fit", 90.0, 0.0),)),
        StageDef("evaluate", "Checks and class report", (Part("evaluate", 200.0, 0.0),)),
        StageDef("bundle", "Candidate bundle", (Part("bundle", 30.0, 0.0),)),
    )
}
assert tuple(STAGES) == STAGE_ORDER


# -- file checks: None if readable, else the reason ----------------------------------


def file_problem(path: Path) -> str | None:
    try:
        status = path.stat()
    except OSError:
        return f"{path.name} is missing"
    if not stat.S_ISREG(status.st_mode):
        return f"{path.name} is not a file"
    return None if status.st_size > 0 else f"{path.name} is empty"


def json_problem(path: Path) -> str | None:
    problem = file_problem(path)
    if problem:
        return problem
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return f"{path.name} is unreadable ({type(error).__name__})"
    return None


_TAIL_BYTES = 1 << 20


def jsonl_problem(path: Path, *, records: int | None = None, header: bool = False) -> str | None:
    """Complete JSON lines file, optionally with a header line and an exact record count."""
    problem = file_problem(path)
    if problem:
        return problem
    try:
        with path.open("rb") as handle:
            first = handle.readline()
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - _TAIL_BYTES))
            tail = handle.read()
            lines = 0
            if records is not None:
                handle.seek(0)
                while block := handle.read(_TAIL_BYTES):
                    lines += block.count(b"\n")
    except OSError as error:
        return f"{path.name} is unreadable ({error})"
    if not tail.endswith(b"\n"):
        return f"{path.name} ends in the middle of a line (truncated)"
    last = tail.rstrip(b"\n").rsplit(b"\n", 1)[-1]
    try:
        json.loads(last)
        head = json.loads(first) if header else None
    except ValueError:
        return f"{path.name}: a line is not JSON (truncated?)"
    if header and not (isinstance(head, dict) and head.get("record") == "header"):
        return f"{path.name}: first line is not a header"
    if records is not None and lines - (1 if header else 0) != records:
        return f"{path.name}: {lines - (1 if header else 0)} records instead of {records}"
    return None


def zip_problem(path: Path, *, member: str | None = None) -> str | None:
    """Readable as ZIP (torch blob, .npz); only the central directory is read."""
    problem = file_problem(path)
    if problem:
        return problem
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
    except (OSError, zipfile.BadZipFile, ValueError) as error:
        return f"{path.name} is unreadable ({type(error).__name__})"
    if not names:
        return f"{path.name} is an empty archive"
    if member is not None and not any(name.endswith(member) for name in names):
        return f"{path.name} has no {member}"
    return None


def npy_problem(path: Path) -> str | None:
    """Readable .npy header and a file size that matches shape and dtype."""
    import numpy as np

    problem = file_problem(path)
    if problem:
        return problem
    try:
        with path.open("rb") as handle:
            version = np.lib.format.read_magic(handle)
            if version not in ((1, 0), (2, 0)):
                return None
            reader = (
                np.lib.format.read_array_header_1_0
                if version == (1, 0)
                else np.lib.format.read_array_header_2_0
            )
            shape, _fortran, dtype = reader(handle)
            start = handle.tell()
        if not dtype.hasobject:
            needed = start + math.prod(shape) * dtype.itemsize
            if path.stat().st_size < needed:
                return f"{path.name} is truncated ({path.stat().st_size} instead of {needed} bytes)"
    except (OSError, ValueError) as error:
        return f"{path.name} is unreadable ({error})"
    return None


# -- stage checks: None if complete, else the reason ----------------------------------


def _check_preflight(spec: JobSpec, layout: Layout) -> str | None:
    report = read_json(layout.preflight_report)
    return None if report.get("ok") is True else "preflight report missing or failed"


def _read_list(path: Path) -> list[dict[str, object]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [entry for entry in payload if isinstance(entry, dict)] if isinstance(payload, list) else []


def _check_sprites(spec: JobSpec, layout: Layout) -> str | None:
    """Every class has records.json; a new class needs at least one sprite."""
    for class_id in spec.new_class_ids:
        directory = layout.sprites_dir / str(class_id)
        if json_problem(directory / "records.json"):
            return f"class {class_id}: records.json missing"
        records = _read_list(directory / "records.json")
        if not records and spec.mode(class_id) == "new":
            return f"class {class_id}: no sprites"
        for record in records:
            if file_problem(directory / str(record.get("file", ""))):
                return f"class {class_id}: sprite {record.get('file')} missing or empty"
    return None


def corpus_problem(spec: JobSpec, layout: Layout) -> str | None:
    result = read_json(layout.corpus_result)
    if not isinstance(result.get("version"), int):
        return "corpus result (result.json) missing"
    if spec.fake or layout.corpus_store is None:
        return None
    version = layout.corpus_dir()
    for split in ("train", "cal"):
        problem = jsonl_problem(version / "index" / split / "instances.jsonl")
        if problem:
            return f"corpus v{result['version']} {split}: {problem}"
    return None


def _check_train(spec: JobSpec, layout: Layout) -> str | None:
    blob = find_blob(layout.model_run(spec))
    if blob is None:
        return "no classifier blob in the training run" + (" (EMA)" if spec.ema_decay else "")
    problem = file_problem(blob) if spec.fake else zip_problem(blob, member="data.pkl")
    if problem:
        return f"blob: {problem}"
    return json_problem(layout.train_run / "summary.json")


def _check_synth_logits(spec: JobSpec, layout: Layout) -> str | None:
    if not spec.fake:
        problem = json_problem(layout.synth_meta)
        if problem:
            return problem
    prefix = layout.synth_prefix
    for suffix in ("ids", "logits", "truth"):
        problem = npy_problem(prefix.with_name(f"{prefix.name}-{suffix}.npy"))
        if problem:
            return problem
    return None


def _check_pool_fit(spec: JobSpec, layout: Layout) -> str | None:
    problem = zip_problem(layout.pool_dir / "evidence-synth.npz") or json_problem(
        layout.pool_dir / "pool_policy.json"
    )
    if problem:
        return problem
    status = read_json(layout.pool_dir / "pool_fit_report.json").get("status")
    return None if status == "ok" else f"pool fit report says {status!r}"


def _check_evaluate(spec: JobSpec, layout: Layout) -> str | None:
    if not read_json(layout.gates_file):
        return "gates.json missing"
    if not read_json(layout.metrics_file):
        return "metrics.json missing"
    return None


def _check_bundle(spec: JobSpec, layout: Layout) -> str | None:
    result = read_json(layout.bundle_result)
    bundle_id = result.get("bundle_id")
    registry = result.get("registry")
    if not bundle_id or not registry:
        return "result.json missing"
    if json_problem(Path(str(registry)) / "bundles" / str(bundle_id) / "manifest.json"):
        return f"bundle {bundle_id} is not (readably) in the registry"
    return None


CHECKS: dict[str, Callable[[JobSpec, Layout], str | None]] = {
    "preflight": _check_preflight,
    "sprites": _check_sprites,
    "corpus": corpus_problem,
    "train": _check_train,
    "synth_logits": _check_synth_logits,
    "pool_fit": _check_pool_fit,
    "evaluate": _check_evaluate,
    "bundle": _check_bundle,
}


def output_problem(stage: str, spec: JobSpec, layout: Layout) -> str | None:
    try:
        return CHECKS[stage](spec, layout)
    except Exception as error:  # a half-written file means not done
        return f"check failed: {error}"


def is_done(stage: str, spec: JobSpec, layout: Layout) -> bool:
    return layout.marker(stage).is_file() and output_problem(stage, spec, layout) is None
