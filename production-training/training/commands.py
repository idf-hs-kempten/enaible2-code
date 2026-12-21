"""Command lines of every stage, as pure functions.

The ML stages run as `python -m enaible2_train...` in the train environment
(PTRAIN_STAGE_PYTHON, cwd PTRAIN_STAGE_ROOT). The bookkeeping stages run as
`python -m training.internal`. tests/test_commands.py pins the exact argv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from training.settings import SERVICE_ROOT, Settings
from training.spec import JobSpec, Layout

GPU_STAGES = frozenset({"train", "synth_logits"})

EXPERIMENT = "station-full"  # training from ImageNet
EXPERIMENT_ANCHOR = "station-anchor"  # continuing from the factory bundle


def experiment_for(spec: JobSpec) -> str:
    return EXPERIMENT_ANCHOR if spec.anchor is not None else EXPERIMENT


TRAIN_MODULE = "enaible2_train.training.run"
CLASS_REPORT_MODULE = "enaible2_train.evaluation.class_report"
SYNTH_LOGITS_MODULE = "enaible2_train.bag.synth_logits"
POOL_FIT_MODULE = "enaible2_train.bag.policy_fit"
CORPUS_MODULE = "enaible2_train.corpus.station"
SAM3_MODULE = "enaible2_train.data.sam3_infer"  # started by the corpus update
SPRITE_MODULES = ("enaible2_core.assets.cutout", "enaible2_train.datagen.qc")
# Every module a stage starts or imports; the preflight checks they exist.
STAGE_MODULES = (
    CORPUS_MODULE,
    SAM3_MODULE,
    TRAIN_MODULE,
    SYNTH_LOGITS_MODULE,
    POOL_FIT_MODULE,
    CLASS_REPORT_MODULE,
    *SPRITE_MODULES,
)

SYNTH_HOLDOUT = "synth-holdout"
EVAL_BAGS = "eval-bags"
EVAL_PART = "dev"


@dataclass(frozen=True)
class Command:
    argv: tuple[str, ...]
    cwd: Path
    env: dict[str, str] = field(default_factory=dict)
    label: str = ""
    gpu: bool = False
    optional: bool = False  # a failure is logged, the stage continues

    def __str__(self) -> str:
        return " ".join(self.argv)


def offline_environment(settings: Settings) -> dict[str, str]:
    """Environment of every stage: caches in the volume, no hub access, no tracking."""
    cache = settings.cache_dir
    return {
        "ENAIBLE_TRACKING": "off",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HOME": str(cache / "huggingface"),
        "TORCH_HOME": os.environ.get("TORCH_HOME", str(cache / "torch")),
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "MPLBACKEND": "Agg",
        "ENAIBLE_CODE_COMMIT": settings.code_commit,
        "HYDRA_FULL_ERROR": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _internal(settings: Settings, layout: Layout, action: str, *extra: str) -> Command:
    existing = os.environ.get("PYTHONPATH", "")
    return Command(
        argv=(
            settings.stage_python(),
            "-m",
            "training.internal",
            action,
            "--job-dir",
            str(layout.job_dir),
            *extra,
        ),
        cwd=SERVICE_ROOT,
        env={"PYTHONPATH": str(SERVICE_ROOT) + (os.pathsep + existing if existing else "")},
        label=action,
    )


def _stage(settings: Settings, *argv: str, label: str = "", **extra: str) -> Command:
    return Command(
        argv=(settings.stage_interpreter, *argv),
        cwd=settings.stage_root,
        env=dict(extra),
        label=label,
    )


def _fake(settings: Settings, layout: Layout, stage: str, *extra: str) -> Command:
    command = _internal(settings, layout, "fake", "--stage", stage, *extra)
    return Command(command.argv, command.cwd, command.env, label=f"fake {stage}")


def superclass_args(spec: JobSpec) -> list[str]:
    argv: list[str] = []
    for class_id, name in sorted(spec.superclasses.items(), key=lambda item: int(item[0])):
        argv += ["--superclass", f"{class_id}={name}"]
    return argv


def workers() -> int:
    return max(1, min(16, (os.cpu_count() or 2) - 1))


def find_blob(run_dir: Path) -> Path | None:
    """The classifier blob directly in `run_dir` (not recursive, run/ema has its own)."""
    if not run_dir.is_dir():
        return None
    candidates = sorted(p for p in run_dir.glob("*-classifier-*.pt") if p.is_file())
    return candidates[0] if candidates else None


def _blob_or_placeholder(spec: JobSpec, layout: Layout) -> str:
    run = layout.model_run(spec)
    blob = find_blob(run)
    return str(blob) if blob else str(run / "<missing blob>")


def eval_split(layout: Layout) -> Path:
    return layout.overlay_datasets / "splits" / f"{EVAL_BAGS}.json"


# -- stages -----------------------------------------------------------------------------


def preflight(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    return [_internal(settings, layout, "preflight")]


def sprites(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    if spec.fake:
        return [_fake(settings, layout, "sprites", "--class-id", str(c)) for c in spec.new_class_ids]
    return [_internal(settings, layout, "sprites")]


def corpus(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    """Build the job's asset tree, then update the persistent corpus."""
    overlay = _internal(settings, layout, "overlay")
    if spec.fake:
        return [overlay, _fake(settings, layout, "corpus")]
    params = spec.corpus
    argv = [
        "-m", CORPUS_MODULE,
        "--store", str(settings.corpus_dir),
        "--root", str(layout.root),
        "--classes", *(str(c) for c in spec.class_order),
        "--train", str(params.train_scenes),
        "--cal", str(params.cal_scenes),
        "--seed", str(spec.seed),
        "--sam3-checkpoint", spec.sam3.checkpoint if spec.sam3 else "<missing SAM3 checkpoint>",
        "--operating-point", str(layout.sam3_file),
        *superclass_args(spec),
        "--devices", "cuda:0",
        "--per-device", str(spec.sam3_per_device),
        "--half-life", repr(params.half_life),
        "--floor", repr(params.floor),
        "--margin", repr(params.margin),
        "--budget", str(params.budget),
        "--rerun-gap", repr(params.rerun_gap),
        "--rerun-min", str(params.rerun_min),
        "--rebuild-share", repr(params.rebuild_share),
        "--discard-stale",
        "--result", str(layout.corpus_result),
    ]  # fmt: skip
    if settings.datagen_workers:
        argv += ["--workers", str(settings.datagen_workers)]
    return [overlay, replace(_stage(settings, *argv, label="corpus update"), gpu=True)]


def _quoted(value: object) -> str:
    return "null" if value is None else "'" + str(value).replace("\\", "\\\\").replace("'", "\\'") + "'"


def _hydra_dict(entry: dict[str, object]) -> str:
    return "{" + ",".join(f"{key}:{_quoted(value)}" for key, value in entry.items()) + "}"


def eval_sets(spec: JobSpec, layout: Layout, settings: Settings) -> list[dict[str, object]]:
    """Evaluation sets of the training; the first one selects the epoch.

    That is the real set if there is one, otherwise the synthetic holdout.
    """
    version = layout.corpus_dir(settings.corpus_dir)
    holdout: dict[str, object] = {
        "name": SYNTH_HOLDOUT,
        "kind": "instances",
        "dataset": version / "index" / "cal",
        "version": version.name,
        "split": version / "splits" / "cal",
        "split_part": "train",
        "images": version / "images",
        "annotations": None,
    }
    if not spec.eval_bags:
        return [holdout]
    root = Path(spec.eval_bags)
    real: dict[str, object] = {
        "name": EVAL_BAGS,
        "kind": "instances",
        "dataset": root,
        "version": "v1",
        "split": eval_split(layout).with_suffix(""),
        "split_part": EVAL_PART,
        "images": root / "images",
        "annotations": None,
    }
    return [real, holdout]


def optim_overrides(spec: JobSpec) -> list[str]:
    """The job's epochs; a run of one epoch gets no warmup. The preflight checks the result."""
    return [f"optim.epochs={spec.epochs}", *(["optim.warmup_epochs=0"] if spec.epochs <= 1 else [])]


def train_overrides(spec: JobSpec, layout: Layout, settings: Settings) -> list[str]:
    """Hydra overrides for the training.

    The column order is explicit, so every existing column keeps its meaning.
    """
    order = ",".join(str(c) for c in spec.class_order)
    version = layout.corpus_dir(settings.corpus_dir)
    sets = eval_sets(spec, layout, settings)
    selection = sets[0]
    return [
        f"+experiment={experiment_for(spec)}",
        *([f"extend.from_blob={spec.anchor.classifier}"] if spec.anchor is not None else []),
        f"data.class_ids=[{order}]",
        f"data.dataset={version / 'index' / 'train'}",
        f"data.dataset_version={version.name}",
        f"data.split={version / 'splits' / 'train'}",
        "data.train_fraction=1.0",
        f"paths.images={version / 'images'}",
        "paths.annotations=null",
        *(
            f"evaluate_on.{key}={_quoted(selection[key])}"
            for key in ("dataset", "split", "split_part", "images")
        ),
        "evaluate_on.annotations=null",
        "eval_sets=[" + ",".join(_hydra_dict(entry) for entry in sets) + "]",
        *optim_overrides(spec),
        *([f"model.ema_decay={spec.ema_decay!r}"] if spec.ema_decay else []),
        f"hydra.run.dir={layout.train_run}",
        *settings.train_overrides,
    ]


def train(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    """One resumable process: the same call continues from checkpoints/last.ckpt."""
    if spec.fake:
        return [_fake(settings, layout, "train")]
    return [
        _stage(
            settings,
            "-m",
            TRAIN_MODULE,
            *train_overrides(spec, layout, settings),
            label="training",
            ENAIBLE_DATASETS=str(layout.overlay_datasets),
            STATION_JOB_DIR=str(layout.job_dir),
            ENAIBLE_PROGRESS_FILE=str(layout.train_progress),
        )
    ]


def synth_logits(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    """Logits of the shipped model on the calibration corpus, at the generator boxes."""
    if spec.fake:
        return [_fake(settings, layout, "synth_logits")]
    version = layout.corpus_dir(settings.corpus_dir)
    return [
        _stage(
            settings,
            "-m",
            SYNTH_LOGITS_MODULE,
            "--checkpoint",
            _blob_or_placeholder(spec, layout),
            "--instances",
            str(version / "index" / "cal" / "instances.jsonl"),
            "--images-root",
            str(version / "images"),
            "--box-source",
            "truth",
            "--out",
            str(layout.synth_prefix),
            "--device",
            "cuda:0",
            "--batch-size",
            "64",
            "--workers",
            str(workers()),
            label="synthetic logits",
        )
    ]


def _thresholds(spec: JobSpec) -> list[str]:
    given = [
        (flag, value)
        for flag, value in (("--accept-at", spec.pool.accept_at), ("--final-at", spec.pool.final_at))
        if value is not None
    ]
    if not given:
        return ["--fit-thresholds"]
    return [part for flag, value in given for part in (flag, repr(value))]


def pool_fit(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    """Fit the evidence pool on the calibration corpus, and measure on the real set if any."""
    if spec.fake:
        return [_fake(settings, layout, "pool_fit")]
    argv = [
        "-m", POOL_FIT_MODULE,
        "--checkpoint", _blob_or_placeholder(spec, layout),
        "--synth-logits", str(layout.synth_prefix),
        "--synth-instances", str(layout.corpus_dir(settings.corpus_dir) / "index" / "cal" / "instances.jsonl"),
        "--synth-bags", str(spec.corpus.cal_scenes),
        "--allow-fewer-bags",
        "--seed", "42",
        "--faulty-per-bag", "8",
        "--w-out", repr(spec.pool.w_out),
        "--accept-target", repr(spec.pool.accept_target),
        "--final-target", repr(spec.pool.final_target),
        *_thresholds(spec),
    ]  # fmt: skip
    if spec.eval_bags:
        root = Path(spec.eval_bags)
        argv += [
            "--real-run", str(layout.model_run(spec)),
            "--units", str(root / "units.jsonl"),
            "--real-instances", str(root / "instances.jsonl"),
        ]  # fmt: skip
    argv += ["--warn-only", "--workers", str(workers()), "--out", str(layout.pool_dir)]
    return [_stage(settings, *argv, label="pool fit", ENAIBLE_DATASETS=str(layout.overlay_datasets))]


def base_class_report(spec: JobSpec, layout: Layout, settings: Settings) -> Command | None:
    """Class report of the base bundle on the candidate's sets, for a fair comparison."""
    if spec.base is None:
        return None
    if spec.fake:
        command = _fake(settings, layout, "base_class_report")
    else:
        argv = [
            "-m", CLASS_REPORT_MODULE,
            "--blob", spec.base.classifier,
            "--out", str(layout.base_class_report),
            "--classes", str(layout.classes_file),
        ]  # fmt: skip
        for entry in eval_sets(spec, layout, settings):
            argv += [
                "--eval", str(entry["name"]),
                "--instances", str(Path(str(entry["dataset"])) / "instances.jsonl"),
                "--images-root", str(entry["images"]),
            ]  # fmt: skip
            if entry["name"] == SYNTH_HOLDOUT:
                argv += ["--box-source", "sam3"]
            else:
                argv += ["--split", f"{entry['split']}.json", "--split-part", str(entry["split_part"])]
        argv += ["--device", "cuda:0", "--batch-size", "64", "--workers", str(workers())]
        command = _stage(settings, *argv, ENAIBLE_DATASETS=str(layout.overlay_datasets))
    return Command(
        command.argv, command.cwd, command.env, label="base bundle class report", gpu=True, optional=True
    )


def evaluate(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    report = base_class_report(spec, layout, settings)
    return [*([report] if report is not None else []), _internal(settings, layout, "evaluate")]


def bundle(spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    return [_internal(settings, layout, "bundle")]


BUILDERS = {
    "preflight": preflight,
    "sprites": sprites,
    "corpus": corpus,
    "train": train,
    "synth_logits": synth_logits,
    "pool_fit": pool_fit,
    "evaluate": evaluate,
    "bundle": bundle,
}


def commands_for(stage: str, spec: JobSpec, layout: Layout, settings: Settings) -> list[Command]:
    try:
        builder = BUILDERS[stage]
    except KeyError:
        raise KeyError(f"no stage {stage!r}; known: {sorted(BUILDERS)}") from None
    return builder(spec, layout, settings)
