"""The exact process calls of every stage."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from enaible2_core.bundle import ClassEntry
from training import commands
from training.settings import Settings
from training.spec import BaseBundleRef, CorpusParams, JobSpec, Layout, PoolTargets, Sam3Spec

POINT = {name: {"conf": 0.6, "nms": 0.4} for name in ("screw", "washer", "nut")}
PY = "/opt/train/.venv/bin/python"
ANCHOR = BaseBundleRef(
    bundle_id="20260101-090000_aaaaaaaa",
    classifier="/station/models/bundles/A/classifier.pt",
    class_ids=(0, 1),
    arch="convnext_base",
)


def make_spec(**changes: object) -> JobSpec:
    values: dict[str, object] = {
        "job_id": "job-00000001",
        "created_at": "2026-01-01T10:00:00+00:00",
        "new_classes": (ClassEntry(class_id=78, part_number="100-003"), ClassEntry(class_id=79)),
        "base": BaseBundleRef(
            bundle_id="20260101-100000_bbbbbbbb",
            classifier="/station/models/bundles/B/classifier.pt",
            class_ids=(0, 1, 79),
        ),
        "anchor": ANCHOR,
        "class_modes": {"78": "new", "79": "reteach"},
        "superclasses": {"78": "washer", "79": "screw"},
        "seed": 1234,
        "corpus": CorpusParams(train_scenes=50_700, cal_scenes=10_000),
        "epochs": 5,
        "ema_decay": 0.999,
        "sam3": Sam3Spec(checkpoint="/station/models/sam3/sam3.pt", sha256="sha256:x", operating_point=POINT),
        "images_total": 30,
        "keep_bundles": 10,
    }
    values |= changes
    return JobSpec.model_validate(values)


@pytest.fixture
def real(tmp_path: Path) -> tuple[JobSpec, Layout, Settings]:
    settings = Settings(
        station_root=tmp_path,
        datasets_dir=Path("/station/datasets"),
        captures_dir=Path("/station/data/captures"),
        corpus_dir=Path("/station/corpus"),
        work_dir=Path("/station/work"),
        cache_dir=Path("/station/cache"),
        code_commit="abc123",
    )
    layout = Layout(tmp_path / "jobs" / "job-00000001", settings.corpus_dir)
    layout.corpus_result.parent.mkdir(parents=True)
    layout.corpus_result.write_text(json.dumps({"version": 7}))
    return make_spec(), layout, settings


def value(argv: tuple[str, ...], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def test_ml_stages_run_in_the_train_environment(real: tuple[JobSpec, Layout, Settings]) -> None:
    spec, layout, settings = real
    for stage in commands.BUILDERS:
        for command in commands.commands_for(stage, spec, layout, settings):
            assert command.argv[0] == PY
            if command.argv[2] == "training.internal":
                assert command.cwd != settings.stage_root and "PYTHONPATH" in command.env
            else:
                assert command.argv[2] in commands.STAGE_MODULES and command.cwd == settings.stage_root


def test_the_corpus_update(real: tuple[JobSpec, Layout, Settings]) -> None:
    spec, layout, settings = real
    overlay, update = commands.corpus(spec, layout, settings)
    assert overlay.argv[2:4] == ("training.internal", "overlay")
    assert update.gpu
    assert update.argv == (
        PY, "-m", "enaible2_train.corpus.station",
        "--store", "/station/corpus",
        "--root", str(layout.root),
        "--classes", "0", "1", "79", "78",
        "--train", "50700",
        "--cal", "10000",
        "--seed", "1234",
        "--sam3-checkpoint", "/station/models/sam3/sam3.pt",
        "--operating-point", str(layout.sam3_file),
        "--superclass", "78=washer",
        "--superclass", "79=screw",
        "--devices", "cuda:0",
        "--per-device", "4",
        "--half-life", "2.0",
        "--floor", "0.3",
        "--margin", "0.05",
        "--budget", "10000",
        "--rerun-gap", "0.02",
        "--rerun-min", "1000",
        "--rebuild-share", "0.8",
        "--discard-stale",
        "--result", str(layout.corpus_result),
        "--workers", "16",
    )  # fmt: skip


def holdout(version: str = "/station/corpus/v7") -> str:
    return (
        f"{{name:'synth-holdout',kind:'instances',dataset:'{version}/index/cal',version:'v7',"
        f"split:'{version}/splits/cal',split_part:'train',images:'{version}/images',annotations:null}}"
    )


def test_the_training_continues_from_the_anchor(real: tuple[JobSpec, Layout, Settings]) -> None:
    spec, layout, settings = real
    [command] = commands.train(spec, layout, settings)
    v = "/station/corpus/v7"
    assert command.argv == (
        PY, "-m", "enaible2_train.training.run",
        "+experiment=station-anchor",
        "extend.from_blob=/station/models/bundles/A/classifier.pt",
        "data.class_ids=[0,1,79,78]",
        f"data.dataset={v}/index/train",
        "data.dataset_version=v7",
        f"data.split={v}/splits/train",
        "data.train_fraction=1.0",
        f"paths.images={v}/images",
        "paths.annotations=null",
        f"evaluate_on.dataset='{v}/index/cal'",
        f"evaluate_on.split='{v}/splits/cal'",
        "evaluate_on.split_part='train'",
        f"evaluate_on.images='{v}/images'",
        "evaluate_on.annotations=null",
        f"eval_sets=[{holdout()}]",
        "optim.epochs=5",
        "model.ema_decay=0.999",
        f"hydra.run.dir={layout.train_run}",
    )  # fmt: skip
    assert command.cwd == settings.stage_root
    assert command.env == {
        "ENAIBLE_DATASETS": str(layout.overlay_datasets),
        "STATION_JOB_DIR": str(layout.job_dir),
        "ENAIBLE_PROGRESS_FILE": str(layout.train_progress),
    }


def test_without_an_anchor_the_training_starts_from_imagenet(real: tuple[JobSpec, Layout, Settings]) -> None:
    _, layout, settings = real
    spec = make_spec(anchor=None, base=None, class_modes={"78": "new", "79": "new"}, epochs=1, ema_decay=None)
    argv = commands.train(spec, layout, settings)[0].argv
    assert argv[3] == "+experiment=station-full"
    assert not any(a.startswith("extend.") for a in argv)
    assert "data.class_ids=[78,79]" in argv
    assert "optim.warmup_epochs=0" in argv and not any(a.startswith("model.ema_decay") for a in argv)
    extra = replace(settings, train_overrides=("data.num_workers=4",))
    assert commands.train(spec, layout, extra)[0].argv[-1] == "data.num_workers=4"


def test_an_evaluation_set_selects_the_epoch_and_is_measured_in_the_pool_fit(
    real: tuple[JobSpec, Layout, Settings],
) -> None:
    _, layout, settings = real
    spec = make_spec(eval_bags="/station/datasets/eval_bags")
    argv = commands.train(spec, layout, settings)[0].argv
    split = layout.overlay_datasets / "splits" / "eval-bags"
    assert "evaluate_on.dataset='/station/datasets/eval_bags'" in argv
    assert f"evaluate_on.split='{split}'" in argv and "evaluate_on.split_part='dev'" in argv
    real_set = (
        "{name:'eval-bags',kind:'instances',dataset:'/station/datasets/eval_bags',version:'v1',"
        f"split:'{split}',split_part:'dev',images:'/station/datasets/eval_bags/images',annotations:null}}"
    )
    assert f"eval_sets=[{real_set},{holdout()}]" in argv
    pool = commands.pool_fit(spec, layout, settings)[0].argv
    assert value(pool, "--real-run") == str(layout.model_run(spec))
    assert value(pool, "--units") == "/station/datasets/eval_bags/units.jsonl"
    assert value(pool, "--real-instances") == "/station/datasets/eval_bags/instances.jsonl"
    without = commands.pool_fit(make_spec(), layout, settings)[0].argv
    assert not {"--real-run", "--units", "--real-instances"} & set(without)


def test_logits_and_pool_fit_use_the_ema_blob_on_the_calibration_corpus(
    real: tuple[JobSpec, Layout, Settings],
) -> None:
    spec, layout, settings = real
    run = layout.model_run(spec)
    assert run == layout.train_run / "ema"
    run.mkdir(parents=True)
    blob = str(run / "convnext_base-classifier-aabb.pt")
    (run / "convnext_base-classifier-aabb.pt").write_bytes(b"x")
    [logits] = commands.synth_logits(spec, layout, settings)
    assert logits.argv == (
        PY, "-m", "enaible2_train.bag.synth_logits",
        "--checkpoint", blob,
        "--instances", "/station/corpus/v7/index/cal/instances.jsonl",
        "--images-root", "/station/corpus/v7/images",
        "--box-source", "truth",
        "--out", str(layout.synth_prefix),
        "--device", "cuda:0",
        "--batch-size", "64",
        "--workers", str(commands.workers()),
    )  # fmt: skip
    [pool] = commands.pool_fit(spec, layout, settings)
    assert pool.argv == (
        PY, "-m", "enaible2_train.bag.policy_fit",
        "--checkpoint", blob,
        "--synth-logits", str(layout.synth_prefix),
        "--synth-instances", "/station/corpus/v7/index/cal/instances.jsonl",
        "--synth-bags", "10000",
        "--allow-fewer-bags",
        "--seed", "42",
        "--faulty-per-bag", "8",
        "--w-out", "0.01",
        "--accept-target", "0.00025",
        "--final-target", "0.0004",
        "--accept-at", "0.9",
        "--final-at", "0.55",
        "--warn-only",
        "--workers", str(commands.workers()),
        "--out", str(layout.pool_dir),
    )  # fmt: skip


def test_fixed_thresholds_or_a_fit(real: tuple[JobSpec, Layout, Settings]) -> None:
    _, layout, settings = real
    fixed = commands.pool_fit(
        make_spec(pool=PoolTargets(w_out=0.01, accept_at=0.9, final_at=0.55)), layout, settings
    )
    assert value(fixed[0].argv, "--accept-at") == "0.9" and "--fit-thresholds" not in fixed[0].argv
    fitted = commands.pool_fit(make_spec(pool=PoolTargets(accept_at=None, final_at=None)), layout, settings)
    assert "--fit-thresholds" in fitted[0].argv


def test_the_base_report_measures_the_base_blob_on_the_job_sets(
    real: tuple[JobSpec, Layout, Settings],
) -> None:
    _, layout, settings = real
    spec = make_spec(eval_bags="/station/datasets/eval_bags")
    report, check = commands.evaluate(spec, layout, settings)
    assert report.optional and report.gpu
    v = "/station/corpus/v7"
    split = layout.overlay_datasets / "splits" / "eval-bags.json"
    assert report.argv == (
        PY, "-m", "enaible2_train.evaluation.class_report",
        "--blob", "/station/models/bundles/B/classifier.pt",
        "--out", str(layout.base_class_report),
        "--classes", str(layout.classes_file),
        "--eval", "eval-bags",
        "--instances", "/station/datasets/eval_bags/instances.jsonl",
        "--images-root", "/station/datasets/eval_bags/images",
        "--split", str(split),
        "--split-part", "dev",
        "--eval", "synth-holdout",
        "--instances", f"{v}/index/cal/instances.jsonl",
        "--images-root", f"{v}/images",
        "--box-source", "sam3",
        "--device", "cuda:0",
        "--batch-size", "64",
        "--workers", str(commands.workers()),
    )  # fmt: skip
    assert check.argv[2:4] == ("training.internal", "evaluate")
    [only] = commands.evaluate(make_spec(base=None, anchor=None), layout, settings)
    assert only.argv[2:4] == ("training.internal", "evaluate")


def test_without_a_base_the_columns_are_the_job_classes(real: tuple[JobSpec, Layout, Settings]) -> None:
    _, layout, settings = real
    spec = make_spec(base=None, anchor=None, class_modes={"78": "new", "79": "new"})
    assert spec.class_order == (78, 79)
    argv = commands.corpus(spec, layout, settings)[1].argv
    assert argv[argv.index("--classes") + 1 : argv.index("--train")] == ("78", "79")


def test_fake_mode_never_calls_an_ml_stage(real: tuple[JobSpec, Layout, Settings]) -> None:
    _, layout, settings = real
    spec = make_spec(fake=True)
    fake = replace(settings, fake_stages=True)
    for stage in commands.BUILDERS:
        for command in commands.commands_for(stage, spec, layout, fake):
            assert command.argv[2] == "training.internal", command
