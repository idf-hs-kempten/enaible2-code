"""The disk decides: a marker without outputs is not done, outputs without a marker neither."""

from __future__ import annotations

import json
from pathlib import Path

from enaible2_core.bundle import ClassEntry
from training import stages
from training.spec import BaseBundleRef, JobSpec, Layout, seed_for


def _spec() -> JobSpec:
    return JobSpec(
        job_id="job-00000001",
        created_at="x",
        new_classes=(ClassEntry(class_id=78),),
        base=BaseBundleRef(bundle_id="b", classifier="c"),
        seed=1,
        epochs=1,
        images_total=1,
        keep_bundles=3,
        fake=True,  # only `result.json`; `_real` also checks the corpus version
    )


def _result(layout: Layout, version: int = 3) -> None:
    layout.corpus_result.parent.mkdir(parents=True, exist_ok=True)
    layout.corpus_result.write_text(json.dumps({"version": version}))


def _version(store: Path, version: int = 3) -> None:
    for split in ("train", "cal"):
        (store / f"v{version}" / "index" / split).mkdir(parents=True)
        (store / f"v{version}" / "index" / split / "instances.jsonl").write_text('{"a": 1}\n')


def test_marker_and_outputs_are_both_required(tmp_path: Path) -> None:
    spec, layout = _spec(), Layout(tmp_path)
    layout.marker("corpus").parent.mkdir(parents=True)
    layout.marker("corpus").write_text("{}")
    assert not stages.is_done("corpus", spec, layout)
    _result(layout)
    assert stages.is_done("corpus", spec, layout)
    layout.marker("corpus").unlink()
    assert not stages.is_done("corpus", spec, layout)


def test_the_corpus_version_of_the_job_must_still_be_there(tmp_path: Path) -> None:
    spec, layout = _real(), Layout(tmp_path / "job", tmp_path / "corpus")
    _result(layout)
    assert "train" in (stages.corpus_problem(spec, layout) or "")
    _version(tmp_path / "corpus")
    assert stages.corpus_problem(spec, layout) is None
    (tmp_path / "corpus" / "v3" / "index" / "cal" / "instances.jsonl").write_text('{"a": 1')
    assert "cal" in (stages.corpus_problem(spec, layout) or "")


def test_seed_is_deterministic() -> None:
    assert seed_for("job-a") == seed_for("job-a") != seed_for("job-b")


def test_imagenet_weights_are_checked_by_hash(tmp_path: Path) -> None:
    from training.internal.preflight import IMAGENET_WEIGHTS, check_weights

    path = tmp_path / IMAGENET_WEIGHTS
    ok, detail = check_weights(path)
    assert ok and "downloads" in detail, "a missing file is downloaded by torchvision"
    path.write_bytes(b"not the weights")
    ok, detail = check_weights(path)
    assert not ok and "sha256" in detail


def test_a_single_class_is_refused_before_the_corpus_is_built() -> None:
    from training.internal.preflight import _classes

    alone = _spec().model_copy(update={"base": None})
    ok, detail = _classes(alone)
    assert not ok and "at least 2" in detail
    two = alone.model_copy(update={"new_classes": (ClassEntry(class_id=78), ClassEntry(class_id=79))})
    assert _classes(two) == (True, "2 classes")


# -- readable, not only present -----------------------------------------------------------


def _real(**changes: object) -> JobSpec:
    return _spec().model_copy(update={"fake": False, **changes})


def _train_outputs(layout: Layout) -> Path:
    import zipfile

    layout.train_run.mkdir(parents=True)
    blob = layout.train_run / "convnext-base-classifier-aabb.pt"
    with zipfile.ZipFile(blob, "w") as archive:
        archive.writestr("convnext-base-classifier-aabb/data.pkl", b"pickle")
    (layout.train_run / "summary.json").write_text('{"metrics": {}}\n')
    layout.marker("train").write_text("{}")
    return blob


def test_a_torn_summary_or_blob_leaves_the_training_open(tmp_path: Path) -> None:
    spec, layout = _real(), Layout(tmp_path)
    blob = _train_outputs(layout)
    assert stages.is_done("train", spec, layout)

    (layout.train_run / "summary.json").write_text('{"metrics": {"eval/x"')
    assert "summary.json" in (stages.output_problem("train", spec, layout) or "")
    (layout.train_run / "summary.json").write_text("")
    assert not stages.is_done("train", spec, layout)
    (layout.train_run / "summary.json").write_text("{}")

    blob.write_bytes(blob.read_bytes()[:30])  # the directory at the end is missing
    assert "blob" in (stages.output_problem("train", spec, layout) or "")


def test_with_ema_the_training_is_done_only_with_the_ema_blob(tmp_path: Path) -> None:
    import zipfile

    spec, layout = _real(ema_decay=0.999), Layout(tmp_path)
    _train_outputs(layout)
    assert "EMA" in (stages.output_problem("train", spec, layout) or "")
    blob = layout.train_run / "ema" / "convnext-base-classifier-aabb.pt"
    blob.parent.mkdir()
    with zipfile.ZipFile(blob, "w") as archive:
        archive.writestr("convnext-base-classifier-aabb/data.pkl", b"pickle")
    assert stages.output_problem("train", spec, layout) is None


def test_a_torn_npy_leaves_the_logits_open(tmp_path: Path) -> None:
    import numpy as np

    spec, layout = _spec(), Layout(tmp_path)
    prefix = layout.synth_prefix
    prefix.parent.mkdir(parents=True)
    for suffix, array in (
        ("ids", np.array(["a", "b"])),
        ("logits", np.zeros((50, 4))),
        ("truth", np.zeros(50)),
    ):
        np.save(prefix.with_name(f"{prefix.name}-{suffix}.npy"), array)
    assert stages.output_problem("synth_logits", spec, layout) is None
    logits = prefix.with_name(f"{prefix.name}-logits.npy")
    logits.write_bytes(logits.read_bytes()[:-100])
    assert "truncated" in (stages.output_problem("synth_logits", spec, layout) or "")


def test_a_known_class_may_come_without_new_sprites_a_new_one_not(tmp_path: Path) -> None:
    spec, layout = _spec(), Layout(tmp_path)
    directory = layout.sprites_dir / "78"
    directory.mkdir(parents=True)
    (directory / "records.json").write_text("[]")
    assert "no sprites" in (stages.output_problem("sprites", spec, layout) or "")
    retaught = spec.model_copy(update={"class_modes": {"78": "reteach"}})
    assert stages.output_problem("sprites", retaught, layout) is None


def test_a_sprite_record_pointing_at_nothing_is_not_done(tmp_path: Path) -> None:
    spec, layout = _spec(), Layout(tmp_path)
    directory = layout.sprites_dir / "78"
    directory.mkdir(parents=True)
    (directory / "records.json").write_text(json.dumps([{"file": "a.png"}, {"file": ""}]))
    (directory / "a.png").write_bytes(b"png")
    assert "sprite" in (stages.output_problem("sprites", spec, layout) or "")


def test_new_scenes_scale_with_the_changed_classes() -> None:
    spec = _spec().model_copy(
        update={
            "new_classes": tuple(ClassEntry(class_id=c) for c in (83, 84, 85, 86)),
            "base": BaseBundleRef(bundle_id="b", classifier="c", class_ids=tuple(range(71))),
            "corpus": _spec().corpus.model_copy(update={"train_scenes": 52_817, "cal_scenes": 10_000}),
        }
    )
    expected = stages.expected_new_scenes(spec)
    assert abs(expected - 16_985) / 16_985 < 0.02
    one = spec.model_copy(update={"new_classes": (ClassEntry(class_id=83),)})
    assert stages.expected_new_scenes(one) < expected / 3, "one class: about a quarter of that"


def test_the_corpus_rate_counts_the_scenes_sam3_really_saw(tmp_path: Path) -> None:
    spec, layout = _spec(), Layout(tmp_path)
    [part] = stages.STAGES["corpus"].parts
    assert stages.measured_units(part, spec, layout) == part.units(spec)
    layout.corpus_result.parent.mkdir(parents=True, exist_ok=True)
    layout.corpus_result.write_text(json.dumps({"version": 3, "job": {"sam3_scenes": 16_985}}))
    assert stages.measured_units(part, spec, layout) == 16_985
    assert part.key not in {"corpus", "corpus.scene"}, "rates in other units do not count"


def test_without_a_base_every_scene_is_new() -> None:
    spec = _spec().model_copy(update={"base": None})
    total = spec.corpus.train_scenes + spec.corpus.cal_scenes
    assert stages.expected_new_scenes(spec) == total
