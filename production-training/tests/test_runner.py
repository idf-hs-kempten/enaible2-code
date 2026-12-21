"""The state machine end to end with fake stages: success, failure, resume, cancel, bootstrap."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import pytest
from conftest import NEW_CLASS, wait_stage, wait_status

from enaible2_core.bundle import ClassEntry, Registry
from enaible2_core.station.api import JobCreate
from training.runner import JobError, Runner
from training.settings import Settings, load_station_config
from training.spec import STAGE_ORDER, JobSpec
from training.store import JobStore


def request(job_id: str = "job-00000001", class_id: int = NEW_CLASS) -> JobCreate:
    return JobCreate(
        job_id=job_id,
        new_classes=[
            ClassEntry(class_id=class_id, part_number="100-003", description="M3x6 cylinder head screw")
        ],
    )


def add_eval_bags(settings: Settings) -> None:
    root = settings.datasets_dir / "eval_bags"
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "units.jsonl").write_text("")
    (root / "instances.jsonl").write_text("")


def test_a_fake_job_produces_a_candidate_bundle(runner: Runner, settings: Settings) -> None:
    state, created = runner.create(request())
    assert created and state.status == "queued"
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    final = runner.get(state.job_id)
    assert final is not None
    assert [s.status for s in final.stages] == ["done"] * len(STAGE_ORDER)
    assert final.progress == 1.0 and final.candidate_bundle_id
    assert final.gates == {"pool_fit": True, "new_class_recall": True}, "no evaluation set: no FRR checks"
    assert final.metrics[f"new_class_recall/{NEW_CLASS}"] == pytest.approx(0.97)
    assert final.metrics[f"reteach/{NEW_CLASS}"] == 0.0, "the metrics of the creation stay"
    assert final.warnings == []
    registry = Registry(settings.models_dir)
    bundle = registry.open(final.candidate_bundle_id)
    assert bundle.manifest.job_id == state.job_id
    assert bundle.manifest.new_classes == (NEW_CLASS,)
    assert bundle.classes.class_ids == (0, 1, NEW_CLASS)
    assert bundle.classes.display(NEW_CLASS).part_number == "100-003"
    assert registry.active_id() != final.candidate_bundle_id, "activation is up to inference"
    statuses = {info.bundle_id: info.status for info in registry.list_bundles()}
    assert statuses[final.candidate_bundle_id] == "candidate"


def test_warnings_never_stop_the_candidate(
    runner: Runner, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    add_eval_bags(settings)
    monkeypatch.setenv("PTRAIN_FAKE_FRR", "0.5")
    monkeypatch.setenv("PTRAIN_FAKE_RECALL", "0.4")
    monkeypatch.setenv("PTRAIN_FAKE_ABOVE_TARGET", "1")  # fixed thresholds miss the target
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    final = runner.get(state.job_id)
    assert final is not None and final.candidate_bundle_id
    assert final.gates == {
        "pool_fit": False,
        "zero_false_accepts": True,
        "frr_regression": False,
        "new_class_recall": False,
    }
    assert len(final.warnings) == 3
    metrics = Registry(settings.models_dir).open(final.candidate_bundle_id).metrics()
    assert metrics["warnings"] == final.warnings


def test_the_same_id_is_idempotent_and_another_is_busy(runner: Runner, settings: Settings) -> None:
    first, created = runner.create(request())
    again, created_again = runner.create(request())
    assert created and not created_again and again.job_id == first.job_id
    with pytest.raises(JobError) as error:
        runner.create(request("job-00000002"))
    assert error.value.code == "busy"
    wait_status(runner, first.job_id, {"succeeded", "failed"})


def test_a_known_class_is_retaught(runner: Runner, settings: Settings) -> None:
    from conftest import write_captures

    write_captures(settings.captures_dir, 1)
    state, _ = runner.create(
        JobCreate(
            job_id="job-reteach1",
            new_classes=[
                ClassEntry(class_id=NEW_CLASS, part_number="100-003"),
                ClassEntry(class_id=1, part_number="100-002b"),
            ],
        )
    )
    assert state.metrics == {f"reteach/{NEW_CLASS}": 0.0, "reteach/1": 1.0}
    assert state.detail and "class 1 retaught" in state.detail
    spec = JobSpec.load(runner.layout(state.job_id).job_dir)
    assert spec.class_order == (0, 1, NEW_CLASS)
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    final = runner.get(state.job_id)
    assert final is not None and final.candidate_bundle_id
    bundle = Registry(settings.models_dir).open(final.candidate_bundle_id)
    assert bundle.classes.class_ids == (0, 1, NEW_CLASS), "existing columns keep their meaning"
    assert bundle.classes.display(1).part_number == "100-002b"
    assert bundle.manifest.label == f"+ class {NEW_CLASS} (100-003), ↻ class 1 (100-002b)"
    assert final.gates["new_class_recall"] and "new_class_recall/1" in final.metrics


def test_captures_are_checked(runner: Runner, settings: Settings) -> None:
    with pytest.raises(JobError) as error:
        runner.create(request(class_id=90))
    assert error.value.code == "captures_missing"


def test_a_failed_stage_is_reported_and_resume_continues_there(
    runner: Runner, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PTRAIN_FAKE_FAIL", "synth_logits")
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "failed"
    failed = runner.get(state.job_id)
    assert failed is not None and failed.error
    assert "synth_logits" in failed.error and "failed on purpose" in failed.error
    assert {s.name: s.status for s in failed.stages}["synth_logits"] == "failed"

    layout = runner.layout(state.job_id)
    # The corpus marker is removed by the clean-up after success (`cleanup.drop_intermediates`).
    kept = ("preflight", "sprites", "train")
    before = {name: layout.marker(name).stat().st_mtime_ns for name in kept}
    junk = layout.stage_dir("synth_logits") / "partial.npy"
    junk.write_bytes(b"half")
    monkeypatch.delenv("PTRAIN_FAKE_FAIL")
    runner.resume(state.job_id)
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    after = {name: layout.marker(name).stat().st_mtime_ns for name in kept}
    assert before == after, "finished stages must not run again"
    assert not junk.exists(), "partial output of the failed stage is discarded"


def test_a_crash_makes_the_job_interrupted_and_resume_skips_done_stages(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The crash is simulated after a success; keep its intermediates.
    monkeypatch.setattr("training.cleanup.drop_intermediates", lambda job_dir: 0)
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    runner.start()
    state, _ = runner.create(request())
    wait_status(runner, state.job_id, {"succeeded"})
    runner.stop()

    # Simulate a crash during training: markers gone, state "running".
    layout = runner.layout(state.job_id)
    at = STAGE_ORDER.index("train")
    for name in STAGE_ORDER[at:]:
        layout.marker(name).unlink()
    crashed = store.get(state.job_id)
    assert crashed is not None
    crashed.status = "running"
    crashed.stage = "train"
    for stage in crashed.stages[at:]:
        stage.status = "pending"
    crashed.stages[at].status = "running"
    store.save(crashed)
    store.close()

    store = JobStore(settings.db_path)
    restarted = Runner(settings, store)
    restarted.start()
    try:
        recovered = restarted.get(state.job_id)
        assert recovered is not None and recovered.status == "interrupted"
        assert restarted.store.active() is None
        before = layout.marker("corpus").stat().st_mtime_ns
        restarted.resume(state.job_id)
        assert wait_status(restarted, state.job_id, {"succeeded", "failed"}) == "succeeded"
        assert layout.marker("corpus").stat().st_mtime_ns == before
    finally:
        restarted.stop()
        store.close()


def test_cancel_kills_the_running_stage(settings: Settings) -> None:
    slow = replace(settings, fake_stage_seconds=60.0)
    store = JobStore(slow.db_path)
    runner = Runner(slow, store)
    runner.start()
    try:
        state, _ = runner.create(request())
        wait_stage(runner, state.job_id, "preflight")  # internal, fast
        wait_stage(runner, state.job_id, "sprites")
        time.sleep(0.5)
        started = time.monotonic()
        runner.cancel(state.job_id)
        # The answer comes after at most cancel_wait_s; the stop continues.
        assert time.monotonic() - started < slow.cancel_wait_s + 1
        assert wait_status(runner, state.job_id, {"cancelled"}, timeout=15) == "cancelled"
        # cancelling is final
        with pytest.raises(JobError) as error:
            runner.resume(state.job_id)
        assert error.value.code == "not_resumable"
        assert not runner.layout(state.job_id).stage_dir("sprites").exists()
        # cancelled means finished: a new job may start
        assert store.active() is None
    finally:
        runner.stop()
        store.close()


def test_a_job_with_unknown_stages_still_lists(settings: Settings) -> None:
    from training.models import JobStateOut, StageStateOut

    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    try:
        old = JobStateOut(
            job_id="job-00000020",
            status="failed",  # type: ignore[arg-type]
            created_at="2025-04-10T10:00:00+00:00",
            stages=[
                StageStateOut(name="preflight", title="Preflight", status="done"),  # type: ignore[arg-type]
                StageStateOut(name="sam3", title="SAM3", status="failed"),  # type: ignore[arg-type]
            ],
        )
        store.create(request("job-00000020"), old)
        [listed] = [runner.snapshot(s) for s in store.recent()]
        assert listed.job_id == "job-00000020" and listed.progress == 1.0
    finally:
        store.close()


def test_progress_and_eta_while_queued(runner: Runner) -> None:
    state, _ = runner.create(request())
    assert 0.0 <= state.progress <= 1.0
    assert state.eta_s is not None and state.eta_s > 0
    wait_status(runner, state.job_id, {"succeeded", "failed"})


def test_the_first_job_on_unknown_hardware_shows_the_budget(runner: Runner, settings: Settings) -> None:
    first, _ = runner.create(request())
    assert first.eta_s == pytest.approx(settings.job_budget_s, rel=0.01)
    runner.store.record_duration(first.job_id, "preflight", 30.0, 1.0)
    assert runner.snapshot(first).eta_s == pytest.approx(settings.job_budget_s, rel=0.01)
    wait_status(runner, first.job_id, {"succeeded"})
    runner.store.record_duration(first.job_id, "preflight", 30.0, 1.0)
    second, _ = runner.create(request("job-00000002"))
    assert second.eta_s is not None and second.eta_s < 0.5 * settings.job_budget_s
    wait_status(runner, second.job_id, {"succeeded", "failed"})


def test_the_event_log_compares_duration_and_estimate(runner: Runner) -> None:
    state, _ = runner.create(request())
    wait_status(runner, state.job_id, {"succeeded"})
    text = (runner.layout(state.job_id).logs / "00-events.log").read_text()
    assert "estimated at the start of this run" in text
    # The stand-ins are far faster than the defaults: their measurements do not count.
    assert "discarded" in text and runner.store.durations("train.epoch") == []


def test_a_repeated_bundle_stage_reuses_the_installed_candidate(runner: Runner, settings: Settings) -> None:
    state, _ = runner.create(request())
    wait_status(runner, state.job_id, {"succeeded"})
    first = runner.get(state.job_id)
    assert first is not None
    runner.layout(state.job_id).marker("bundle").unlink()
    broken = runner.store.get(state.job_id)
    assert broken is not None
    broken.status = "failed"
    runner.store.save(broken)
    runner.resume(state.job_id)
    wait_status(runner, state.job_id, {"succeeded"})
    again = runner.get(state.job_id)
    assert again is not None and again.candidate_bundle_id == first.candidate_bundle_id
    mine = [
        i
        for i in Registry(settings.models_dir).list_bundles()
        if i.manifest and i.manifest.job_id == state.job_id
    ]
    assert len(mine) == 1


def test_resume_keeps_the_training_checkpoint(
    runner: Runner, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PTRAIN_FAKE_FAIL", "train")
    # Retention after success would remove the checkpoints; this test is about the resume.
    monkeypatch.setattr("training.cleanup.drop_intermediates", lambda job_dir: 0)
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"failed", "succeeded"}) == "failed"
    layout = runner.layout(state.job_id)
    checkpoint = layout.train_run / "checkpoints" / "last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"epoch 7")
    later = layout.stage_dir("synth_logits") / "stale.npy"
    later.parent.mkdir(parents=True)
    later.write_bytes(b"old")
    monkeypatch.delenv("PTRAIN_FAKE_FAIL")
    runner.resume(state.job_id)
    assert wait_status(runner, state.job_id, {"failed", "succeeded"}) == "succeeded"
    assert checkpoint.read_bytes() == b"epoch 7"
    assert not later.exists()


def test_the_job_trains_on_frozen_captures(runner: Runner, settings: Settings) -> None:
    import shutil

    from enaible2_core.station.api import capture_fingerprint

    live = settings.captures_dir / str(NEW_CLASS)
    ids = sorted(p.stem for p in live.glob("*.jpg"))
    state, _ = runner.create(request())
    frozen = runner.layout(state.job_id).captures_dir / str(NEW_CLASS)
    assert sorted(p.stem for p in frozen.glob("*.jpg")) == ids
    shutil.rmtree(live)  # class is re-taught while the job waits
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    done = runner.get(state.job_id)
    assert done is not None and done.candidate_bundle_id
    manifest = Registry(settings.models_dir).open(done.candidate_bundle_id).manifest
    assert manifest.capture_sets == {NEW_CLASS: capture_fingerprint(ids)}


def test_a_refused_job_leaves_no_snapshot(runner: Runner, settings: Settings) -> None:
    import shutil

    shutil.rmtree(settings.captures_dir / str(NEW_CLASS))
    with pytest.raises(JobError) as error:
        runner.create(request())
    assert error.value.code == "captures_missing"
    assert not any(settings.jobs_dir.glob("*/captures"))


def test_earlier_taught_classes_come_along(runner: Runner, settings: Settings) -> None:
    from conftest import write_captures

    write_captures(settings.captures_dir, 1)  # factory class, retaught earlier
    write_captures(settings.captures_dir, 80)  # half taught, never trained
    first, _ = runner.create(request("job-00000001", NEW_CLASS))
    assert [c.class_id for c in first.new_classes] == [NEW_CLASS, 1]
    assert assert_done(runner, first.job_id)
    # The active model stays the factory one (as after a rollback): it does not know 78.
    second, _ = runner.create(request("job-00000002", 80))
    kept = {c.class_id: c for c in second.new_classes}
    assert sorted(kept) == [1, 78, 80]
    assert kept[NEW_CLASS].part_number == request().new_classes[0].part_number, "name from the candidate"
    assert kept[1].part_number == "100-002"
    assert (runner.layout(second.job_id).captures_dir / str(NEW_CLASS)).is_dir()


def assert_done(runner: Runner, job_id: str) -> bool:
    return wait_status(runner, job_id, {"succeeded", "failed"}) == "succeeded"


def test_every_marker_is_written_after_os_sync(runner: Runner, monkeypatch: pytest.MonkeyPatch) -> None:
    from training import runner as runner_module

    events: list[str] = []
    write = runner_module.atomic_write_text

    def marker(path, text):  # type: ignore[no-untyped-def]
        events.append(f"marker {path.name}")
        return write(path, text)

    monkeypatch.setattr(runner_module.os, "sync", lambda: events.append("sync"))
    monkeypatch.setattr(runner_module, "atomic_write_text", marker)
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    marks = [i for i, event in enumerate(events) if event.startswith("marker .")]
    assert len(marks) == len(STAGE_ORDER), events
    assert all(events[i - 1] == "sync" for i in marks)


def test_a_cancel_before_the_runner_claims_the_job_stays_cancelled(settings: Settings) -> None:
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)  # no thread: the runner is driven by hand
    try:
        state, _ = runner.create(request())
        assert runner.cancel(state.job_id).status == "cancelled"
        runner._execute(state.job_id)
        final = store.get(state.job_id)
        assert final is not None and final.status == "cancelled" and final.started_at is None
        assert not runner.layout(state.job_id).stage_dir("preflight").exists()
    finally:
        store.close()


def test_retention_after_success_keeps_newer_unfinished_intermediates(settings: Settings) -> None:
    from training import cleanup
    from training.models import JobStateOut
    from training.spec import BaseBundleRef, Layout

    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    try:
        ids = ["job-00000010", "job-00000011", "job-00000012"]
        for job_id, status in zip(ids, ("failed", "succeeded", "failed"), strict=True):
            store.create(
                request(job_id),
                JobStateOut(job_id=job_id, status=status, created_at="2025-04-16T10:00:00+00:00"),  # type: ignore[arg-type]
            )
            layout = Layout(settings.jobs_dir / job_id)
            layout.overlay_datasets.mkdir(parents=True)
            (layout.overlay_datasets / "x.json").write_text("x")
            (layout.train_run / "checkpoints").mkdir(parents=True)
            (layout.logs).mkdir(parents=True)
        outputs = settings.stage_outputs_dir
        (outputs / "run").mkdir(parents=True)
        (outputs / "run" / "x.log").write_text("x")
        spec = JobSpec(
            job_id="job-00000011",
            created_at="x",
            new_classes=(ClassEntry(class_id=NEW_CLASS),),
            base=BaseBundleRef(bundle_id="b", classifier="c"),
            seed=1,
            epochs=1,
            images_total=1,
            keep_bundles=3,
        )
        runner._after_success(spec)
        dropped = {job: (settings.jobs_dir / job / cleanup.DROPPED_MARKER).exists() for job in ids}
        assert dropped == {"job-00000010": True, "job-00000011": True, "job-00000012": False}
        assert (Layout(settings.jobs_dir / "job-00000012").overlay_datasets / "x.json").exists()
        assert outputs.is_dir() and not any(outputs.iterdir()), "stage by-products are cleared"
    finally:
        store.close()


def test_orphan_job_dirs_go_at_start(settings: Settings) -> None:
    jobs = settings.jobs_dir
    (jobs / "job-orphan01" / "captures").mkdir(parents=True)
    (jobs / "job-orphan01" / "job.json").write_text("{}")
    (jobs / "job-history1" / "logs").mkdir(parents=True)  # no row, but it ran: stays
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    runner.start()
    try:
        assert not (jobs / "job-orphan01").exists()
        assert (jobs / "job-history1").exists(), "kept when in doubt"
        assert settings.stage_outputs_dir.is_dir()
    finally:
        runner.stop()
        store.close()


def test_a_put_refused_at_the_database_leaves_no_job_dir(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training.store import BusyError

    def busy(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise BusyError("job-00000099")

    monkeypatch.setattr(runner.store, "create", busy)
    with pytest.raises(JobError) as error:
        runner.create(request())
    assert error.value.code == "busy"
    assert not runner.layout("job-00000001").job_dir.exists()


def test_old_corpus_versions_go_after_a_success_unless_a_pending_job_trains_on_them(
    settings: Settings,
) -> None:
    settings = replace(settings, corpus_keep_versions=1)
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    runner.start()
    try:
        first, _ = runner.create(request("job-00000001"))
        assert wait_status(runner, first.job_id, {"succeeded", "failed"}) == "succeeded"
        second, _ = runner.create(request("job-00000002"))
        assert wait_status(runner, second.job_id, {"succeeded", "failed"}) == "succeeded"
        runner.stop()  # the status is saved before the cleanup; stopping waits for it
        versions = sorted(p.name for p in settings.corpus_dir.glob("v*"))
        assert versions == ["v2"], versions
        assert (settings.corpus_dir / "current").readlink().name == "v2"
        assert runner.layout(second.job_id).corpus_version() == 2
    finally:
        runner.stop()
        store.close()


def test_a_base_column_without_any_image_is_dropped_from_the_candidate(
    runner: Runner, settings: Settings
) -> None:
    import json

    records = settings.datasets_dir / "factory_sprites" / "records.json"
    records.parent.mkdir(parents=True, exist_ok=True)
    records.write_text(json.dumps([{"class_id": 0, "file": "0/a.png"}]))
    state, _ = runner.create(request())
    assert "columns without images are dropped: [1]" in (state.detail or "")
    spec = JobSpec.load(runner.layout(state.job_id).job_dir)
    assert spec.dropped_columns == (1,) and spec.class_order == (0, NEW_CLASS)
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"


def test_the_event_log_names_every_stage_with_its_duration(runner: Runner) -> None:
    state, _ = runner.create(request())
    wait_status(runner, state.job_id, {"succeeded"})
    text = (runner.layout(state.job_id).logs / "00-events.log").read_text(encoding="utf-8")
    assert "job running (classes" in text and "from the start" in text
    for name in STAGE_ORDER:
        assert f"stage {name} starts" in text and f"stage {name} done in" in text
    assert "job done: candidate" in text


# -- bootstrap: a fresh installation without any bundle ----------------------------------


def test_without_a_bundle_the_first_job_trains_the_job_classes_from_imagenet(empty_station) -> None:  # type: ignore[no-untyped-def]
    from conftest import settings_for

    settings = settings_for(empty_station)
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    runner.start()
    try:
        state, _ = runner.create(
            JobCreate(
                job_id="job-00000001",
                new_classes=[ClassEntry(class_id=NEW_CLASS + 1), ClassEntry(class_id=NEW_CLASS)],
            )
        )
        assert state.base_bundle is None and "training from ImageNet" in (state.detail or "")
        spec = JobSpec.load(runner.layout(state.job_id).job_dir)
        assert spec.base is None and spec.class_order == (NEW_CLASS, NEW_CLASS + 1)
        config, _ = load_station_config(settings.config_file)
        assert spec.anchor is None and spec.epochs == config.station.training.epochs
        assert spec.factory_sprites is None and spec.eval_bags is None
        assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
        final = runner.get(state.job_id)
        assert final is not None and final.candidate_bundle_id
        bundle = Registry(settings.models_dir).open(final.candidate_bundle_id)
        assert bundle.manifest.base_bundle is None
        assert bundle.classes.class_ids == (NEW_CLASS, NEW_CLASS + 1)
        assert not any("class report of the base bundle" in w for w in final.warnings)
    finally:
        runner.stop()
        store.close()


def test_without_a_bundle_a_real_job_needs_a_sam3_checkpoint(empty_station, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from conftest import settings_for

    settings = settings_for(empty_station, fake_stages=False)
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    try:
        with pytest.raises(JobError) as error:
            runner.create(request())
        assert error.value.code == "no_sam3_checkpoint"
        checkpoint = tmp_path / "sam3.pt"
        checkpoint.write_bytes(b"weights")
        runner.settings = settings_for(empty_station, fake_stages=False, sam3_checkpoint=checkpoint)
        state, _ = runner.create(request())
        spec = JobSpec.load(runner.layout(state.job_id).job_dir)
        assert spec.sam3 is not None and spec.sam3.checkpoint == str(checkpoint)
        assert spec.sam3.operating_point == {}, "the preflight fills in the core default"
        assert runner.layout(state.job_id).sam3_file.is_file()
    finally:
        store.close()


def test_the_sam3_checkpoint_in_training_toml_wins(empty_station, tmp_path) -> None:  # type: ignore[no-untyped-def]
    from conftest import STATION_TOML, settings_for

    configured = tmp_path / "configured.pt"
    (empty_station / "config" / "station.toml").write_text(STATION_TOML)
    (empty_station / "config" / "training.toml").write_text(f'[sam3]\ncheckpoint = "{configured}"\n')
    settings = settings_for(empty_station, fake_stages=False, sam3_checkpoint=tmp_path / "env.pt")
    store = JobStore(settings.db_path)
    runner = Runner(settings, store)
    try:
        state, _ = runner.create(request())
        spec = JobSpec.load(runner.layout(state.job_id).job_dir)
        assert spec.sam3 is not None and spec.sam3.checkpoint == str(configured)
    finally:
        store.close()


def test_an_evaluation_set_enables_the_frr_checks(runner: Runner, settings: Settings) -> None:
    add_eval_bags(settings)
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"
    final = runner.get(state.job_id)
    assert final is not None
    assert final.gates == {
        "pool_fit": True,
        "zero_false_accepts": True,
        "frr_regression": True,
        "new_class_recall": True,
    }


def test_a_job_continues_from_the_factory_bundle(runner: Runner, settings: Settings) -> None:
    factory = Registry(settings.models_dir).factory_id()
    state, _ = runner.create(request())
    spec = JobSpec.load(runner.layout(state.job_id).job_dir)
    assert spec.anchor is not None and spec.anchor.bundle_id == factory
    assert spec.anchor.classifier.endswith("classifier.pt")
    config, _ = load_station_config(settings.config_file)
    assert spec.epochs == config.station.training.anchor_epochs
    assert "continuing from the factory bundle" in (state.detail or "")
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"


def test_without_a_factory_bundle_the_job_trains_from_imagenet(runner: Runner, settings: Settings) -> None:
    Registry(settings.models_dir).factory_file.unlink()
    state, _ = runner.create(request())
    spec = JobSpec.load(runner.layout(state.job_id).job_dir)
    config, _ = load_station_config(settings.config_file)
    assert spec.base is not None and spec.anchor is None
    assert spec.epochs == config.station.training.epochs
    assert "training from ImageNet" in (state.detail or "")
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "succeeded"


@pytest.mark.parametrize(("schema", "reason"), [(2, "different stages"), (3, "different training pipeline")])
def test_a_job_from_an_older_version_is_not_resumed(
    runner: Runner, schema: int, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PTRAIN_FAKE_FAIL", "synth_logits")
    state, _ = runner.create(request())
    assert wait_status(runner, state.job_id, {"succeeded", "failed"}) == "failed"
    monkeypatch.delenv("PTRAIN_FAKE_FAIL")
    job_file = runner.layout(state.job_id).job_dir / "job.json"
    data = json.loads(job_file.read_text())
    data["schema_version"] = schema
    job_file.write_text(json.dumps(data))
    with pytest.raises(JobError) as refused:
        runner.resume(state.job_id)
    assert reason in refused.value.detail and "start a new job" in refused.value.detail
