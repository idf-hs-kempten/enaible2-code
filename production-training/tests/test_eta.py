"""Remaining time: defaults, measurements, the first job, live during training."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from training import runner as runner_module
from training import stages
from training.models import JobStateOut, StageStateOut
from training.runner import EARLIER_STEP_S, Runner, overrun
from training.settings import Settings
from training.spec import STAGE_ORDER, Layout
from training.store import JobStore

# Measured stage durations of a reference job: 4 new classes, 75 columns,
# 52,817 + 10,000 scenes, 5 epochs.
ACTUAL_S = {
    "preflight": 12.7,
    "sprites": 1.3,
    "corpus": 2454.5,
    "train": 10707.6,
    "synth_logits": 151.5,
    "pool_fit": 53.9,
    "evaluate": 167.6,
    "bundle": 9.1,
}
EPOCHS_S = [1512.0, 1530.0, 1506.0, 1500.0, 1500.0]


def reference_job(epochs: int = 5) -> Any:
    return SimpleNamespace(
        job_id="job-ref",
        epochs=epochs,
        corpus=SimpleNamespace(train_scenes=52_817, cal_scenes=10_000),
        new_class_ids=(83, 84, 85, 86),
        class_order=tuple(range(75)),
        base=object(),
    )


def state(job_id: str = "job-ref") -> JobStateOut:
    return JobStateOut(
        job_id=job_id,
        status="queued",  # type: ignore[arg-type]
        created_at="2026-01-01T10:00:00+00:00",
        stages=[StageStateOut(name=n, title=n, status="pending") for n in STAGE_ORDER],  # type: ignore[arg-type]
    )


@pytest.fixture(autouse=True)
def reference_cores(monkeypatch: pytest.MonkeyPatch) -> None:
    """The measured job ran on 16 cores; the tests must not depend on the cores here."""
    monkeypatch.setitem(stages.STAGES, "corpus", stages.corpus_stage(15))


@pytest.fixture
def store(tmp_path: Path) -> Any:
    found = JobStore(tmp_path / "jobs.sqlite3")
    yield found
    found.close()


def make(settings: Settings, store: JobStore, gpu: str | None = "NVIDIA GeForce RTX 5090") -> Runner:
    return Runner(settings, store, gpu_name=lambda: gpu)


# -- defaults ---------------------------------------------------------------------------


def test_the_defaults_alone_match_the_reference_job() -> None:
    spec = reference_job()
    found = {name: stages.STAGES[name].default_s(spec) for name in STAGE_ORDER}
    assert sum(found.values()) == pytest.approx(sum(ACTUAL_S.values()), rel=0.05)
    assert found["train"] == pytest.approx(ACTUAL_S["train"], rel=0.05)
    assert found["corpus"] == pytest.approx(ACTUAL_S["corpus"], rel=0.05)


def test_fewer_epochs_shorten_only_the_epoch_part() -> None:
    epoch_part, rest_part = stages.STAGES["train"].parts
    five, three = reference_job(5), reference_job(3)
    assert rest_part.default_s(five) == rest_part.default_s(three)
    assert epoch_part.default_s(three) == pytest.approx(epoch_part.default_s(five) * 3 / 5)


# -- measuring --------------------------------------------------------------------------


def write_progress(layout: Layout, **fields: Any) -> None:
    layout.train_progress.parent.mkdir(parents=True, exist_ok=True)
    base = {
        "epochs": 5,
        "done_epochs": 5,
        "step": 0,
        "steps": 8728,
        "epoch_seconds": EPOCHS_S,
        "fit_done": True,
        "fit_done_monotonic": time.monotonic(),
    }
    layout.train_progress.write_text(json.dumps(base | fields))


def test_the_training_splits_into_epochs_and_the_rest(tmp_path: Path) -> None:
    layout, spec = Layout(tmp_path / "job"), reference_job()
    write_progress(layout)
    (epoch_part, epochs, epoch_units), (rest_part, rest, rest_units) = stages.measurements(
        "train", spec, layout, ACTUAL_S["train"]
    )
    assert (epoch_part.key, rest_part.key) == ("train.epoch", "train.rest")
    assert epochs == sum(EPOCHS_S) and epoch_units == 52_817 * 5
    assert rest == pytest.approx(ACTUAL_S["train"] - sum(EPOCHS_S)) and rest_units == 52_817
    assert epoch_part.plausible(epochs, epoch_units) and rest_part.plausible(rest, rest_units)


def test_an_incomplete_progress_file_measures_nothing(tmp_path: Path) -> None:
    layout, spec = Layout(tmp_path / "job"), reference_job()
    assert stages.measurements("train", spec, layout, 9000.0) == [], "no file"
    write_progress(layout, epoch_seconds=EPOCHS_S[3:])
    assert stages.measurements("train", spec, layout, 9000.0) == [], "only two epochs in this process"
    write_progress(layout, fit_done=False)
    assert stages.measurements("train", spec, layout, 9000.0) == [], "fit not over"


def test_a_measurement_far_from_the_default_is_implausible() -> None:
    [part] = stages.STAGES["corpus"].parts
    assert not part.plausible(2299.7, 6281.7)
    assert part.plausible(2454.5, 17_810)


# -- estimating -------------------------------------------------------------------------


def test_measurements_raise_the_estimate_never_lower_it(settings: Settings, store: JobStore) -> None:
    run, spec = make(settings, store), reference_job()
    [part] = stages.STAGES["corpus"].parts
    default = part.default_s(spec)
    assert run.estimate("corpus", spec) == pytest.approx(default)
    store.record_duration("a", part.key, 0.8 * part.default_for(17_000), 17_000)
    assert run.estimate("corpus", spec) == pytest.approx(default), "faster does not count"
    store.record_duration("b", part.key, 1.3 * part.default_for(17_000), 17_000)
    store.record_duration("c", part.key, 1.1 * part.default_for(17_000), 17_000)
    assert run.estimate("corpus", spec) == pytest.approx(1.3 * default, rel=0.02), "the slowest"
    store.record_duration("d", part.key, 5 * part.default_for(17_000), 17_000)
    assert run.estimate("corpus", spec) == pytest.approx(1.3 * default, rel=0.02), "an outlier does not count"


def test_the_first_job_on_the_reference_gpu_shows_the_defaults(settings: Settings, store: JobStore) -> None:
    estimates = make(settings, store).estimates(state(), reference_job())
    assert sum(estimates.values()) == pytest.approx(sum(ACTUAL_S.values()), rel=0.05)


def test_the_first_job_on_another_gpu_shows_the_budget(settings: Settings, store: JobStore) -> None:
    for gpu in ("NVIDIA H100 80GB HBM3", None):
        estimates = make(settings, store, gpu).estimates(state(), reference_job())
        assert sum(estimates.values()) == pytest.approx(settings.job_budget_s)
    store.record_duration("earlier", "preflight", 30.0, 1.0)
    estimates = make(settings, store, None).estimates(state(), reference_job())
    assert sum(estimates.values()) < 0.5 * settings.job_budget_s, "measured: no budget any more"


# -- live -------------------------------------------------------------------------------


def test_an_overrunning_stage_grows_instead_of_sticking() -> None:
    assert overrun(1000, 0) == 1000 and overrun(1000, 600) == 400
    assert overrun(1000, 900) == pytest.approx(100), "continuous at the transition"
    assert overrun(1000, 2000) == 200 and overrun(1000, 4000) == 400


def test_during_the_epochs_the_rest_follows_the_measured_epochs(
    settings: Settings, store: JobStore, tmp_path: Path
) -> None:
    run, spec = make(settings, store), reference_job()
    layout = Layout(tmp_path / "job")
    rest = stages.STAGES["train"].parts[1].default_s(spec)
    # Epoch 3 of 5 half done, the two finished ones took 1600 s each.
    write_progress(layout, done_epochs=2, step=4364, epoch_seconds=[1600.0, 1600.0], fit_done=False)
    assert run._train_remaining(spec, layout) == pytest.approx(2.5 * 1600 + rest)
    # Before the first finished epoch the estimated epoch duration counts.
    write_progress(layout, done_epochs=0, step=0, epoch_seconds=[], fit_done=False)
    assert run._train_remaining(spec, layout) == pytest.approx(run.estimate("train", spec), rel=0.01)
    # After fit: only the fixed part against the time since the end of fit.
    write_progress(layout, fit_done_monotonic=time.monotonic() - 1200)
    assert run._train_remaining(spec, layout) == pytest.approx(rest - 1200, abs=5)
    layout.train_progress.write_text("broken")
    assert run._train_remaining(spec, layout) is None


def test_the_end_moves_later_at_once_and_earlier_only_in_big_steps(
    settings: Settings, store: JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    run = Runner(settings, store, clock=lambda: now[0], gpu_name=lambda: None)
    assert run._steady("j", 3600) == 3600
    now[0] = 60
    assert run._steady("j", 3000) == pytest.approx(3540), "10 min earlier: stays"
    assert run._steady("j", 4000) == 4000, "later: at once"
    assert run._steady("j", 4000 - EARLIER_STEP_S - 1) == pytest.approx(4000 - EARLIER_STEP_S - 1)
    monkeypatch.setattr(runner_module, "EARLIER_STEP_S", 0.0)
    assert run._steady("j", 100) == 100


# -- in the runner ----------------------------------------------------------------------


def test_a_resumed_stage_records_nothing(settings: Settings, store: JobStore, tmp_path: Path) -> None:
    run, spec = make(settings, store), reference_job()
    layout = Layout(tmp_path / "job")
    write_progress(layout)
    run._measure("j", "train", spec, layout, ACTUAL_S["train"], continued=True)
    assert store.durations("train.epoch") == store.durations("train.rest") == []
    run._measure("j", "train", spec, layout, ACTUAL_S["train"], continued=False)
    assert store.durations("train.epoch") == [(sum(EPOCHS_S), 52_817 * 5.0)]
    assert store.durations("train.rest")[0][0] == pytest.approx(ACTUAL_S["train"] - sum(EPOCHS_S))
