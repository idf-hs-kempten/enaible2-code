"""Clean-up keeps logs and reports, deletes intermediate data and follows no symlink."""

from __future__ import annotations

from pathlib import Path

from training import cleanup
from training.settings import Settings


def test_strip_keeps_reports_and_never_follows_links(tmp_path: Path) -> None:
    shipped = tmp_path / "datasets"
    (shipped / "raw").mkdir(parents=True)
    precious = shipped / "raw" / "image.jpg"
    precious.write_bytes(b"x" * 100)
    job = tmp_path / "jobs" / "job-a"
    (job / "logs").mkdir(parents=True)
    (job / "logs" / "06-train.log").write_text("log")
    (job / "job.json").write_text("{}")
    corpus = job / "03-corpus"
    (corpus / "bags" / "images").mkdir(parents=True)
    (corpus / "bags" / "images" / "a.jpg").write_bytes(b"x" * 1000)
    (corpus / "root" / "datasets").mkdir(parents=True)
    (corpus / "root" / "datasets" / "raw").symlink_to(shipped / "raw")
    (corpus / ".done.json").write_text("{}")
    (job / "06-train" / "run").mkdir(parents=True)
    (job / "06-train" / "run" / "summary.json").write_text("{}")
    (job / "06-train" / "run" / "model.pt").write_bytes(b"x" * 1000)

    freed = cleanup.strip_job_dir(job)
    assert freed >= 2000
    assert precious.exists(), "a symlink into the datasets was followed"
    assert (job / "logs" / "06-train.log").exists() and (job / "job.json").exists()
    assert (job / "06-train" / "run" / "summary.json").exists()
    assert not (job / "06-train" / "run" / "model.pt").exists()
    assert not (corpus / ".done.json").exists()
    assert not (corpus / "root" / "datasets" / "raw").exists()


def test_prune_keeps_the_newest_and_protected(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    for name in ("c", "b", "a"):
        (jobs / name / "01-x").mkdir(parents=True)
        (jobs / name / "01-x" / "big.bin").write_bytes(b"x")
    stripped = cleanup.prune_job_dirs(jobs, ["c", "b", "a"], keep=1, protect={"a"})
    assert stripped == ["b"]
    assert (jobs / "c" / "01-x" / "big.bin").exists()
    assert (jobs / "a" / "01-x" / "big.bin").exists()


def _big_job(jobs: Path, name: str, shipped: Path) -> Path:
    from training.spec import Layout

    layout = Layout(jobs / name)
    assets = layout.overlay_datasets / "assets"
    assets.mkdir(parents=True)
    (assets / "backgrounds").symlink_to(shipped)
    (assets / "sprites.records.json").write_bytes(b"x" * 1000)
    layout.corpus_result.write_text('{"version": 3}')
    layout.marker("corpus").write_text("{}")
    (layout.train_run / "checkpoints").mkdir(parents=True)
    (layout.train_run / "checkpoints" / "last.ckpt").write_bytes(b"x" * 2000)
    (layout.train_run / "convnext-base-classifier-aabb.pt").write_bytes(b"blob")
    (layout.train_run / "summary.json").write_text("{}")
    layout.marker("train").write_text("{}")
    layout.logs.mkdir()
    (layout.logs / "03-corpus.log").write_text("log")
    return layout.job_dir


def test_drop_intermediates_takes_the_asset_tree_and_checkpoints_only(tmp_path: Path) -> None:
    from training.spec import Layout

    shipped = tmp_path / "datasets"
    shipped.mkdir()
    (shipped / "image.jpg").write_bytes(b"x")
    job = _big_job(tmp_path / "jobs", "job-a", shipped)
    layout = Layout(job)

    assert cleanup.drop_intermediates(job) >= 3000
    assert (shipped / "image.jpg").exists(), "the link into the datasets was followed"
    assert not layout.root.exists() and not layout.marker("corpus").exists()
    assert not (layout.train_run / "checkpoints").exists()
    assert layout.corpus_result.exists() and (layout.train_run / "summary.json").exists()
    assert (layout.train_run / "convnext-base-classifier-aabb.pt").exists()
    assert layout.marker("train").exists() and (layout.logs / "03-corpus.log").exists()
    assert cleanup.drop_intermediates(job) == 0, "once is enough"


def test_prune_corpus_keeps_current_the_newest_and_protected(tmp_path: Path) -> None:
    store = tmp_path / "corpus"
    for version in (1, 2, 3, 4):
        (store / f"v{version}").mkdir(parents=True)
    (store / ".staging-v2").mkdir()
    (store / "current").symlink_to("v3")
    assert cleanup.prune_corpus(store, keep=1, protect={1}) == [2]
    assert sorted(p.name for p in store.iterdir()) == ["current", "v1", "v3", "v4"]


def test_only_a_job_that_never_ran_is_an_orphan(tmp_path: Path) -> None:
    job = tmp_path / "job-a"
    (job / "captures" / "78").mkdir(parents=True)
    (job / "job.json").write_text("{}")
    assert cleanup.is_orphan(job)
    (job / "01-preflight").mkdir()
    assert not cleanup.is_orphan(job)
    (job / "01-preflight").rmdir()
    (job / "logs").mkdir()
    assert not cleanup.is_orphan(job)


def test_background_photos_are_found_like_the_generator_finds_them(settings: Settings) -> None:
    directory = settings.backgrounds_dir
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("a.png", "b.JPG", "c.jpeg", "d.Jpeg", "notes.txt"):
        (directory / name).write_bytes(b"x")
    (directory / "sub.jpg").mkdir()
    assert [p.name for p in settings.background_files()] == ["a.png", "b.JPG", "c.jpeg", "d.Jpeg"]
