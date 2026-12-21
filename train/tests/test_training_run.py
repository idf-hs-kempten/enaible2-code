from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf

from enaible2_train.training import run
from tests.helpers import CLASSES, TINY, corpus, tiny_blob


def _settings(value: str) -> Any:
    return OmegaConf.create({"runtime": {"resume": value}})


def _checkpoint(path: Path, state: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state or {}, "epoch": 3}, path)
    return path


class TestResume:
    def test_never_is_the_default(self, tmp_path: Path) -> None:
        _checkpoint(tmp_path / "checkpoints" / "last.ckpt")
        assert run.resume_checkpoint(_settings("never"), tmp_path) is None
        assert run.resume_checkpoint(OmegaConf.create({}), tmp_path) is None

    def test_auto_continues_from_last_ckpt(self, tmp_path: Path) -> None:
        assert run.resume_checkpoint(_settings("auto"), tmp_path) is None
        last = _checkpoint(tmp_path / "checkpoints" / "last.ckpt")
        assert run.resume_checkpoint(_settings("auto"), tmp_path) == last

    def test_a_torn_last_ckpt_is_set_aside_and_the_run_starts_over(self, tmp_path: Path) -> None:
        last = tmp_path / "checkpoints" / "last.ckpt"
        last.parent.mkdir(parents=True)
        last.write_bytes(b"half written")
        assert run.resume_checkpoint(_settings("auto"), tmp_path) is None
        assert not last.exists() and (last.parent / "last.ckpt.broken").is_file()

    def test_an_explicit_path_must_exist_and_load(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            run.resume_checkpoint(_settings(str(tmp_path / "x.ckpt")), tmp_path)
        bad = tmp_path / "bad.ckpt"
        bad.write_bytes(b"x")
        with pytest.raises(ValueError, match="unreadable"):
            run.resume_checkpoint(_settings(str(bad)), tmp_path)
        good = _checkpoint(tmp_path / "good.ckpt")
        assert run.resume_checkpoint(_settings(str(good)), tmp_path) == good


class _Model:
    def __init__(self) -> None:
        self.loaded: dict[str, Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {"weight": torch.zeros(2)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.loaded = state


class TestSelection:
    def test_the_best_checkpoint_is_loaded(self, tmp_path: Path) -> None:
        path = _checkpoint(tmp_path / "best.ckpt", {"weight": torch.zeros(2)})
        model = _Model()
        assert run.restore_selection(model, path) == "best"  # type: ignore[arg-type]
        assert model.loaded is not None

    def test_a_checkpoint_of_another_architecture_is_refused(self, tmp_path: Path) -> None:
        path = _checkpoint(tmp_path / "best.ckpt", {"other": torch.zeros(2)})
        with pytest.raises(RuntimeError, match="does not match"):
            run.restore_selection(_Model(), path)  # type: ignore[arg-type]

    def test_a_missing_checkpoint_keeps_the_last_epoch(self, tmp_path: Path) -> None:
        assert run.restore_selection(_Model(), tmp_path / "missing.ckpt") is None  # type: ignore[arg-type]

    def test_a_torn_best_falls_back_to_last(self, tmp_path: Path) -> None:
        best = tmp_path / "best.ckpt"
        best.write_bytes(b"half")
        _checkpoint(tmp_path / "last.ckpt", {"weight": torch.ones(2)})
        model = _Model()
        assert run.restore_selection(model, best) == "last"  # type: ignore[arg-type]
        assert model.loaded is not None and float(model.loaded["weight"][0]) == 1.0

    def test_torn_best_and_last_are_set_aside(self, tmp_path: Path) -> None:
        best, last = tmp_path / "best.ckpt", tmp_path / "last.ckpt"
        best.write_bytes(b"half")
        last.write_bytes(b"half too")
        with pytest.raises(RuntimeError, match="unreadable"):
            run.restore_selection(_Model(), best)  # type: ignore[arg-type]
        assert (tmp_path / "best.ckpt.broken").is_file()
        assert (tmp_path / "last.ckpt.broken").is_file()


def test_ema_metrics_get_their_own_set_names() -> None:
    renamed = run.ema_names({"eval/synth-holdout/per_class/3/recall": 0.5, "val/loss": 1.0})
    assert renamed == {"eval/synth-holdout-ema/per_class/3/recall": 0.5}


def test_the_class_order_must_not_repeat_a_class() -> None:
    config = SimpleNamespace(data=SimpleNamespace(class_ids=(3, 1, 3)))
    with pytest.raises(ValueError, match="twice"):
        run.class_order_of(config)  # type: ignore[arg-type]


def _train(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    data = corpus(tmp_path / "corpus")
    out = tmp_path / "run"
    argv = [
        sys.executable,
        "-m",
        "enaible2_train.training.run",
        *extra,
        f"data.dataset={data['train']}",
        f"data.split={data['train_split']}",
        f"paths.images={data['images']}",
        f"eval_sets.0.dataset={data['cal']}",
        f"eval_sets.0.split={data['cal_split']}",
        "eval_sets.0.split_part=train",
        "optim.epochs=2",
        *TINY,
        f"hydra.run.dir={out}",
    ]
    return subprocess.run(
        argv, cwd=Path(run.CONF).parent, capture_output=True, text=True, timeout=600, check=False
    )


def test_a_station_run_writes_blob_report_and_summary(tmp_path: Path) -> None:
    done = _train(
        tmp_path,
        "+experiment=station-full",
        "data.class_ids=[2,0,1]",
        "model.ema_decay=0.9",
    )
    assert done.returncode == 0, done.stderr[-3000:]
    out = tmp_path / "run"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["class_ids"] == [2, 0, 1]
    assert summary["selection"] == "best"
    assert summary["ema"]["dir"] == "ema"
    metrics = summary["metrics"]
    for class_id in CLASSES:
        assert f"eval/synth-holdout/per_class/{class_id}/recall" in metrics
        assert f"eval/synth-holdout-ema/per_class/{class_id}/recall" in metrics
    for directory in (out, out / "ema"):
        assert len(list(directory.glob("*-classifier-*.pt"))) == 1
        report = json.loads((directory / "class_report.json").read_text())
        assert set(report["sets"]) == {"synth-holdout"}
        assert (directory / "predictions.jsonl").is_file() and (directory / "logits.npy").is_file()
    assert (out / "checkpoints" / "last.ckpt").is_file()


def test_an_anchor_run_starts_from_the_blob_by_class_id(tmp_path: Path) -> None:
    from enaible2_core.modelspec import blob

    base = tiny_blob(tmp_path / "base" / "resnet18-classifier-aabb.pt", classes=(1, 5, 0))
    done = _train(
        tmp_path,
        "+experiment=station-anchor",
        f"extend.from_blob={base}",
        "data.class_ids=[0,1,2]",
    )
    assert done.returncode == 0, done.stderr[-3000:]
    (path,) = (tmp_path / "run").glob("*-classifier-*.pt")
    spec, _ = blob.load(path)
    assert spec.class_ids == (0, 1, 2)
