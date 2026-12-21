from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from enaible2_train.bag import policy_fit as pf
from enaible2_train.bag import synth_logits

CLASSES = (3, 5, 8)


def _blob(path: Path) -> str:
    import torch
    from enaible2_core.artifacts.checkpoint_hash import state_dict_sha256

    state = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    torch.save({"spec": {"class_ids": list(CLASSES)}, "state_dict": state}, path)
    return str(state_dict_sha256(state))


def _logits(truth: list[int], rng: np.random.Generator) -> np.ndarray:
    logits = rng.normal(0.0, 1.0, (len(truth), len(CLASSES))).astype(np.float32)
    logits[np.arange(len(truth)), truth] += 4.0
    return logits


def _scenes(n: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scene in range(n):
        for part in range(int(rng.integers(2, 5))):
            rows.append(
                {
                    "capture_id": f"s{scene:03d}",
                    "annotation_id": scene * 1000 + part,
                    "class_id": int(rng.choice(CLASSES)),
                    "shot_index": 0,
                    "box_source": "truth",
                }
            )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def corpus(tmp_path: Path) -> dict[str, Path]:
    rng = np.random.default_rng(0)
    checkpoint = tmp_path / "convnext_base-classifier-aabb.pt"
    digest = _blob(checkpoint)
    rows = _scenes(40, rng)
    instances = _write_jsonl(tmp_path / "instances.jsonl", rows)
    truth = [CLASSES.index(r["class_id"]) for r in rows]
    prefix = tmp_path / "synth"
    synth_logits.write(
        prefix,
        rows,
        _logits(truth, rng),
        np.asarray(truth),
        {"state_dict_sha256": digest, "class_ids": list(CLASSES)},
    )
    return {"checkpoint": checkpoint, "instances": instances, "prefix": prefix}


def _argv(corpus: dict[str, Path], out: Path) -> list[str]:
    return [
        "--checkpoint",
        str(corpus["checkpoint"]),
        "--synth-logits",
        str(corpus["prefix"]),
        "--synth-instances",
        str(corpus["instances"]),
        "--synth-bags",
        "1000",
        "--allow-fewer-bags",
        "--faulty-per-bag",
        "3",
        "--warn-only",
        "--workers",
        "1",
        "--out",
        str(out),
    ]


def test_without_a_real_set_the_fit_is_synthetic_only(
    corpus: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "pool"
    assert pf.main(_argv(corpus, out)) == 0

    report = json.loads((out / pf.REPORT_FILE).read_text())
    assert report["status"] == "ok"
    assert report["measured"] == {}
    assert report["synth_bags_used"] == 40
    assert report["thresholds"] == "fixed"
    for key in ("collapsed", "above_target", "edge_near", "synth_false_accepts", "warnings"):
        assert key in report
    assert (out / pf.POLICY_FILE).is_file()
    assert (out / pf.EVIDENCE_FILE).is_file()


def _rewrite_logits(corpus: dict[str, Path], *, correct: bool) -> None:
    """Every crop classified without a mistake, or every crop as the same wrong class."""
    rows = [json.loads(line) for line in corpus["instances"].read_text().splitlines()]
    truth = np.asarray([CLASSES.index(r["class_id"]) for r in rows])
    logits = np.zeros((len(rows), len(CLASSES)), dtype=np.float32)
    logits[np.arange(len(rows)), truth if correct else (truth + 1) % len(CLASSES)] = 8.0
    meta = json.loads(Path(f"{corpus['prefix']}-meta.json").read_text())
    synth_logits.write(corpus["prefix"], rows, logits, truth, meta)


def test_a_classifier_without_a_mistake_is_not_sharpened(
    corpus: dict[str, Path], tmp_path: Path
) -> None:
    _rewrite_logits(corpus, correct=True)
    out = tmp_path / "pool"
    assert pf.main(_argv(corpus, out)) == 0
    report = json.loads((out / pf.REPORT_FILE).read_text())
    assert report["temperature"] == 1.0 and "temperature_at_bound" in report["warnings"]
    assert json.loads((out / pf.POLICY_FILE).read_text())["temperature"] == 1.0


def test_a_classifier_that_is_always_wrong_still_fails(
    corpus: dict[str, Path], tmp_path: Path
) -> None:
    _rewrite_logits(corpus, correct=False)
    out = tmp_path / "pool"
    assert pf.main(_argv(corpus, out)) == 1
    assert "bound" in json.loads((out / pf.REPORT_FILE).read_text())["error"]


def test_a_real_set_is_measured(corpus: dict[str, Path], tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    rows: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    for bag in range(12):
        bom = {3: 2, 5: 1} if bag % 2 else {8: 1, 5: 2}
        units.append({"capture_id": f"r{bag}", "bom": {str(k): v for k, v in bom.items()}})
        for shot in range(2):
            for class_id, quantity in bom.items():
                for _ in range(quantity):
                    rows.append(
                        {
                            "capture_id": f"r{bag}",
                            "shot_index": shot,
                            "annotation_id": len(rows) + 1,
                            "class_id": class_id,
                        }
                    )
    run = tmp_path / "run"
    run.mkdir()
    _write_jsonl(run / "predictions.jsonl", [{"annotation_id": r["annotation_id"]} for r in rows])
    np.save(run / "logits.npy", _logits([CLASSES.index(r["class_id"]) for r in rows], rng))
    real = [
        "--real-run",
        str(run),
        "--units",
        str(_write_jsonl(tmp_path / "units.jsonl", units)),
        "--real-instances",
        str(_write_jsonl(tmp_path / "real-instances.jsonl", rows)),
    ]
    out = tmp_path / "pool"
    assert pf.main([*_argv(corpus, out), *real]) == 0

    measured = json.loads((out / pf.REPORT_FILE).read_text())["measured"][pf.REAL_SET]
    assert measured["correct"] == 12
    assert measured["faulty"] > 0
    assert 0 <= measured["false_accepts"] <= measured["faulty"]
    assert 0.0 <= measured["frr"] <= 1.0


def test_the_real_set_arguments_go_together(corpus: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        pf.main([*_argv(corpus, tmp_path / "pool"), "--real-run", str(tmp_path)])


def test_logits_of_other_weights_are_refused(corpus: dict[str, Path], tmp_path: Path) -> None:
    meta = Path(f"{corpus['prefix']}-meta.json")
    meta.write_text(json.dumps({"state_dict_sha256": "0" * 64, "class_ids": list(CLASSES)}))
    out = tmp_path / "pool"
    assert pf.main(_argv(corpus, out)) == 1
    report = json.loads((out / pf.REPORT_FILE).read_text())
    assert report["status"] == "error"
    assert not (out / pf.POLICY_FILE).exists()


def test_bags_are_counted_by_their_correct_case() -> None:
    # Three bags; the second yielded only two faulty cases.
    labels = np.array([1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0])
    assert pf.bags_in(labels) == 3


def test_the_interval_brackets_the_rate_and_narrows_with_more_cases() -> None:
    low, high = pf.clopper_pearson(3, 300)
    assert low < 0.01 < high
    wide = high - low
    low, high = pf.clopper_pearson(30, 3000)
    assert high - low < wide
    assert pf.clopper_pearson(0, 0) == (0.0, 1.0)
    assert pf.clopper_pearson(0, 100)[0] == 0.0
