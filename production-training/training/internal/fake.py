"""Fast stand-ins for the train stages (PTRAIN_FAKE_STAGES=1), for tests and development.

They write the same files as the real stages; the pool fit computes a real policy, so the
candidate bundle is valid. Controls:

- PTRAIN_FAKE_STAGE_SECONDS: duration of each stand-in (default 0.2)
- PTRAIN_FAKE_FAIL=<stage>: this stage exits with 1
- PTRAIN_FAKE_RECALL, PTRAIN_FAKE_FRR: recall of the job's classes, FRR on the evaluation set
- PTRAIN_FAKE_DEGRADE=<id>,...: these classes lose 20 points in the class report
- PTRAIN_FAKE_EDGE=1, PTRAIN_FAKE_ABOVE_TARGET=1: pool fit warnings
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from enaible2_core.bundle.io import atomic_write_text
from training.settings import Settings
from training.spec import JobSpec, Layout

BLOB_NAME = "convnext_base-classifier-aabb.pt"


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, indent=1) + "\n")


def weights_hash(spec: JobSpec) -> str:
    return hashlib.sha256(f"fake-weights:{spec.job_id}".encode()).hexdigest()


def run(spec: JobSpec, layout: Layout, settings: Settings, stage: str, *, class_id: int | None = None) -> int:
    print(f"[fake] {stage} {class_id if class_id is not None else ''}", flush=True)
    time.sleep(settings.fake_stage_seconds)
    if os.environ.get("PTRAIN_FAKE_FAIL") == stage:
        print(f"[fake] {stage}: failed on purpose", flush=True)
        return 1
    globals()[f"_{stage}"](spec, layout, class_id=class_id)
    print(f"[fake] {stage} done", flush=True)
    return 0


def _sprites(spec: JobSpec, layout: Layout, *, class_id: int | None) -> None:
    assert class_id is not None
    out = layout.sprites_dir / str(class_id)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(3):
        data = f"sprite {class_id} {i}".encode()
        digest = hashlib.sha256(data).hexdigest()
        (out / f"{digest[:12]}.png").write_bytes(data)
        records.append(
            {
                "content_hash": digest,
                "class_id": class_id,
                "scene": f"station:{class_id}:e{i}",
                "file": f"{digest[:12]}.png",
                "source_library": "station-captures",
                "original_path": f"fake-{i}.jpg",
                "width": 40,
                "height": 80,
                "qc": {
                    "has_alpha": True,
                    "area_px": 2000,
                    "components": 1,
                    "border_touch_fraction": 0.0,
                    "fill_fraction": 0.6,
                    "violations": [],
                },
                "round": 1,
            }
        )
    _write(out / "records.json", records)


def _corpus(spec: JobSpec, layout: Layout, *, class_id: int | None) -> None:
    version = 1
    store = layout.corpus_store
    if store is not None:
        store.mkdir(parents=True, exist_ok=True)
        numbers = [int(p.name[1:]) for p in store.glob("v*") if p.name[1:].isdigit()]
        version = max(numbers, default=0) + 1
        target = store / f"v{version}"
        target.mkdir()
        _write(target / "state.json", {"version": version, "classes": list(spec.class_order)})
        link = store / ".current-fake"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(target.name)
        link.replace(store / "current")
    _write(
        layout.corpus_result,
        {
            "version": version,
            "job": {"full_build": version == 1, "sam3_scenes": 20, "rounds": 1},
            "sizes": {"train": spec.corpus.train_scenes, "cal": spec.corpus.cal_scenes},
            "fake": True,
        },
    )


def _sets(spec: JobSpec) -> list[str]:
    return [*(["eval-bags"] if spec.eval_bags else []), "synth-holdout"]


def _train(spec: JobSpec, layout: Layout, *, class_id: int | None) -> None:
    run = layout.train_run
    class_ids = list(spec.class_order)
    report = _class_report(spec, candidate=True)
    metrics: dict[str, float] = {}
    sets: dict[str, dict[str, dict[str, dict[str, float]]]] = report["sets"]  # type: ignore[assignment]
    targets = [(run, "")] + ([(run / "ema", "-ema")] if spec.ema_decay else [])
    for directory, suffix in targets:
        directory.mkdir(parents=True, exist_ok=True)
        blob = directory / BLOB_NAME
        blob.write_bytes(f"fake blob {spec.job_id}{suffix}".encode())
        _write(
            blob.with_suffix(".meta.json"),
            {"state_dict_sha256": weights_hash(spec), "class_ids": class_ids, "arch": "convnext_base"},
        )
        _write(directory / "class_report.json", report)
        for name, block in sets.items():
            metrics[f"eval/{name}{suffix}/accuracy"] = 0.95
            for c, entry in block["per_class"].items():
                metrics[f"eval/{name}{suffix}/per_class/{c}/recall"] = entry["recall"]
    _write(run / "summary.json", {"metrics": metrics, "class_ids": class_ids, "selection": "best"})
    _write(
        layout.train_progress,
        {
            "epochs": spec.epochs,
            "done_epochs": spec.epochs,
            "step": 0,
            "steps": 10,
            "epoch_seconds": [0.001] * spec.epochs,
            "fit_done": True,
            "fit_done_monotonic": time.monotonic(),
        },
    )


def _base_class_report(spec: JobSpec, layout: Layout, *, class_id: int | None) -> None:
    _write(layout.base_class_report, _class_report(spec, candidate=False))


def _class_report(spec: JobSpec, *, candidate: bool) -> dict[str, object]:
    recall = float(os.environ.get("PTRAIN_FAKE_RECALL", "0.97"))
    degrade = {int(c) for c in os.environ.get("PTRAIN_FAKE_DEGRADE", "").split(",") if c.strip()}
    columns = list(spec.class_order) if candidate else list(spec.base_class_ids)
    new = set(spec.appended_class_ids)

    def recall_of(class_id: int, offset: float) -> float:
        if candidate and class_id in spec.new_class_ids:
            return recall
        value = 0.9 - 0.01 * (class_id % 7) + offset + (0.02 if candidate else 0.0)
        if candidate and class_id in degrade:
            value -= 0.2
        return round(min(1.0, max(0.0, value)), 4)

    def block(ids: list[int], offset: float, support: int) -> dict[str, object]:
        per_class = {str(c): {"recall": recall_of(c, offset), "support": support} for c in ids}
        pairs = [
            {
                "true_id": c,
                "pred_id": ids[(i + 1) % len(ids)],
                "count": 3 + i,
                "share": round((3 + i) / support, 6),
            }
            for i, c in enumerate(ids)
            if len(ids) > 1
        ]
        return {
            "instances": support * len(ids),
            "unseen_classes": [],
            "unseen_instances": 0,
            "per_class": per_class,
            "confusions": sorted(pairs, key=lambda p: -int(p["count"]))[:25],  # type: ignore[call-overload]
        }

    sets: dict[str, dict[str, object]] = {}
    if spec.eval_bags:
        sets["eval-bags"] = block([c for c in columns if c not in new], 0.0, 120)
    sets["synth-holdout"] = block(columns, 0.03, 400)
    if not candidate and new:
        sets["synth-holdout"]["unseen_classes"] = sorted(new)
    return {
        "schema_version": 1,
        "source": {"kind": "training" if candidate else "blob", "fake": True},
        "class_ids": columns,
        "sets": sets,
    }


def _synth_logits(spec: JobSpec, layout: Layout, *, class_id: int | None) -> None:
    import numpy as np

    prefix = layout.synth_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(prefix.with_name(prefix.name + "-ids.npy"), np.array([str(i) for i in range(10)]))
    np.save(prefix.with_name(prefix.name + "-logits.npy"), np.zeros((10, 3), dtype=np.float32))
    np.save(prefix.with_name(prefix.name + "-truth.npy"), np.zeros(10, dtype=np.int64))


def _pool_fit(spec: JobSpec, layout: Layout, *, class_id: int | None) -> None:
    import numpy as np

    from enaible2_core.bag import pool
    from enaible2_core.bag.policy import EvidenceSet, PoolSettings, Sampling, above_target, refit

    rng = np.random.default_rng(1)
    candidates = np.array([[1, 0], [0, 0]], dtype=np.int64)
    cases, labels = [], []
    for i in range(300):
        good = i < 100
        score = rng.uniform(2, 5) if good else rng.uniform(-3, -0.5)
        logits = np.array([score, 0.0])
        cases.append(pool.Evidence(candidates, 0, (logits - np.log(np.exp(logits).sum()),), (False,), 1.0))
        labels.append(int(good))
    evidence = EvidenceSet(tuple(cases), np.array(labels), weights_hash(spec), 1.0, Sampling())
    out = layout.pool_dir
    out.mkdir(parents=True, exist_ok=True)
    evidence.save(out / "evidence-synth.npz")
    # Looser targets so that 200 negatives suffice.
    settings = PoolSettings(
        w_out=spec.pool.w_out,
        accept_target=0.02,
        final_target=0.05,
        accept_at=spec.pool.accept_at,
        final_at=spec.pool.final_at,
    )
    policy = refit(evidence, settings, check_edge=False)
    policy.save(out / "pool_policy.json")
    edge = os.environ.get("PTRAIN_FAKE_EDGE") == "1"
    above = above_target(policy) or os.environ.get("PTRAIN_FAKE_ABOVE_TARGET") == "1"
    measured = {}
    if spec.eval_bags:
        frr = float(os.environ.get("PTRAIN_FAKE_FRR", "0.12"))
        measured["eval-bags"] = {"correct": 456, "faulty": 3648, "false_accepts": 0, "frr": frr}
    _write(
        out / "pool_fit_report.json",
        {
            "schema_version": 1,
            "status": "ok",
            "state_dict_sha256": weights_hash(spec),
            "edge_near": edge,
            "collapsed": False,
            "thresholds": "fixed" if settings.manual else "fit",
            "above_target": above,
            "warnings": [name for name, hit in (("edge_near", edge), ("above_target", above)) if hit],
            "measured": measured,
        },
    )
