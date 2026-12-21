"""A station in a temporary directory: registry with a base bundle, captures, station.toml."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from enaible2_core.bag import pool
from enaible2_core.bag.policy import EvidenceSet, PoolSettings, Sampling, refit
from enaible2_core.bundle import ClassEntry, ClassTable, Registry, Sam3Ref, SuperclassPoint, build_bundle
from enaible2_core.bundle.io import sha256_file
from training.runner import Runner
from training.settings import Settings
from training.store import JobStore

NEW_CLASS = 78
BASE_WEIGHTS = "b" * 64

STATION_TOML = """
[teach]
exemplars = 1
placements = 1
shake_cycles = 0
images_during_shake = 0

[training]
epochs = 2
keep_bundles = 3

[corpus]
train_scenes_start = 1200
train_scenes_max = 1500
cal_scenes = 1000
"""


def make_base_bundle(models: Path, tmp: Path) -> str:
    sam3 = models / "sam3" / "sam3.pt"
    sam3.parent.mkdir(parents=True, exist_ok=True)
    sam3.write_bytes(b"sam3")
    rng = np.random.default_rng(1)
    cands = np.array([[1, 0], [0, 0]], dtype=np.int64)
    cases, labels = [], []
    for i in range(300):
        good = i < 100
        s = rng.uniform(2, 5) if good else rng.uniform(-3, 1)
        lg = np.array([s, 0.0])
        cases.append(pool.Evidence(cands, 0, (lg - np.log(np.exp(lg).sum()),), (False,), 1.0))
        labels.append(int(good))
    evidence = EvidenceSet(tuple(cases), np.array(labels), BASE_WEIGHTS, 1.0, Sampling())
    evidence_path = evidence.save(tmp / "base-ev.npz")
    policy = refit(evidence, PoolSettings(accept_target=0.02, final_target=0.05), check_edge=False)
    classifier = tmp / "base.pt"
    classifier.write_bytes(b"base weights")
    staging = build_bundle(
        tmp / "staging",
        classifier=classifier,
        state_dict_sha256=BASE_WEIGHTS,
        arch="convnext_base",
        class_table=ClassTable(
            class_ids=(0, 1),
            classes=(
                ClassEntry(class_id=0, part_number="100-001"),
                ClassEntry(class_id=1, part_number="100-002"),
            ),
        ),
        sam3=Sam3Ref(
            checkpoint="sam3/sam3.pt",
            sha256=sha256_file(sam3),
            tag="test",
            operating_point={
                name: SuperclassPoint(conf=0.68, nms=0.49) for name in ("screw", "washer", "nut")
            },
        ),
        policy=policy,
        evidence=evidence_path,
        metrics={"eval_bags_frr": 0.14},
        created_at="2025-03-01T10:00:00+00:00",
        label="factory",
    )
    registry = Registry(models)
    bundle_id = registry.install(staging, status="active")
    registry.mark_factory(bundle_id)
    registry.activate(bundle_id, deep=False)
    return bundle_id


def write_captures(captures: Path, class_id: int, n: int = 2, *, detections: bool = True) -> None:
    directory = captures / str(class_id)
    directory.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (directory / f"cap{i}.jpg").write_bytes(b"\xff\xd8jpg\xff\xd9")
        sidecar = {
            "capture_id": f"cap{i}",
            "class_id": class_id,
            "exemplar": 0,
            "placement": 0,
            "index": i,
            "kind": "still",
            "created_at": "2025-03-28T10:00:00+00:00",
            "width": 100,
            "height": 80,
            "detections": [
                {
                    "box_xywh": [10, 10, 30, 20],
                    "score": 0.9,
                    "superclass": "screw",
                    "mask": {"size": [80, 100], "counts": "abc"},
                }
            ]
            if detections
            else [],
        }
        (directory / f"cap{i}.json").write_text(json.dumps(sidecar))


@pytest.fixture
def station(tmp_path: Path) -> Path:
    root = tmp_path / "station"
    for sub in ("config", "models", "data/captures", "datasets", "work", "cache"):
        (root / sub).mkdir(parents=True)
    (root / "config" / "station.toml").write_text(STATION_TOML)
    make_base_bundle(root / "models", tmp_path)
    write_captures(root / "data" / "captures", NEW_CLASS)
    return root


@pytest.fixture
def empty_station(tmp_path: Path) -> Path:
    root = tmp_path / "fresh"
    for sub in ("config", "models", "data/captures", "datasets/backgrounds", "work", "cache"):
        (root / sub).mkdir(parents=True)
    (root / "config" / "station.toml").write_text(STATION_TOML)
    write_captures(root / "data" / "captures", NEW_CLASS)
    write_captures(root / "data" / "captures", NEW_CLASS + 1)
    return root


def settings_for(station: Path, **changes: object) -> Settings:
    base = Settings(
        station_root=station,
        config_file=station / "config" / "station.toml",
        models_dir=station / "models",
        captures_dir=station / "data" / "captures",
        datasets_dir=station / "datasets",
        corpus_dir=station / "corpus",
        work_dir=station / "work",
        cache_dir=station / "cache",
        fake_stages=True,
        fake_stage_seconds=0.02,
        min_free_disk_gb=0.0,
        stage_min_free_disk_gb=0.0,
        kill_grace_s=2.0,
        code_commit="test",
        ptrain_commit="test",
    )
    return replace(base, **changes)  # type: ignore[arg-type]


@pytest.fixture
def settings(station: Path) -> Settings:
    base = Settings(
        station_root=station,
        config_file=station / "config" / "station.toml",
        models_dir=station / "models",
        captures_dir=station / "data" / "captures",
        datasets_dir=station / "datasets",
        corpus_dir=station / "corpus",
        work_dir=station / "work",
        cache_dir=station / "cache",
        fake_stages=True,
        fake_stage_seconds=0.02,
        min_free_disk_gb=0.0,
        stage_min_free_disk_gb=0.0,
        kill_grace_s=2.0,
        code_commit="test",
        ptrain_commit="test",
    )
    return replace(base)


@pytest.fixture
def runner(settings: Settings) -> Iterator[Runner]:
    store = JobStore(settings.db_path)
    # No known GPU: the first job shows the budget as its remaining time (`test_eta`).
    instance = Runner(settings, store, gpu_name=lambda: None)
    instance.start()
    yield instance
    instance.stop()
    store.close()


def wait_status(runner: Runner, job_id: str, statuses: set[str], timeout: float = 60.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = runner.store.get(job_id)
        if state is not None and state.status in statuses:
            return state.status
        time.sleep(0.05)
    state = runner.store.get(job_id)
    raise AssertionError(f"{job_id} stayed {state.status if state else None}: {state.error if state else ''}")


def wait_stage(runner: Runner, job_id: str, stage: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = runner.store.get(job_id)
        if state is not None and state.stage == stage and state.status == "running":
            return
        time.sleep(0.02)
    raise AssertionError(f"stage {stage} never reached")
