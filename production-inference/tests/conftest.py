"""Fixtures: a tiny but real registry, a fake pipeline and a service. No GPU or SAM3 needed."""

from __future__ import annotations

import io
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from enaible2_core.artifacts import state_dict_sha256
from enaible2_core.bag import pool
from enaible2_core.bag.policy import EvidenceSet, PoolSettings, Sampling, refit
from enaible2_core.bundle import (
    Bundle,
    ClassEntry,
    ClassTable,
    Registry,
    Sam3Ref,
    SuperclassPoint,
    build_bundle,
)
from enaible2_core.bundle.io import sha256_file
from inference.pipeline import DetectedInstance, ShotAnalysis, calibrated
from inference.settings import ServiceSettings

CLASS_IDS = (2, 3, 5, 7)


def synthetic_evidence(sha: str, seed: int = 0, n_pos: int = 300, n_neg: int = 300) -> EvidenceSet:
    rng = np.random.default_rng(seed)
    candidates = np.array([[1, 0], [0, 1]], dtype=np.int64)
    cases = []
    labels = []
    for label, count in ((1, n_pos), (0, n_neg)):
        for _ in range(count):
            p = rng.uniform(0.9, 0.999) if label else rng.uniform(0.01, 0.5)
            share = np.array([p, 1 - p])
            cases.append(pool.Evidence(candidates, 0, (np.log(share),), (False,), 1.0))
            labels.append(label)
    return EvidenceSet(
        cases=tuple(cases),
        labels=np.asarray(labels),
        state_dict_sha256=sha,
        temperature=1.0,
        sampling=Sampling(),
    )


def make_bundle(root: Path, staging: Path, *, seed: int, label: str) -> str:
    state = {"w": torch.full((2, 2), float(seed)), "b": torch.zeros(2)}
    sha = state_dict_sha256(state)
    blob_path = staging / f"blob-{seed}.pt"
    torch.save({"blob_version": 1, "arch": "tiny", "state_dict": state}, blob_path)
    evidence = synthetic_evidence(sha, seed)
    evidence_path = evidence.save(staging / f"evidence-{seed}.npz")
    policy = refit(evidence, PoolSettings())
    sam3_file = root / "sam3" / "fake.pt"
    sam3_file.parent.mkdir(parents=True, exist_ok=True)
    if not sam3_file.exists():
        sam3_file.write_bytes(b"not really sam3")
    table = ClassTable(
        class_ids=CLASS_IDS,
        classes=tuple(
            ClassEntry(class_id=c, part_number=f"100-{c:03d}", description=f"Part {c}") for c in CLASS_IDS
        ),
    )
    sam3 = Sam3Ref(
        checkpoint="sam3/fake.pt",
        sha256=sha256_file(sam3_file),
        operating_point={"screw": SuperclassPoint(conf=0.6, nms=0.5)},
    )
    directory = build_bundle(
        staging / f"stage-{seed}",
        classifier=blob_path,
        state_dict_sha256=sha,
        arch="tiny",
        class_table=table,
        sam3=sam3,
        policy=policy,
        evidence=evidence_path,
        label=label,
        created_at=f"2025-01-2{seed}T10:00:00+00:00",
    )
    return Registry(root).install(directory)


@pytest.fixture(scope="session")
def registry_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("registry-template")
    staging = tmp_path_factory.mktemp("staging")
    first = make_bundle(root, staging, seed=1, label="factory")
    make_bundle(root, staging, seed=2, label="+ class")
    registry = Registry(root)
    registry.mark_factory(first)
    registry.activate(first, reason="test", deep=False)
    return root


def encode_png(size: tuple[int, int] = (64, 48), colour: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


def encode_jpg(size: tuple[int, int] = (64, 48), colour: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


Scenario = Callable[[Image.Image], list[int]]
"""Image → the class id of every instance the fake 'sees'."""


class FakePipeline:
    def __init__(self, bundle: Bundle, device: str, controller: FakeController) -> None:
        self.bundle_id = bundle.bundle_id
        self.device = device
        self.class_ids = tuple(int(c) for c in bundle.classes.class_ids)
        self.controller = controller
        self.closed = False

    def _classes(self, image: Image.Image) -> list[int]:
        return self.controller.scenario(image)

    def detect(self, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]:
        return self._detect(self.controller, image, self._classes(image))

    @staticmethod
    def _detect(
        controller: FakeController, image: Image.Image, seen: list[int] | None = None
    ) -> tuple[list[DetectedInstance], dict[str, float]]:
        controller.maybe_block()
        found = []
        for i, _c in enumerate(controller.scenario(image) if seen is None else seen):
            mask = np.zeros((image.size[1], image.size[0]), dtype=bool)
            if controller.mask_rect is not None:
                y0, y1, x0, x1 = controller.mask_rect
                mask[y0:y1, x0:x1] = True
                box = (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            else:
                mask[1:5, 1 + i : 3 + i] = True
                box = (1.0 + i, 1.0, 2.0, 4.0)
            found.append(DetectedInstance("screw", box, 0.9, 0.5, mask))
        return found, {"detect_ms": 1.0}

    def analyse(self, image: Image.Image, *, temperature: float) -> ShotAnalysis:
        self.controller.maybe_block()
        if self.controller.fail_analyse:
            raise RuntimeError("simulated CUDA error")
        seen = self._classes(image)
        logits = np.full((len(seen), len(self.class_ids)), -4.0, dtype=np.float32)
        for row, class_id in enumerate(seen):
            logits[row, self.class_ids.index(class_id)] = 6.0
        detections = [DetectedInstance("screw", (1.0 + i, 1.0, 2.0, 4.0), 0.9, 0.5) for i in range(len(seen))]
        return ShotAnalysis(
            detections=detections,
            class_ids=self.class_ids,
            logits=logits,
            probabilities=calibrated(logits, temperature),
            temperature=temperature,
            p_valid=np.full(len(seen), 0.5, dtype=np.float32),
            timings_ms={"detect_ms": 1.0, "classify_ms": 1.0},
            image_size=image.size,
        )

    def probe(self, image: Image.Image) -> None:
        self.controller.maybe_block()
        self.controller.probes += 1
        if self.controller.fail_analyse:
            raise RuntimeError("simulated CUDA error")

    def close(self) -> None:
        self.closed = True


class FakeSegmenter:
    def __init__(self, device: str, controller: FakeController) -> None:
        self.device = device
        self.controller = controller
        self.closed = False

    def detect(self, image: Image.Image) -> tuple[list[DetectedInstance], dict[str, float]]:
        return FakePipeline._detect(self.controller, image)

    def close(self) -> None:
        self.closed = True


class FakeController:
    def __init__(self) -> None:
        self.scenario: Scenario = lambda _image: [2, 2, 3]
        self.fail_load: set[str] = set()
        self.fail_smoke = False
        self.smoke_fails_after = 1
        """With `fail_smoke`, loads after this many give no detections (1: keep the first model)."""
        self.fail_analyse = False
        self.block = threading.Event()
        self.block.set()
        self.loads: list[str] = []
        self.pipelines: list[FakePipeline] = []
        self.mask_rect: tuple[int, int, int, int] | None = None
        """(y0, y1, x0, x1) of every detection's mask; default a 4×2 strip."""
        self.probes = 0
        self.segmenters: list[FakeSegmenter] = []
        self.fail_segmenter = False

    def maybe_block(self) -> None:
        self.block.wait(timeout=10)

    def factory(self, bundle: Bundle, settings: ServiceSettings, device: str) -> FakePipeline:
        self.maybe_block()
        self.loads.append(bundle.bundle_id)
        if bundle.bundle_id in self.fail_load:
            raise RuntimeError(f"cannot load {bundle.bundle_id}")
        pipeline = FakePipeline(bundle, device, self)
        if self.fail_smoke and len(self.loads) > self.smoke_fails_after:
            pipeline._classes = lambda _image: []  # type: ignore[method-assign]
        self.pipelines.append(pipeline)
        return pipeline

    def segmenter(self, checkpoint: Path, settings: ServiceSettings, device: str) -> FakeSegmenter:
        if self.fail_segmenter:
            raise RuntimeError(f"cannot load {checkpoint.name}")
        segmenter = FakeSegmenter(device, self)
        self.segmenters.append(segmenter)
        return segmenter


def make_settings(station: Path, **overrides: Any) -> ServiceSettings:
    # GPU locks as in production, one directory per service: tests with two services side
    # by side are two stations. Pass `gpu_dir` for two services sharing one GPU.
    gpu_dir = Path(tempfile.mkdtemp(prefix="gpu-", dir=station.parent))
    # A configured smoke image, so a candidate whose SAM3 finds nothing fails its smoke test.
    smoke_image = station.parent / "smoke.jpg"
    if not smoke_image.exists():
        smoke_image.write_bytes(encode_jpg())
    values: dict[str, Any] = {
        "station_root": station,
        "config_path": station / "config" / "station.toml",
        "models_dir": station / "models",
        "captures_dir": station / "data" / "captures",
        "log_dir": station / "data" / "log",
        "cache_dir": station / "data" / "cache",
        "backup_dir": station / "backup",
        "gpu_dir": gpu_dir,
        "smoke_image": smoke_image,
        "device": "cpu",
        "training_url": "http://127.0.0.1:9",
        "training_timeout_s": 0.5,
        "peer_poll_s": 3600.0,
        "janitor_interval_s": 3600.0,
        "shot_deadline_s": 5.0,
    }
    values.update(overrides)
    return ServiceSettings(**values)


@pytest.fixture
def station(tmp_path: Path, registry_template: Path) -> Path:
    import shutil

    root = tmp_path / "station"
    shutil.copytree(registry_template, root / "models", symlinks=True)
    return root


@pytest.fixture
def controller() -> FakeController:
    return FakeController()


@pytest.fixture
def make_client(station: Path, controller: FakeController) -> Iterator[Callable[..., Any]]:
    from fastapi.testclient import TestClient

    from app.server import create_app
    from app.service import StationService

    clients: list[Any] = []

    def build(*, wait: bool = True, transport: Any = None, **overrides: Any) -> Any:
        settings = make_settings(station, **overrides)

        def service() -> StationService:
            svc = StationService(
                settings,
                pipeline_factory=controller.factory,
                segmenter_factory=controller.segmenter,
                resolve_device=lambda s: ("cpu", None),
                training_transport=transport,
            )
            return svc

        client = TestClient(create_app(service, settings=settings))
        client.__enter__()
        clients.append(client)
        if wait:
            assert client.app.state.service.wait_ready(10)
        return client

    yield build
    for client in clients:
        client.__exit__(None, None, None)
