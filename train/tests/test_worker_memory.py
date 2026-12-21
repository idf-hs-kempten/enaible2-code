from __future__ import annotations

import gc
import pickle
import random
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
from enaible2_core.contracts.shapes import RLEMask
from torch.utils.data import DataLoader, Dataset

from enaible2_train.training.config import DataConfig
from enaible2_train.training.progress_log import ProgressLog
from enaible2_train.training.worker_memory import (
    ContainerMemory,
    ForkSafeDataLoader,
    PackedMasks,
    PackedRows,
    container_memory,
)

SMAPS = Path("/proc/self/smaps_rollup")


def rows(count: int) -> list[dict[str, Any]]:
    return [
        {
            "annotation_id": i,
            "bbox": [float(i), 2.5, 30.0, 40.0],
            "class_id": i % 87,
            "file_name": f"c{i:09d}.jpg",
            "score": None,
            "box_source": "truth" if i % 2 else "sam3",
            "tuple": (i, "x"),
            "path": Path(f"/data/corpus/{i}"),
        }
        for i in range(count)
    ]


def test_packed_rows_return_each_row_as_it_went_in() -> None:
    original = rows(500)
    packed = PackedRows(original)
    assert len(packed) == 500
    assert list(packed) == original
    assert packed[0] == original[0] and packed[-1] == original[-1]
    assert packed[10:13] == original[10:13]
    assert packed[3]["tuple"] == (3, "x") and isinstance(packed[3]["path"], Path)
    with pytest.raises(IndexError):
        packed[500]


def test_a_row_is_a_copy_not_the_store() -> None:
    packed = PackedRows(rows(3))
    packed[0]["class_id"] = 99
    assert packed[0]["class_id"] == 0


def test_packing_packed_rows_shares_the_buffer() -> None:
    packed = PackedRows(rows(10))
    again = PackedRows(packed)
    assert again._blob is packed._blob and list(again) == list(packed)


def test_packed_rows_survive_pickling_for_spawned_workers() -> None:
    packed = PackedRows(rows(20))
    assert list(pickle.loads(pickle.dumps(packed))) == list(packed)


def test_empty_rows() -> None:
    assert len(PackedRows([])) == 0 and list(PackedRows([])) == []


def test_packed_masks_answer_like_the_dict() -> None:
    masks = {f"o:{i}": RLEMask(size=(10, 12), counts=f"{i}abc") for i in (5, 1, 300, 42)}
    packed = PackedMasks(masks)
    assert len(packed) == 4 and bool(packed)
    assert sorted(packed) == sorted(masks)
    assert packed.get("o:42") == masks["o:42"]
    assert packed.get("o:7") is None and "o:7" not in packed and "o:1" in packed
    assert packed["o:300"].counts == "300abc"
    with pytest.raises(KeyError):
        packed["o:2"]


def test_no_masks_is_falsy() -> None:
    empty = PackedMasks({})
    assert not empty and empty.get("o:1") is None


class Touching(Dataset[int]):
    """Reads rows like training does, runs one full collection and reports private memory."""

    def __init__(self, store: Any, reads: int) -> None:
        self.store = store
        self.reads = reads

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> int:
        before = private_dirty()
        pick = random.Random(index)
        for _ in range(self.reads):
            row = self.store[pick.randrange(len(self.store))]
            _ = row["bbox"], row["file_name"]
        gc.collect()
        return private_dirty() - before


def private_dirty() -> int:
    for line in SMAPS.read_text().splitlines():
        if line.startswith("Private_Dirty:"):
            return int(line.split()[1]) * 1024
    raise AssertionError("Private_Dirty missing in smaps_rollup")


def grown(loader_class: type[DataLoader], store: Any) -> int:  # type: ignore[type-arg]
    loader = loader_class(
        Touching(store, reads=50_000), batch_size=None, num_workers=1, persistent_workers=False
    )
    return int(next(iter(loader)))


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not SMAPS.exists(), reason="needs /proc"
)
def test_a_worker_does_not_copy_the_index() -> None:
    plain = rows(300_000)
    copied = grown(DataLoader, plain)
    assert copied > 150e6, f"control copied only {copied / 1e6:.0f} MB"

    packed = PackedRows(plain)
    kept = grown(ForkSafeDataLoader, packed)
    assert kept < 20e6, f"worker copied {kept / 1e6:.0f} MB (control {copied / 1e6:.0f})"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fork")
def test_the_parent_collects_again_after_the_workers_started() -> None:
    loader = ForkSafeDataLoader(Touching(PackedRows(rows(10)), reads=1), num_workers=1)
    next(iter(loader))
    assert gc.get_freeze_count() == 0


def test_container_memory_reads_cgroup_v2(tmp_path: Path) -> None:
    (tmp_path / "memory.stat").write_text(
        "anon 20387819520\nfile 4885942272\nkernel 496033792\nshmem 4305891328\n"
    )
    (tmp_path / "memory.max").write_text("25769803776\n")
    memory = container_memory(tmp_path)
    assert memory == ContainerMemory(20387819520 + 4305891328 + 496033792, 25769803776)
    assert memory.describe() == "container RAM 25.2 of 25.8 GB (98 %)"
    (tmp_path / "memory.max").write_text("max\n")
    assert container_memory(tmp_path) == ContainerMemory(25189744640, None)
    assert container_memory(tmp_path / "missing") is None


class _Trainer:
    current_epoch = 4
    max_epochs = 5
    callback_metrics: ClassVar[dict[str, float]] = {}


def test_the_epoch_line_carries_the_memory_and_warns_near_the_limit() -> None:
    lines: list[str] = []
    log = ProgressLog(
        emit=lines.append, clock=lambda: 0.0, memory=lambda: ContainerMemory(int(22e9), int(25e9))
    )
    log.on_train_epoch_end(_Trainer(), None)  # type: ignore[arg-type]
    assert "container RAM 22.0 of 25.0 GB (88 %)" in lines[0]
    assert lines[1].startswith("WARNING: training memory at 88 % of the limit")

    lines.clear()
    ProgressLog(
        emit=lines.append, clock=lambda: 0.0, memory=lambda: ContainerMemory(int(12e9), int(25e9))
    ).on_train_epoch_end(_Trainer(), None)  # type: ignore[arg-type]
    assert len(lines) == 1 and "(48 %)" in lines[0]


def test_without_cgroup_the_line_stays_as_before() -> None:
    lines: list[str] = []
    ProgressLog(emit=lines.append, clock=lambda: 0.0, memory=lambda: None).on_train_epoch_end(
        _Trainer(),  # type: ignore[arg-type]
        None,
    )
    assert lines == ["Epoch 5/5 done in 0.0 min"]


def test_evaluation_workers_default_to_four_and_never_exceed_training() -> None:
    assert DataConfig(num_workers=16).evaluation_workers == 4
    assert DataConfig(num_workers=2).evaluation_workers == 2
    assert DataConfig(num_workers=16, eval_workers=8).evaluation_workers == 8
    assert DataConfig(num_workers=0).evaluation_workers == 0
