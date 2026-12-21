"""Keeps DataLoader worker memory flat over a run.

Forked workers copy the parent's pages as soon as CPython touches an object's reference
count (copy-on-read). Rows and masks are therefore packed into numpy buffers, and the
loader freezes the garbage collector while workers start.
"""

from __future__ import annotations

import gc
import pickle
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np
from torch.utils.data import DataLoader

CGROUP = Path("/sys/fs/cgroup")
UNRECLAIMABLE = ("anon", "shmem", "kernel")
"""What the kernel cannot reclaim without swap (the training container runs without swap)."""

WARN_SHARE = 0.85


def _pack(items: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """All items pickled one after another into one buffer, plus the offsets."""
    parts = [pickle.dumps(item, protocol=pickle.HIGHEST_PROTOCOL) for item in items]
    offsets = np.zeros(len(parts) + 1, dtype=np.int64)
    np.cumsum([len(part) for part in parts], out=offsets[1:])
    return np.frombuffer(b"".join(parts), dtype=np.uint8), offsets


class PackedRows(Sequence[dict[str, Any]]):
    """The rows of a dataset as bytes; every access returns a fresh dict."""

    __slots__ = ("_blob", "_offsets")
    _blob: np.ndarray
    _offsets: np.ndarray

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        if isinstance(rows, PackedRows):
            # Already packed (a dataset built from another one's rows): share the buffer
            # instead of unpacking and packing it again.
            self._blob, self._offsets = rows._blob, rows._offsets
            return
        self._blob, self._offsets = _pack(rows)

    def __len__(self) -> int:
        return len(self._offsets) - 1

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        count = len(self)
        position = int(index)
        if position < 0:
            position += count
        if not 0 <= position < count:
            raise IndexError(f"row {index} out of range for {count}")
        start, end = self._offsets[position], self._offsets[position + 1]
        row: dict[str, Any] = pickle.loads(self._blob[start:end])
        return row

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for position in range(len(self)):
            yield self[position]

    @property
    def nbytes(self) -> int:
        return int(self._blob.nbytes + self._offsets.nbytes)


class PackedMasks(Mapping[str, Any]):
    """Mask key to mask, as sorted keys and one buffer (lookup touches no Python object)."""

    __slots__ = ("_blob", "_keys", "_offsets")
    _blob: np.ndarray
    _keys: np.ndarray
    _offsets: np.ndarray

    def __init__(self, masks: Mapping[str, Any]) -> None:
        if isinstance(masks, PackedMasks):
            self._keys, self._blob, self._offsets = masks._keys, masks._blob, masks._offsets
            return
        keys = sorted(masks)
        self._keys = np.array(keys, dtype=str) if keys else np.array([], dtype="<U1")
        self._blob, self._offsets = _pack([masks[key] for key in keys])

    def _position(self, key: str) -> int | None:
        if not len(self._keys):
            return None
        position = int(np.searchsorted(self._keys, key))
        if position < len(self._keys) and self._keys[position] == key:
            return position
        return None

    def __getitem__(self, key: str) -> Any:
        position = self._position(key)
        if position is None:
            raise KeyError(key)
        start, end = self._offsets[position], self._offsets[position + 1]
        return pickle.loads(self._blob[start:end])

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self._position(key) is not None

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self) -> Iterator[str]:
        return (str(key) for key in self._keys)


class ForkSafeDataLoader(DataLoader):  # type: ignore[type-arg]
    """`DataLoader` that calls `gc.freeze()` before its workers start and `gc.unfreeze()` after."""

    def _get_iterator(self) -> Any:
        if self.num_workers == 0:
            return super()._get_iterator()
        gc.collect()
        gc.freeze()
        try:
            return super()._get_iterator()
        finally:
            gc.unfreeze()


@dataclass(frozen=True)
class ContainerMemory:
    """Unreclaimable memory and limit of the own cgroup, in bytes."""

    unreclaimable: int
    limit: int | None

    @property
    def share(self) -> float | None:
        return self.unreclaimable / self.limit if self.limit else None

    def describe(self) -> str:
        used = f"{self.unreclaimable / 1e9:.1f}"
        if self.limit is None:
            return f"container RAM {used} GB (no limit)"
        limit = f"{self.limit / 1e9:.1f}"
        return f"container RAM {used} of {limit} GB ({self.unreclaimable / self.limit * 100:.0f} %)"


def container_memory(root: Path = CGROUP) -> ContainerMemory | None:
    """Read `memory.stat` and `memory.max` of cgroup v2; `None` without cgroup v2."""
    try:
        stat = dict(
            (name, int(value))
            for name, value in (
                line.split() for line in (root / "memory.stat").read_text().splitlines()
            )
        )
        limit_text = (root / "memory.max").read_text().strip()
    except (OSError, ValueError):
        return None
    limit = None if limit_text == "max" else int(limit_text)
    return ContainerMemory(sum(stat.get(name, 0) for name in UNRECLAIMABLE), limit)
