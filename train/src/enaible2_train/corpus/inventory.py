"""The inventory of a corpus: one line per scene, plus the state kept between jobs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SPLITS = ("train", "cal")
STATE_SCHEMA = 1


def stem_of(scene_id: int) -> str:
    return f"c{scene_id:09d}"


def scene_seed(scene_id: int) -> int:
    """Generator seed of a scene: a hash of its id, so neighbouring seeds never overlap."""
    digest = hashlib.sha256(f"enaible-corpus-scene|{scene_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 2


@dataclass(frozen=True)
class SceneRow:
    """One scene in `inventory.jsonl`."""

    scene_id: int
    split: str
    stem: str
    file_name: str
    seed: int
    batch: int
    """The job that created it (0 = initial build). Provenance only, never a reason to
    delete."""
    classes: tuple[tuple[int, int], ...]
    """True classes of the scene as sorted `(class, count)`."""
    sprites: tuple[tuple[int, str], ...]
    """`(class, sprite)` per instance, to find the scenes of a re-taught class."""
    fingerprint: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "split": self.split,
            "stem": self.stem,
            "file_name": self.file_name,
            "seed": self.seed,
            "batch": self.batch,
            "classes": [list(pair) for pair in self.classes],
            "sprites": [list(pair) for pair in self.sprites],
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SceneRow:
        return cls(
            scene_id=int(data["scene_id"]),
            split=str(data["split"]),
            stem=str(data["stem"]),
            file_name=str(data["file_name"]),
            seed=int(data["seed"]),
            batch=int(data["batch"]),
            classes=tuple((int(c), int(n)) for c, n in data["classes"]),
            sprites=tuple((int(c), str(s)) for c, s in data["sprites"]),
            fingerprint=str(data["fingerprint"]),
        )

    @classmethod
    def from_scene(
        cls, described: Mapping[str, Any], *, split: str, batch: int, fingerprint: str
    ) -> SceneRow:
        """From the generator's scene description (`_scene/<stem>.json`)."""
        counts = Counter(int(i["class_id"]) for i in described["instances"])
        return cls(
            scene_id=int(described["scene_id"]),
            split=split,
            stem=str(described["stem"]),
            file_name=str(described["file_name"]),
            seed=int(described["seed"]),
            batch=batch,
            classes=tuple(sorted(counts.items())),
            sprites=tuple(
                (int(i["class_id"]), str(i.get("sprite", ""))) for i in described["instances"]
            ),
            fingerprint=fingerprint,
        )


@dataclass(frozen=True)
class CorpusState:
    """What persists between two jobs (the index rows lie next to it)."""

    version: int
    fingerprint: str
    classes: tuple[int, ...]
    sizes: dict[str, int]
    next_scene_id: int
    scenes: tuple[SceneRow, ...] = ()
    jobs: tuple[dict[str, Any], ...] = ()

    def scenes_of(self, split: str) -> list[SceneRow]:
        return [s for s in self.scenes if s.split == split]

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": STATE_SCHEMA,
            "version": self.version,
            "fingerprint": self.fingerprint,
            "classes": list(self.classes),
            "sizes": dict(sorted(self.sizes.items())),
            "next_scene_id": self.next_scene_id,
            "jobs": list(self.jobs),
        }

    @classmethod
    def from_files(cls, state: Path, inventory: Path) -> CorpusState:
        data = json.loads(state.read_text())
        if int(data.get("schema", 0)) != STATE_SCHEMA:
            raise ValueError(f"{state}: state schema {data.get('schema')}, expected {STATE_SCHEMA}")
        scenes = tuple(
            SceneRow.from_dict(json.loads(line))
            for line in inventory.read_text().splitlines()
            if line.strip()
        )
        return cls(
            version=int(data["version"]),
            fingerprint=str(data["fingerprint"]),
            classes=tuple(int(c) for c in data["classes"]),
            sizes={str(k): int(v) for k, v in data["sizes"].items()},
            next_scene_id=int(data["next_scene_id"]),
            scenes=scenes,
            jobs=tuple(data.get("jobs", ())),
        )


def inventory_text(scenes: Sequence[SceneRow]) -> str:
    """The inventory as JSONL sorted by scene id, byte-identical for the same content."""
    ordered = sorted(scenes, key=lambda s: s.scene_id)
    return "".join(json.dumps(s.as_dict(), sort_keys=True) + "\n" for s in ordered)


def fingerprint(parts: Mapping[str, Any]) -> str:
    """The corpus fingerprint from its parts (recorded in the manifest)."""
    payload = json.dumps(dict(parts), sort_keys=True, default=str)
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()
