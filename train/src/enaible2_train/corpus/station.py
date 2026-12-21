"""Corpus update: keeps the synthetic bag corpus balanced from job to job.

See docs/ARCHITECTURE.md for the targets and the steps of an update.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from enaible2_train.corpus import index as idx
from enaible2_train.corpus.backends import Detector, Generator
from enaible2_train.corpus.inventory import (
    CorpusState,
    SceneRow,
    inventory_text,
    scene_seed,
    stem_of,
)
from enaible2_train.corpus.planning import (
    Key,
    Library,
    Params,
    Planner,
    SplitPlan,
    SplitState,
    hit_rates,
)
from enaible2_train.corpus.store import IMAGES, SCENES, Store
from enaible2_train.data import atomic
from enaible2_train.datagen.run import PlannedScene

SPLITS = ("train", "cal")
SPLIT_CODE = {"train": 1, "cal": 2}
"""Part of the random seed of a split."""
GENERATE_CHUNK = 2000
"""Scenes per generator call: one progress line per chunk."""


class CorpusError(RuntimeError):
    """Inconsistent update input; the version is not published."""


# Rendering


class Numbering:
    def __init__(self, next_id: int) -> None:
        self.next_id = next_id

    def scene(self, objects: tuple[tuple[int, str], ...]) -> PlannedScene:
        scene_id = self.next_id
        self.next_id += 1
        return PlannedScene(scene_id=scene_id, stem=stem_of(scene_id), seed=scene_seed(scene_id),
                            objects=objects)  # fmt: skip


def produce(
    plans: Mapping[str, SplitPlan],
    splits: Mapping[str, SplitState],
    *,
    staging: Path,
    numbering: Numbering,
    generator: Generator,
    detector: Detector,
    superclass_of: Mapping[int, str],
    fingerprint: str,
    batch: int,
) -> tuple[int, float]:
    """Delete, render and run SAM3 for both splits. Returns new scenes and placement rate."""
    for name, plan in plans.items():
        split = splits[name]
        for sid in plan.deleted:
            gone = split.scenes.pop(sid)
            split.rows.pop(sid, None)
            (staging / IMAGES / gone.file_name).unlink(missing_ok=True)
            (staging / SCENES / f"{gone.stem}.json").unlink(missing_ok=True)
        split.new = [s for s in split.new if s.scene_id not in plan.deleted]
    planned: list[tuple[str, PlannedScene]] = []
    for name, plan in plans.items():
        planned += [(name, numbering.scene(objects)) for objects in plan.objects]
    if not planned:
        return 0, 1.0
    # In chunks, so the stage log keeps moving for a stall watchdog
    described: list[dict[str, Any]] = []
    started = time.monotonic()
    for at in range(0, len(planned), GENERATE_CHUNK):
        chunk = [p for _, p in planned[at : at + GENERATE_CHUNK]]
        described += generator.generate(chunk, staging)
        print(
            f"rendered {len(described)}/{len(planned)} scenes ({time.monotonic() - started:.0f} s)",
            flush=True,
        )
    print(f"SAM3 over {len(described)} new scenes", flush=True)
    found = detector.detect(staging / IMAGES, [d["file_name"] for d in described])
    attempted = placed = 0
    for (name, entry), scene in zip(planned, described, strict=True):
        split = splits[name]
        row = SceneRow.from_scene(scene, split=name, batch=batch, fingerprint=fingerprint)
        split.scenes[row.scene_id] = row
        split.rows[row.scene_id] = idx.rows_for_scene(
            scene, found.get(scene["file_name"], []), superclass_of=superclass_of
        )
        split.new.append(row)
        attempted += len(entry.objects or ())
        placed += len(scene["instances"])
    return len(planned), (placed / attempted if attempted else 1.0)


# Capping


def cap(
    split: SplitState, library: Library, targets: Mapping[Key, float]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep at most `T_cg` SAM3 rows per (class, round), lowest hash rank first; truth rows stay."""
    groups: dict[Key, list[dict[str, Any]]] = {}
    for sid, rows in split.rows.items():
        scene = split.scenes[sid]
        for row in rows:
            if row["box_source"] != "sam3":
                continue
            t = int(row["annotation_id"]) - sid * idx.PER_SCENE - idx.SAM3_OFFSET
            key = (int(row["class_id"]), library.round_of.get(scene.sprites[t][1], -1))
            groups.setdefault(key, []).append(row)
    dropped_ids: set[int] = set()
    dropped: dict[str, int] = {}
    for key, members in groups.items():
        limit = math.floor(targets.get(key, 0.0))
        if len(members) <= limit:
            continue
        ordered = sorted(members, key=lambda r: idx.rank(int(r["annotation_id"])))
        dropped_ids |= {int(r["annotation_id"]) for r in ordered[limit:]}
        dropped[f"{key[0]}:{key[1]}"] = len(members) - limit
    rows = [
        r
        for sid in sorted(split.rows)
        for r in split.rows[sid]
        if int(r["annotation_id"]) not in dropped_ids
    ]
    return rows, dict(sorted(dropped.items()))


# One job


@dataclass(frozen=True)
class Job:
    classes: tuple[int, ...]
    seed: int


def _load(store: Store) -> tuple[CorpusState, dict[str, dict[int, list[dict[str, Any]]]]] | None:
    version = store.current()
    if version is None:
        return None
    base = store.path(version)
    state = CorpusState.from_files(base / "state.json", base / "inventory.jsonl")
    rows: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for split in SPLITS:
        by_scene: dict[int, list[dict[str, Any]]] = {}
        with (base / "index" / split / "full.jsonl").open() as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    by_scene.setdefault(int(row["image_id"]), []).append(row)
        rows[split] = by_scene
    return state, rows


def _last_place_rate(state: CorpusState | None) -> float:
    for record in reversed(state.jobs if state else ()):
        if "place_rate" in record:
            return float(record["place_rate"])
    return 0.97


class Update:
    """One job on the corpus: compare, then render and balance in rounds, then check and write."""

    def __init__(
        self,
        store: Store,
        job: Job,
        *,
        library: Library,
        generator: Generator,
        detector: Detector,
        params: Params,
        fingerprint: str,
        superclass_of: Mapping[int, str],
    ) -> None:
        self.store = store
        self.job = job
        self.library = library
        self.generator = generator
        self.detector = detector
        self.params = params
        self.fingerprint = fingerprint
        self.superclass_of = superclass_of
        # A class without sprites cannot be placed: it stays out and is recorded in the
        # manifest. Once it gets captures it is an added class of the next job.
        self.without_sprites = sorted({c for c in job.classes if c not in library.by_class})
        self.classes = tuple(sorted(set(job.classes) - set(self.without_sprites)))
        if not self.classes:
            raise CorpusError("no class of the job has sprites")

        self.previous = store.current()
        self.version = (self.previous or 0) + 1
        self.work = store.root / f".work-v{self.version}"
        loaded = _load(store)
        self.state = loaded[0] if loaded else None
        self.full_reason: str | None = None
        """Why the corpus is built anew; `None` for an update."""
        if self.state is None:
            self.full_reason = "no corpus"
        elif self.state.fingerprint != fingerprint:
            self.full_reason = "different fingerprint"
        self.splits = _empty_splits()
        if loaded is not None and self.full_reason is None:
            for name, rows in loaded[1].items():
                scenes = {s.scene_id: s for s in loaded[0].scenes_of(name)}
                self.splits[name] = SplitState(
                    name, scenes, {sid: rows.get(sid, []) for sid in scenes}
                )

        self.hits = hit_rates(self.splits, self.classes)
        self.place_rate = _last_place_rate(self.state)
        self.numbering = Numbering(self.state.next_scene_id if self.state else 1)
        self.rounds = 0
        self.sam3_scenes = 0
        self.log: dict[str, Any] = {}
        self.staging = store.staging(self.version)
        self.planners: dict[str, Planner] = {}
        """As of the last round: the targets the new version is measured against."""
        self._compare()

    def _compare(self) -> None:
        """What the job changes; too much of it makes the update a full build."""
        old = set(self.state.classes) if self.state else set()
        self.added = [c for c in self.classes if c not in old]
        self.deleted = sorted(old - set(self.classes))
        # Reteaching: the newest round of the library does not appear in the corpus yet
        present: dict[int, set[int]] = {}
        for split in self.splits.values():
            for scene in split.scenes.values():
                for c, name in scene.sprites:
                    present.setdefault(c, set()).add(self.library.round_of.get(name, -1))
        newest = {c: self.library.newest(c) for c in self.classes if c not in self.added}
        self.retaught = {c: r for c, r in newest.items() if r not in present.get(c, set())}

        if self.full_reason is None and (self.added or self.retaught):
            share = max(
                self._planner(split, m=split.per_scene() or 1.0).new_share(
                    self.added, self.retaught
                )
                for split in self.splits.values()
            )
            if share >= self.params.rebuild_share:
                limit = self.params.rebuild_share
                self.full_reason = f"{share:.0%} of the scenes new (limit {limit:.0%})"
        if self.full_build:
            self.splits = _empty_splits()

    @property
    def full_build(self) -> bool:
        return self.full_reason is not None

    def _planner(
        self, split: SplitState, *, m: float, rng: np.random.Generator | None = None
    ) -> Planner:
        return Planner(
            split, library=self.library, classes=self.classes, size=self.params.sizes[split.name],
            hits=self.hits, place_rate=self.place_rate, params=self.params,
            rng=rng or np.random.default_rng(0), m=m,
        )  # fmt: skip

    def begin(self) -> None:
        """Create the staging directory, with the kept scenes as hard links."""
        self.staging = self.store.begin(self.version)
        if hasattr(self.detector, "work"):
            self.detector.work = self.work
        if self.previous is not None and not self.full_build:
            for split in self.splits.values():
                files = ((s.file_name, s.stem) for s in split.scenes.values())
                self.store.carry(self.previous, self.staging, files)

    def balance(self) -> None:
        """Render and annotate in rounds until every group reaches its target or limits end it."""
        params = self.params
        forced = {name: self._forced_deletions(split) for name, split in self.splits.items()}
        self.log = {name: {"forced_deletions": len(sids)} for name, sids in forced.items()}
        budget = params.budget
        if self.full_build:
            budget = int(params.full_budget_share * max(params.sizes.values()))
        # A full build starts with a round that only fills the splits.
        last_round = params.max_rounds + 1 if self.full_build else params.max_rounds
        while True:
            self.rounds += 1
            plans: dict[str, SplitPlan] = {}
            for name, split in self.splits.items():
                plans[name], used = self._plan(split, forced[name], budget)
                budget -= used
            self._produce(plans)
            open_keys, need = self._gaps()
            if open_keys == 0 or budget <= 0 or self.rounds >= last_round:
                return
            if not self.full_build and need < params.rerun_min:
                return

    def _forced_deletions(self, split: SplitState) -> set[int]:
        """Scenes with a deleted class or a deleted sprite."""
        return {
            sid
            for sid, scene in split.scenes.items()
            if any(
                c in self.deleted or sprite not in self.library.round_of
                for c, sprite in scene.sprites
            )
        }

    def _plan(self, split: SplitState, forced: set[int], budget: int) -> tuple[SplitPlan, int]:
        """The plan of one split for this round, and what it uses of the budget."""
        seed = [self.job.seed, self.version, SPLIT_CODE[split.name], self.rounds]
        planner = self._planner(split, m=split.per_scene() or 1.0, rng=np.random.default_rng(seed))
        used = 0
        if self.full_build and self.rounds == 1:
            plan = SplitPlan()
            plan.add(planner.sampler.free(planner.size), "build")
        elif self.rounds == 1:
            plan = planner.first_round(self.added, self.retaught, forced)
            used = planner.balance(plan, budget, self.params.tol_fill)
        else:
            plan = SplitPlan()
            relative = self.params.tol_fill if self.full_build else self.params.rerun_gap
            used = planner.balance(plan, budget, relative)
        self.log[split.name].setdefault("rounds", []).append(
            {
                **plan.log,
                "deleted": len(plan.deleted),
                "new": len(plan.objects),
                "kinds": dict(Counter(k.split(":")[0] for k in plan.kinds)),
            }
        )
        return plan, used

    def _produce(self, plans: Mapping[str, SplitPlan]) -> None:
        made, rate = produce(
            plans, self.splits, staging=self.staging, numbering=self.numbering,
            generator=self.generator, detector=self.detector, superclass_of=self.superclass_of,
            fingerprint=self.fingerprint, batch=len(self.state.jobs) if self.state else 0,
        )  # fmt: skip
        self.sam3_scenes += made
        if made:
            self.place_rate = rate
        self.hits = hit_rates(self.splits, self.classes)

    def _gaps(self) -> tuple[int, float]:
        """Targets again (parts per scene are measured now): open groups, and scenes they need."""
        self.planners = {
            name: self._planner(split, m=split.per_scene()) for name, split in self.splits.items()
        }
        gaps = [planner.gaps(self.params.rerun_gap) for planner in self.planners.values()]
        return sum(len(keys) for keys, _ in gaps), sum(need for _, need in gaps)

    def check(self) -> None:
        """Every scene must belong to this job; otherwise nothing is published."""
        errors: list[str] = []
        old_split = {s.scene_id: s.split for s in self.state.scenes} if self.state else {}
        for name, split in self.splits.items():
            for scene in split.scenes.values():
                if scene.fingerprint != self.fingerprint:
                    errors.append(f"scene {scene.stem}: foreign fingerprint")
                if old_split.get(scene.scene_id, name) != name:
                    errors.append(f"scene {scene.stem}: split changed")
                errors += [
                    f"scene {scene.stem}: class {c} / sprite {sprite} not in the job"
                    for c, sprite in scene.sprites
                    if c not in self.classes or sprite not in self.library.round_of
                ]
        if errors:
            raise CorpusError(
                f"{len(errors)} errors, not published ({self.staging}): " + "; ".join(errors[:3])
            )

    def write(self) -> dict[str, Any]:
        """Write index, splits, inventory and state; returns the manifest without its frame."""
        written = {name: self._write_split(split) for name, split in self.splits.items()}
        record = {
            "version": self.version,
            "seed": self.job.seed,
            "full_build": self.full_build,
            "full_reason": self.full_reason,
            "added": self.added,
            "retaught": {str(c): r for c, r in self.retaught.items()},
            "deleted": self.deleted,
            "place_rate": round(self.place_rate, 4),
            "sam3_scenes": self.sam3_scenes,
            "rounds": self.rounds,
        }
        scenes = [s for split in self.splits.values() for s in split.scenes.values()]
        earlier = self.state.jobs if self.state and not self.full_build else ()
        state = CorpusState(
            version=self.version,
            fingerprint=self.fingerprint,
            classes=self.classes,
            sizes=dict(self.params.sizes),
            next_scene_id=self.numbering.next_id,
            scenes=tuple(sorted(scenes, key=lambda s: s.scene_id)),
            jobs=(*earlier, record),
        )
        new = {name: sorted(s.stem for s in split.new) for name, split in self.splits.items()}
        atomic.write_text(self.staging / "new-scenes.json", _json(new))
        atomic.write_text(self.staging / "inventory.jsonl", inventory_text(state.scenes))
        atomic.write_text(self.staging / "state.json", _json(state.to_json()))
        return {
            "version": self.version,
            "previous_version": self.previous,
            "job": record,
            "classes": list(self.classes),
            "without_sprites": self.without_sprites,
            "sizes": dict(self.params.sizes),
            "targets": {name: round(p.T, 1) for name, p in self.planners.items()},
            "hit_rate": {str(c): round(h, 4) for c, h in sorted(self.hits.items())},
            "splits": written,
            "fingerprint": self.fingerprint,
        }

    def _write_split(self, split: SplitState) -> dict[str, Any]:
        name, planner = split.name, self.planners[split.name]
        full_rows = [r for sid in sorted(split.rows) for r in split.rows[sid]]
        rows = full_rows
        dropped: dict[str, int] = {}
        if split.train:
            rows, dropped = cap(split, self.library, planner.targets)
        content = idx.index_text(rows)
        index, splits = self.staging / "index" / name, self.staging / "splits"
        index.mkdir(parents=True, exist_ok=True)
        splits.mkdir(exist_ok=True)
        atomic.write_text(index / "full.jsonl", idx.index_text(full_rows))
        atomic.write_text(index / "instances.jsonl", content)
        payload = idx.split_payload(
            (s.stem for s in split.scenes.values()),
            name=f"corpus-v{self.version}-{name}",
            content=content,
        )
        atomic.write_text(splits / f"{name}.json", _json(payload))
        have = planner.have(set(), [])
        ratio = {}
        for (c, r), target in sorted(planner.targets.items()):
            if target > 0:
                # Training rows above the target are capped, so they do not count.
                count = min(have.get((c, r), 0.0), target if split.train else math.inf)
                ratio[f"{c}:{r}"] = round(count / target, 4)
        return {
            **self.log[name],
            "scenes": len(split.scenes),
            "new_scenes": len(split.new),
            "per_scene": round(split.per_scene(), 4),
            "T": round(planner.T, 1),
            "target_reached": ratio,
            "worst_group": min(ratio.values()) if ratio else None,
            "capped": dropped,
        }


def _empty_splits() -> dict[str, SplitState]:
    return {name: SplitState(name, {}, {}) for name in SPLITS}


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, default=list) + "\n"


def run(
    store: Store,
    job: Job,
    *,
    library: Library,
    generator: Generator,
    detector: Detector,
    params: Params,
    fingerprint: str,
    fingerprint_parts: Mapping[str, Any],
    superclass_of: Mapping[int, str],
    discard_stale: bool = False,
) -> dict[str, Any]:
    """Run one job and publish the next version. Returns the manifest."""
    started = time.monotonic()
    update = Update(
        store, job, library=library, generator=generator, detector=detector, params=params,
        fingerprint=fingerprint, superclass_of=superclass_of,
    )  # fmt: skip
    if discard_stale:
        store.discard_unpublished()
        shutil.rmtree(store.staging(update.version), ignore_errors=True)
        shutil.rmtree(update.work, ignore_errors=True)
    update.begin()
    update.balance()
    update.check()
    manifest = {
        **update.write(),
        "fingerprint_parts": dict(fingerprint_parts),
        "params": {k: v for k, v in params.__dict__.items() if k != "sizes"},
        "seconds": round(time.monotonic() - started, 1),
    }
    atomic.write_text(update.staging / "manifest.json", _json(manifest))
    store.publish(update.staging, update.version)
    shutil.rmtree(update.work, ignore_errors=True)
    return manifest


def prune(store: Store, keep: int, protect: Iterable[int] = ()) -> list[int]:
    """Delete old versions except the `keep` newest, `protect` and `current`."""
    versions = store.versions()
    current = store.current()
    kept = set(versions[-keep:]) | set(protect) | ({current} if current else set())
    removed = []
    for version in versions:
        if version not in kept:
            shutil.rmtree(store.path(version), ignore_errors=True)
            removed.append(version)
    for stale in store.root.glob(".staging-v*"):
        number = int(stale.name.removeprefix(".staging-v"))
        if number <= (current or 0):
            shutil.rmtree(stale, ignore_errors=True)
    return removed


# Command line


SUPERCLASSES = ("screw", "washer", "nut")


def parse_superclass(value: str) -> tuple[int, str]:
    key, _, name = value.partition("=")
    name = name.strip().lower()
    if not key.strip().isdigit() or name not in SUPERCLASSES:
        raise argparse.ArgumentTypeError(f"{value!r}: expected CLASS=screw|washer|nut")
    return int(key), name


def content_hash(files: Iterable[Path], root: Path) -> str:
    """SHA-256 over the sorted (relative path, file hash) list."""
    digest = hashlib.sha256()
    for path in sorted(files):
        file_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{path.relative_to(root).as_posix()}\0{file_digest}\n".encode())
    return "sha256:" + digest.hexdigest()


def fingerprint_parts(
    root: Path,
    generator_config: Any,
    *,
    sam3_sha256: str,
    operating_point: Path | None,
    recipe: str,
) -> dict[str, Any]:
    """What decides pixels and annotations. Sprites are left out: new sprites are a new round."""
    from enaible2_train.data.sam3_infer import point_from_ref
    from enaible2_train.datagen.run import GENERATOR_VERSION, background_files, config_fingerprint

    backgrounds = root / generator_config.inputs.backgrounds
    return {
        "sam3_checkpoint": sam3_sha256,
        "operating_point": point_from_ref(operating_point).as_dict(),
        "generator_version": GENERATOR_VERSION,
        "generator_config": config_fingerprint(generator_config),
        "backgrounds": content_hash(background_files(root, generator_config), backgrounds),
        "recipe": recipe,
    }


def check_material(root: Path, generator_config: Any) -> Path:
    """Fail early without sprites or backgrounds. Returns the sprite records path."""
    from enaible2_train.datagen.run import load_backgrounds

    records: Path = root / generator_config.inputs.sprite_records
    if not records.is_file():
        raise CorpusError(f"no sprite library: {records} is missing")
    if not load_backgrounds(root, generator_config):
        raise CorpusError(
            f"no usable background under {root / generator_config.inputs.backgrounds}: "
            "add photos of the empty plate (JPEG or PNG, plate brighter than grey level "
            f"{generator_config.contours.polygon_threshold})"
        )
    return records


def sam3_hash(checkpoint: Path, operating_point: Path | None) -> str:
    """Checkpoint hash from the bundle's `sam3.ref.json` if given, otherwise from the file."""
    if operating_point is not None:
        ref = json.loads(operating_point.read_text(encoding="utf-8"))
        if ref.get("sha256"):
            return str(ref["sha256"])
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def argument_parser() -> argparse.ArgumentParser:
    defaults = Params(sizes={})
    parser = argparse.ArgumentParser(description="Corpus update of the station")
    parser.add_argument(
        "--store", type=Path, required=True, help="corpus root with v<N>/ and current"
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="material root: <root>/datasets/assets/{sprites.records.json,sprites,backgrounds}",
    )
    parser.add_argument(
        "--classes", type=int, nargs="+", required=True, help="classes the model must know"
    )
    parser.add_argument("--train", type=int, required=True, help="scenes in the training split")
    parser.add_argument("--cal", type=int, required=True, help="scenes in the calibration split")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sam3-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--sam3-sha256",
        default=None,
        help="checkpoint hash; default: from --operating-point, else computed from the file",
    )
    parser.add_argument(
        "--operating-point",
        type=Path,
        default=None,
        help="the bundle's sam3.ref.json; default: the core's default operating point",
    )
    parser.add_argument(
        "--superclass",
        action="append",
        default=[],
        metavar="K=screw|washer|nut",
        type=parse_superclass,
        help="superclass of a class, recorded in the index rows; classes without one are "
        "recorded as 'unknown'",
    )
    parser.add_argument(
        "--recipe", default="gray", help="recipe tag, part of the corpus fingerprint"
    )
    parser.add_argument("--devices", default="cuda:0", help="GPUs for SAM3")
    parser.add_argument("--per-device", type=int, default=4, help="SAM3 shards per GPU")
    parser.add_argument("--workers", type=int, default=16, help="scene rendering processes")
    parser.add_argument("--half-life", type=float, default=defaults.half_life)
    parser.add_argument("--floor", type=float, default=defaults.floor)
    parser.add_argument("--margin", type=float, default=defaults.margin)
    parser.add_argument("--budget", type=int, default=defaults.budget)
    parser.add_argument("--rerun-gap", type=float, default=defaults.rerun_gap)
    parser.add_argument("--rerun-min", type=int, default=defaults.rerun_min)
    parser.add_argument("--rebuild-share", type=float, default=defaults.rebuild_share)
    parser.add_argument(
        "--discard-stale",
        action="store_true",
        help="discard a leftover build directory of the next version",
    )
    parser.add_argument("--result", type=Path, default=None, help="write the manifest here as well")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from enaible2_train.corpus.backends import DatagenGenerator, Sam3Detector
    from enaible2_train.corpus.inventory import fingerprint

    args = argument_parser().parse_args(argv)
    store = Store(args.store)
    args.store.mkdir(parents=True, exist_ok=True)
    generator = DatagenGenerator(args.root, workers=args.workers)
    records = check_material(args.root, generator.config)
    sam3_sha = args.sam3_sha256 or sam3_hash(args.sam3_checkpoint, args.operating_point)
    parts = fingerprint_parts(
        args.root,
        generator.config,
        sam3_sha256=sam3_sha,
        operating_point=args.operating_point,
        recipe=args.recipe,
    )
    detector = Sam3Detector(
        args.store / ".work",
        checkpoint=args.sam3_checkpoint,
        devices=args.devices,
        per_device=args.per_device,
        operating_point=args.operating_point,
        stream=True,
    )
    params = Params(
        sizes={"train": args.train, "cal": args.cal},
        half_life=args.half_life,
        floor=args.floor,
        margin=args.margin,
        budget=args.budget,
        rerun_gap=args.rerun_gap,
        rerun_min=args.rerun_min,
        rebuild_share=args.rebuild_share,
        object_range=generator.config.placement.max_objects_range,
    )
    manifest = run(
        store,
        Job(tuple(args.classes), args.seed),
        library=Library.from_records(records),
        generator=generator,
        detector=detector,
        params=params,
        fingerprint=fingerprint(parts),
        fingerprint_parts=parts,
        superclass_of=dict(args.superclass),
        discard_stale=args.discard_stale,
    )
    if args.result is not None:
        atomic.write_text(args.result, _json(manifest))
    job = manifest["job"]
    print(
        f"corpus v{manifest['version']}: {'initial build' if job['full_build'] else 'update'}, "
        f"added {job['added']}, retaught {job['retaught']}, deleted {job['deleted']}, "
        f"SAM3 over {job['sam3_scenes']} scenes in {job['rounds']} round(s), "
        f"{manifest['seconds']} s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
