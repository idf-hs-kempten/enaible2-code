"""Planning a corpus update: target shares, what a split holds, which scenes to add and delete.

The steps are described in docs/ARCHITECTURE.md. Nothing here renders or writes files.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from enaible2_train.corpus import index as idx
from enaible2_train.corpus.inventory import SceneRow

Key = tuple[int, int]
"""(class, teach-in round)."""


# Parameters


@dataclass(frozen=True)
class Params:
    """Parameters of the update (`station.toml [corpus]`)."""

    sizes: Mapping[str, int]
    """S per split."""
    half_life: float = 2.0
    floor: float = 0.3
    margin: float = 0.05
    budget: int = 10_000
    rerun_gap: float = 0.02
    rerun_min: int = 1000
    rebuild_share: float = 0.8
    max_rounds: int = 3
    tol_fill: float = 0.01
    tol_del: float = 0.05
    full_budget_share: float = 0.5
    """Balancing budget of an initial build, as a share of S (the hit rates are still
    unknown then, so the first balancing is larger)."""
    object_range: tuple[int, int] = (2, 10)
    """Parts per scene, as in the generator (`placement.max_objects_range`)."""


def shares(rounds: Iterable[int], half_life: float, floor: float) -> dict[int, float]:
    """Target share per teach-in round, newest first."""
    ordered = sorted(set(rounds), reverse=True)
    count = len(ordered)
    weights = [0.5 ** (i / half_life) for i in range(count)]
    total = sum(weights)
    return {r: floor / count + (1 - floor) * weights[i] / total for i, r in enumerate(ordered)}


def threshold(target: float, relative: float) -> float:
    """Smallest deviation that counts: relative, but at least 2 sigma of the counting noise."""
    return max(1.0, relative * target, 2.0 * math.sqrt(max(target, 0.0)))


# Library


@dataclass(frozen=True)
class Library:
    by_class: Mapping[int, Mapping[int, tuple[str, ...]]]
    round_of: Mapping[str, int]

    @classmethod
    def from_records(cls, path: Path) -> Library:
        from enaible2_core.assets import SpriteLibrary

        library = SpriteLibrary.load(path)
        by_class: dict[int, dict[int, list[str]]] = {}
        round_of: dict[str, int] = {}
        for record in library.records:
            by_class.setdefault(record.class_id, {}).setdefault(record.round, []).append(
                record.file
            )
            round_of[record.file] = record.round
        return cls(
            by_class={
                c: {r: tuple(sorted(n)) for r, n in rs.items()} for c, rs in by_class.items()
            },
            round_of=round_of,
        )

    def rounds(self, class_id: int) -> tuple[int, ...]:
        return tuple(sorted(self.by_class.get(class_id, {})))

    def newest(self, class_id: int) -> int:
        return max(self.by_class[class_id])


# State of a split


@dataclass
class SplitState:
    name: str
    scenes: dict[int, SceneRow]
    rows: dict[int, list[dict[str, Any]]]
    new: list[SceneRow] = field(default_factory=list)

    @property
    def train(self) -> bool:
        return self.name == "train"

    def counted(self, scene: SceneRow, library: Library) -> list[Key]:
        """Counted parts as (class, round): SAM3 matches in training, placed parts in calibration."""
        source = "sam3" if self.train else "truth"
        offset = idx.SAM3_OFFSET if self.train else idx.TRUTH_OFFSET
        out: list[Key] = []
        for row in self.rows.get(scene.scene_id, ()):
            if row["box_source"] != source:
                continue
            t = int(row["annotation_id"]) - scene.scene_id * idx.PER_SCENE - offset
            name = scene.sprites[t][1] if 0 <= t < len(scene.sprites) else ""
            out.append((int(row["class_id"]), library.round_of.get(name, -1)))
        return out

    def per_scene(self) -> float:
        source = "sam3" if self.train else "truth"
        hits = sum(1 for rows in self.rows.values() for r in rows if r["box_source"] == source)
        return hits / len(self.scenes) if self.scenes else 0.0


def hit_rates(splits: Mapping[str, SplitState], classes: Sequence[int]) -> dict[int, float]:
    """SAM3 hit rate per class; classes with little data get the median."""
    placed: Counter[int] = Counter()
    matched: Counter[int] = Counter()
    for split in splits.values():
        for rows in split.rows.values():
            for row in rows:
                (placed if row["box_source"] == "truth" else matched)[int(row["class_id"])] += 1
    known = {c: matched[c] / placed[c] for c in placed if placed[c] >= 200}
    fallback = float(np.median(list(known.values()))) if known else 0.95
    return {c: min(1.0, max(0.05, known.get(c, fallback))) for c in classes}


# Drawing


class Sampler:
    """Draws complete scenes: size, class per slot, round, sprite."""

    def __init__(
        self,
        rng: np.random.Generator,
        library: Library,
        classes: Sequence[int],
        weights: Mapping[int, float],
        params: Params,
    ) -> None:
        self.rng = rng
        self.library = library
        self.classes = list(classes)
        self.position = {c: i for i, c in enumerate(self.classes)}
        self.weights = np.array([weights[c] for c in self.classes], float)
        self.params = params
        self.low, self.high = params.object_range
        self.shares = {
            c: shares(library.rounds(c), params.half_life, params.floor) for c in classes
        }

    def _size(self, n: int) -> np.ndarray:
        return self.rng.integers(self.low, self.high + 1, size=n)

    def _draw(self, pool: Sequence[int], n: int) -> list[int]:
        if n <= 0:
            return []
        w = self.weights[[self.position[c] for c in pool]]
        chosen = self.rng.choice(len(pool), size=n, p=w / w.sum())
        return [pool[i] for i in chosen]

    def _sprite(self, class_id: int, round_: int | None = None) -> tuple[int, str]:
        share = self.shares[class_id]
        if round_ is None:
            rounds = list(share)
            round_ = rounds[int(self.rng.choice(len(rounds), p=list(share.values())))]
        names = self.library.by_class[class_id][round_]
        return class_id, names[int(self.rng.integers(len(names)))]

    def free(self, n: int) -> list[tuple[tuple[int, str], ...]]:
        out = []
        for b in self._size(n):
            out.append(tuple(self._sprite(c) for c in self._draw(self.classes, int(b))))
        return out

    def conditional(
        self, n: int, cond: Sequence[int], rounds: Mapping[int, int] | None = None
    ) -> list[tuple[tuple[int, str], ...]]:
        """n scenes with at least one part from `cond`, drawn as in a rebuild.

        Scene size and the number of conditioned parts are drawn together and rejected together
        while that number is 0. `rounds` fixes the round of the conditioned parts per class.
        """
        if n <= 0:
            return []
        cond = list(cond)
        others = [c for c in self.classes if c not in set(cond)]
        index = [self.position[c] for c in cond]
        p_cond = float(self.weights[index].sum() / self.weights.sum())
        out: list[tuple[tuple[int, str], ...]] = []
        while len(out) < n:
            b = int(self._size(1)[0])
            k = int(self.rng.binomial(b, p_cond))
            if k == 0:
                continue
            objects = [self._sprite(c, (rounds or {}).get(c)) for c in self._draw(cond, k)]
            objects += [self._sprite(c) for c in self._draw(others, b - k)]
            order = self.rng.permutation(len(objects))
            out.append(tuple(objects[i] for i in order))
        return out

    def expected_per_scene(self, cond_share: float) -> float:
        """E[k | k >= 1] for a conditioned class with draw share `cond_share`."""
        sizes = np.arange(self.low, self.high + 1)
        mean_k = np.mean(sizes * cond_share)
        p_any = np.mean(1 - (1 - cond_share) ** sizes)
        return float(mean_k / p_any) if p_any > 0 else 1.0

    def share_of(self, class_id: int) -> float:
        return float(self.weights[self.position[class_id]] / self.weights.sum())

    def any_share(self, q: float) -> float:
        """Share of rebuild scenes with at least one part from a set with draw share q."""
        sizes = np.arange(self.low, self.high + 1)
        return float(np.mean(1 - (1 - q) ** sizes))


# Planning a split


@dataclass
class SplitPlan:
    deleted: set[int] = field(default_factory=set)
    objects: list[tuple[tuple[int, str], ...]] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)
    log: dict[str, Any] = field(default_factory=dict)

    def add(self, objects: list[tuple[tuple[int, str], ...]], kind: str) -> None:
        self.objects += objects
        self.kinds += [kind] * len(objects)


class Planner:
    """Plans one split for one round (steps 1 to 5 in docs/ARCHITECTURE.md)."""

    def __init__(
        self,
        split: SplitState,
        *,
        library: Library,
        classes: Sequence[int],
        size: int,
        hits: Mapping[int, float],
        place_rate: float,
        params: Params,
        rng: np.random.Generator,
        m: float,
    ) -> None:
        self.split = split
        self.library = library
        self.classes = list(classes)
        self.size = size
        self.hits = hits
        self.place_rate = place_rate
        self.params = params
        self.rng = rng
        weights = {c: (1.0 / hits[c] if split.train else 1.0) for c in self.classes}
        self.sampler = Sampler(rng, library, self.classes, weights, params)
        self.T = size * m / len(self.classes) if self.classes else 0.0
        self.targets: dict[Key, float] = {
            (c, r): self.T * s for c in self.classes for r, s in self.sampler.shares[c].items()
        }
        self.keys = {sid: split.counted(scene, library) for sid, scene in split.scenes.items()}

    # expected counted instances per placed part
    def _yield(self, class_id: int) -> float:
        return self.place_rate * (self.hits[class_id] if self.split.train else 1.0)

    def have(
        self, deleted: set[int], objects: Sequence[tuple[tuple[int, str], ...]]
    ) -> Counter[Key]:
        count: Counter[Key] = Counter()
        for sid, keys in self.keys.items():
            if sid not in deleted:
                count.update(keys)
        count.update(self._expected(objects))
        return count

    def deficit_keys(self, have: Mapping[Key, float], relative: float) -> set[Key]:
        return {k for k, t in self.targets.items() if t - have.get(k, 0.0) > threshold(t, relative)}

    def _containing(self, key: Key, deleted: set[int]) -> list[int]:
        return [sid for sid, keys in self.keys.items() if sid not in deleted and key in keys]

    def _weighted_delete(self, n: int, q: float, deleted: set[int], protect: set[Key]) -> set[int]:
        """Delete with probability proportional to 1 - (1 - q)^b; scenes of deficit groups are kept."""
        if n <= 0:
            return set()
        free = [sid for sid in self.keys if sid not in deleted]
        candidates = [sid for sid in free if not (set(self.keys[sid]) & protect)]
        if len(candidates) < n:
            candidates = free
        sizes = np.array([len(self.split.scenes[sid].sprites) for sid in candidates], float)
        weights = 1 - (1 - q) ** np.maximum(sizes, 1)
        chosen = self.rng.choice(len(candidates), size=min(n, len(candidates)), replace=False,
                                 p=weights / weights.sum())  # fmt: skip
        return {candidates[i] for i in chosen}

    def _added_scenes(self, added: Sequence[int]) -> int:
        q = sum(self.sampler.share_of(c) for c in added)
        return round(self.sampler.any_share(q) * self.size)

    def _retaught_scenes(self, class_id: int, round_: int) -> int:
        per_scene = self.sampler.expected_per_scene(self.sampler.share_of(class_id))
        need = self.targets[(class_id, round_)] / (self._yield(class_id) * per_scene)
        return math.ceil(need * (1 + self.params.margin))

    def new_share(self, added: Sequence[int], retaught: Mapping[int, int]) -> float:
        """Scenes `first_round` would add for these classes, as a share of S."""
        planned = self._added_scenes(added) if added else 0
        planned += sum(self._retaught_scenes(c, r) for c, r in retaught.items())
        return planned / self.size

    def first_round(
        self, added: Sequence[int], retaught: Mapping[int, int], forced: set[int]
    ) -> SplitPlan:
        plan = SplitPlan(deleted=set(forced))
        n_classes = len(self.classes)
        if added:
            n_a = self._added_scenes(added)
            plan.add(self.sampler.conditional(n_a, added), "added")
            plan.log["added"] = {"classes": list(added), "scenes": n_a}
        swapped: dict[str, int] = {}
        for c, r in retaught.items():
            n_r = self._retaught_scenes(c, r)
            plan.add(self.sampler.conditional(n_r, [c], {c: r}), f"round:{c}")
            # Swap: out with scenes carrying c from rounds in surplus
            have = self.have(plan.deleted, [])
            for g in self.library.rounds(c):
                if g == r:
                    continue
                key = (c, g)
                extra = have.get(key, 0.0) - self.targets.get(key, 0.0)
                pool = self._containing(key, plan.deleted)
                if extra <= 0 or not pool:
                    continue
                per = float(np.mean([self.keys[sid].count(key) for sid in pool]))
                n = int(min(len(pool), round(extra / per)))
                chosen = self.rng.choice(len(pool), size=n, replace=False)
                plan.deleted |= {pool[i] for i in chosen}
                swapped[f"{c}:{g}"] = n
        if swapped:
            plan.log["swapped"] = swapped
        # room for what is planned
        have = self.have(plan.deleted, plan.objects)
        over = len(self.keys) - len(plan.deleted) + len(plan.objects) - self.size
        q = max(1, len(added)) / max(1, n_classes)
        plan.deleted |= self._weighted_delete(
            over, q, plan.deleted, self.deficit_keys(have, self.params.tol_del)
        )
        return plan

    def _expected(self, scenes: Sequence[tuple[tuple[int, str], ...]]) -> Counter[Key]:
        out: Counter[Key] = Counter()
        for scene in scenes:
            for c, name in scene:
                out[(c, self.library.round_of[name])] += self._yield(c)  # type: ignore[assignment]
        return out

    def balance(self, plan: SplitPlan, budget: int, relative: float) -> int:
        """Restore the size, fill deficits above the threshold, restore the size again.

        Returns the budget used.
        """
        size = len(self.keys) - len(plan.deleted) + len(plan.objects)
        if size < self.size:
            plan.add(self.sampler.free(self.size - size), "free")
        have = self.have(plan.deleted, plan.objects)
        gaps = sorted(
            ((t - have.get(k, 0.0)) / t, k)
            for k, t in self.targets.items()
            if t > 0 and t - have.get(k, 0.0) > threshold(t, relative)
        )
        used = 0
        filled: dict[str, int] = {}
        for _, key in reversed(gaps):
            c, r = key
            missing = self.targets[key] - have.get(key, 0.0)
            if missing <= threshold(self.targets[key], relative):
                continue  # already filled by the scenes of other groups
            per_scene = self.sampler.expected_per_scene(self.sampler.share_of(c))
            # Every balancing scene displaces another one that carried `have/|C|` of this
            # group on average: the net gain per scene is below the scene's own count.
            loss = have.get(key, 0.0) / max(1, len(self.keys))
            gain = max(0.1, self._yield(c) * per_scene - loss)
            # Never more new scenes than S: there would be nothing left to delete for them.
            room = self.size - len(plan.objects)
            n = min(math.ceil(missing / gain * (1 + self.params.margin)), budget - used, room)
            if n <= 0:
                break
            scenes = self.sampler.conditional(n, [c], {c: r})
            plan.add(scenes, f"balance:{c}:{r}")
            have.update(self._expected(scenes))
            used += n
            filled[f"{c}:{r}"] = n
        if filled:
            plan.log.setdefault("balanced", []).append(filled)
        size = len(self.keys) - len(plan.deleted) + len(plan.objects)
        if size > self.size:
            have = self.have(plan.deleted, plan.objects)
            plan.deleted |= self._weighted_delete(
                size - self.size, 1 / max(1, len(self.classes)), plan.deleted,
                self.deficit_keys(have, self.params.tol_del),
            )  # fmt: skip
        return used

    def gaps(self, relative: float) -> tuple[list[Key], float]:
        """Groups still above the threshold after rendering, with the scenes they need."""
        have = self.have(set(), [])
        keys = [k for k, t in self.targets.items() if t - have.get(k, 0.0) > threshold(t, relative)]
        need = sum((self.targets[k] - have.get(k, 0.0)) / self._yield(k[0]) for k in keys)
        return keys, need
