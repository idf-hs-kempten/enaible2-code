"""Bag units, their photographs, and the packing faults injected into them.

A unit is one physical bag: the ordered bill of materials and one or more photographs.
See docs/ARCHITECTURE.md for how faulty cases are built.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from enaible2_core.contracts import BOM, BagObservation, BOMEntry, ClassifiedInstance
from enaible2_core.contracts.shapes import BBox

FaultType = Literal["missing", "miscount", "substitute", "extra"]
FAULT_TYPES: tuple[FaultType, ...] = ("missing", "miscount", "substitute", "extra")

CORRECT = 1
"""Label of a correctly packed bag, as in the evidence set."""
FAULTY = 0


@dataclass(frozen=True)
class Part:
    instance_id: str
    """String form of `annotation_id`, the key of the posterior table."""
    class_id: int


@dataclass(frozen=True)
class Shot:
    index: int
    """Position in the capture sequence. The first photograph is taken before the
    first shake, so the photographs are not exchangeable."""
    parts: tuple[Part, ...]

    def of_class(self, class_id: int) -> tuple[Part, ...]:
        return tuple(part for part in self.parts if part.class_id == class_id)

    @property
    def counts(self) -> dict[int, int]:
        return dict(Counter(part.class_id for part in self.parts))


@dataclass(frozen=True)
class Unit:
    capture_id: str
    article: str
    """Free-form label of the bag (for example the order or product)."""
    bom: dict[int, int]
    """Class number -> quantity, as recorded. Never derived from the contents."""
    shots: tuple[Shot, ...]

    @property
    def classes_present(self) -> tuple[int, ...]:
        """Classes that appear in every photograph, so a fault can address them all."""
        if not self.shots:
            return ()
        common = set(self.shots[0].counts)
        for shot in self.shots[1:]:
            common &= set(shot.counts)
        return tuple(sorted(common))


@dataclass(frozen=True)
class Case:
    """A bag as it is scored: the photographs and what should have been in them."""

    unit_id: str
    article: str
    label: int
    fault_type: str
    """`"none"` for a correct bag, else the injected fault."""
    bom: dict[int, int]
    shots: tuple[Shot, ...]

    @property
    def n_shots(self) -> int:
        return len(self.shots)


def read_units(units_path: Path, instances_path: Path) -> list[Unit]:
    """Bills of materials from `units.jsonl`, contents from the instance table.

    Joined on `capture_id` and `shot_index`, not on `annotation_id`: posteriors are keyed by
    the instance table's ids.
    """
    boms: dict[str, dict[int, int]] = {}
    articles: dict[str, str] = {}
    with units_path.open(encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            capture = str(payload["capture_id"])
            boms[capture] = _bom_of(payload["bom"])
            articles[capture] = str(payload.get("label", ""))

    parts: dict[str, dict[int, list[Part]]] = defaultdict(lambda: defaultdict(list))
    with instances_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            capture = str(row.get("capture_id", ""))
            if capture not in boms:
                continue
            parts[capture][int(row.get("shot_index", 0))].append(
                Part(instance_id=str(row["annotation_id"]), class_id=int(row["class_id"]))
            )

    units: list[Unit] = []
    for capture, bom in boms.items():
        shots = tuple(
            Shot(index=index, parts=tuple(found))
            for index, found in sorted(parts.get(capture, {}).items())
            if found
        )
        # Without a bill of materials there is nothing to compare against, without an
        # annotated photograph there is no evidence: skipped, not an error.
        if not bom or not shots:
            continue
        units.append(
            Unit(
                capture_id=capture,
                article=articles.get(capture, ""),
                bom=bom,
                shots=shots,
            )
        )
    return units


def _bom_of(recorded: Any) -> dict[int, int]:
    """A bill of materials as a class -> quantity map or a list of `{class_id, quantity}`."""
    if isinstance(recorded, dict):
        return {int(key): int(value) for key, value in recorded.items() if int(value) > 0}
    return {
        int(entry["class_id"]): int(entry["quantity"])
        for entry in recorded
        if int(entry["quantity"]) > 0
    }


@dataclass(frozen=True)
class Coverage:
    units: list[Unit]
    dropped_units: tuple[str, ...]
    dropped_shots: int
    kept_shots: int

    @property
    def complete(self) -> bool:
        return not self.dropped_units and not self.dropped_shots


def inspectable(
    units: Sequence[Unit], class_ids: Iterable[int]
) -> tuple[list[Unit], tuple[str, ...]]:
    """Split units into those the classifier can inspect and those naming unknown classes."""
    known = set(class_ids)
    keep: list[Unit] = []
    dropped: list[str] = []
    for unit in units:
        unnameable = sorted(set(unit.bom) - known)
        if unnameable:
            dropped.append(unit.capture_id)
        else:
            keep.append(unit)
    return keep, tuple(dropped)


def cover(units: Sequence[Unit], known: Iterable[str]) -> Coverage:
    """Keep the photographs whose every instance has a posterior; drop units left empty."""
    available = set(known)
    kept: list[Unit] = []
    dropped_units: list[str] = []
    dropped_shots = 0
    kept_shots = 0

    for unit in units:
        covered = tuple(
            shot
            for shot in unit.shots
            if shot.parts and all(part.instance_id in available for part in shot.parts)
        )
        dropped_shots += len(unit.shots) - len(covered)
        if not covered:
            dropped_units.append(unit.capture_id)
            continue
        kept_shots += len(covered)
        kept.append(replace(unit, shots=covered))

    return Coverage(
        units=kept,
        dropped_units=tuple(dropped_units),
        dropped_shots=dropped_shots,
        kept_shots=kept_shots,
    )


Pool = dict[int, dict[int, list[Part]]]
"""Class number -> photograph index -> the parts available for borrowing."""

ShotPlan = Callable[[Shot, random.Random], Shot]
"""The drawn fault, ready to be applied to one photograph of the unit."""


def pool_of(units: Sequence[Unit]) -> Pool:
    """Parts available for borrowing, by class and photograph index."""
    pool: Pool = defaultdict(lambda: defaultdict(list))
    for unit in units:
        for shot in unit.shots:
            for part in shot.parts:
                pool[part.class_id][shot.index].append(part)
    return {class_id: dict(by_shot) for class_id, by_shot in pool.items()}


def _borrowable(pool: Pool, class_id: int, shots: Sequence[Shot]) -> bool:
    """Whether this class can be borrowed into every photograph of the case."""
    by_shot = pool.get(class_id, {})
    return all(by_shot.get(shot.index) for shot in shots)


def _borrow(
    pool: Pool, class_id: int, shot: Shot, rng: random.Random, taken: set[str]
) -> Part | None:
    candidates = pool.get(class_id, {}).get(shot.index, ())
    available = [part for part in candidates if part.instance_id not in taken]
    return rng.choice(available) if available else None


def correct_case(unit: Unit) -> Case:
    """The bag as recorded, with the ordered bill of materials."""
    return Case(
        unit_id=unit.capture_id,
        article=unit.article,
        label=CORRECT,
        fault_type="none",
        bom=dict(unit.bom),
        shots=unit.shots,
    )


def inject(
    unit: Unit,
    pool: Pool,
    fault: FaultType,
    rng: random.Random,
    *,
    miscount_delta_max: int = 2,
) -> Case | None:
    """Apply one packing fault to every photograph, or `None` if this bag cannot carry it."""
    if fault not in FAULT_TYPES:
        raise ValueError(f"unknown fault type: {fault}")
    present = [class_id for class_id in unit.classes_present if class_id in unit.bom]
    if not present or not unit.shots:
        return None

    plan = _plan(unit, pool, fault, rng, present, miscount_delta_max=miscount_delta_max)
    if plan is None:
        return None

    shots = tuple(plan(shot, rng) for shot in unit.shots)
    if all(new.parts == old.parts for new, old in zip(shots, unit.shots, strict=True)):
        # Nothing moved: the case would be labelled faulty with correct contents.
        return None
    return Case(
        unit_id=unit.capture_id,
        article=unit.article,
        label=FAULTY,
        fault_type=fault,
        bom=dict(unit.bom),
        shots=shots,
    )


def _plan(
    unit: Unit,
    pool: Pool,
    fault: FaultType,
    rng: random.Random,
    present: list[int],
    *,
    miscount_delta_max: int,
) -> ShotPlan | None:
    """Draw the fault once. Returns what to do to each photograph, or `None`."""
    if fault == "missing":
        victim = rng.choice(present)
        return lambda shot, _: replace(
            shot, parts=tuple(p for p in shot.parts if p.class_id != victim)
        )

    if fault == "miscount":
        victim = rng.choice(present)
        can_go_down = all(len(shot.of_class(victim)) >= 2 for shot in unit.shots)
        can_go_up = _borrowable(pool, victim, unit.shots)
        directions = (["down"] if can_go_down else []) + (["up"] if can_go_up else [])
        if not directions:
            return None
        delta = rng.randint(1, max(1, miscount_delta_max))
        if rng.choice(directions) == "down":
            return lambda shot, inner: _without(shot, victim, delta, inner)
        return lambda shot, inner: _with_extra(shot, pool, victim, delta, inner)

    if fault == "substitute":
        victim = rng.choice(present)
        donors = [c for c in pool if c != victim and _borrowable(pool, c, unit.shots)]
        if not donors:
            return None
        donor_class = rng.choice(donors)
        return lambda shot, inner: _substituted(shot, pool, victim, donor_class, inner)

    foreign = [c for c in pool if c not in unit.bom and _borrowable(pool, c, unit.shots)]
    if not foreign:
        return None
    donor_class = rng.choice(foreign)
    return lambda shot, inner: _with_extra(shot, pool, donor_class, 1, inner)


def _without(shot: Shot, victim: int, delta: int, rng: random.Random) -> Shot:
    """Remove up to `delta` parts of `victim`, leaving at least one (else it is `missing`)."""
    have = shot.of_class(victim)
    if len(have) < 2:
        return shot
    drop = {p.instance_id for p in rng.sample(list(have), min(delta, len(have) - 1))}
    return replace(shot, parts=tuple(p for p in shot.parts if p.instance_id not in drop))


def _with_extra(shot: Shot, pool: Pool, class_id: int, delta: int, rng: random.Random) -> Shot:
    taken = {p.instance_id for p in shot.parts}
    added: list[Part] = []
    for _ in range(delta):
        donor = _borrow(pool, class_id, shot, rng, taken)
        if donor is None:
            break
        taken.add(donor.instance_id)
        added.append(donor)
    return replace(shot, parts=(*shot.parts, *added))


def _substituted(shot: Shot, pool: Pool, victim: int, donor_class: int, rng: random.Random) -> Shot:
    have = shot.of_class(victim)
    if not have:
        return shot
    donor = _borrow(pool, donor_class, shot, rng, {p.instance_id for p in shot.parts})
    if donor is None:
        return shot
    replaced = rng.choice(list(have)).instance_id
    return replace(shot, parts=(*(p for p in shot.parts if p.instance_id != replaced), donor))


def build_cases(
    units: Sequence[Unit],
    *,
    seed: int = 42,
    faulty_per_bag: int = 1,
    miscount_delta_max: int = 2,
) -> list[Case]:
    """One correct case per bag plus up to `faulty_per_bag` faulty ones.

    Fault types are tried in shuffled order so that a bag that cannot carry one type still
    contributes a negative. Duplicate cases are dropped.
    """
    rng = random.Random(seed)
    pool = pool_of(units)
    cases: list[Case] = []
    for unit in units:
        cases.append(correct_case(unit))
        made = 0
        seen: set[tuple[tuple[tuple[int, int], ...], ...]] = set()
        # Passes over the shuffled types until the request is met or the bag is
        # exhausted. The cap keeps a bag that can carry nothing from spinning.
        for _ in range(max(1, faulty_per_bag)):
            if made >= faulty_per_bag:
                break
            for fault in rng.sample(FAULT_TYPES, len(FAULT_TYPES)):
                if made >= faulty_per_bag:
                    break
                case = inject(unit, pool, fault, rng, miscount_delta_max=miscount_delta_max)
                if case is None:
                    continue
                fingerprint = tuple(tuple(sorted(shot.counts.items())) for shot in case.shots)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                cases.append(case)
                made += 1
    return cases


PLACEHOLDER_BOX = BBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0)
"""The pool reads posteriors, not geometry."""


def observation_of(
    case: Case,
    shot: Shot,
    probabilities: Mapping[str, Sequence[float]],
    class_ids: tuple[int, ...],
) -> BagObservation:
    """One photograph of one case, as the core's bag code sees it."""
    instances = []
    for part in shot.parts:
        posterior = probabilities.get(part.instance_id)
        if posterior is None:
            raise KeyError(f"no probabilities for instance {part.instance_id}")
        instances.append(
            ClassifiedInstance(
                bbox=PLACEHOLDER_BOX,
                source="policy-fit",
                probs=tuple(float(value) for value in posterior),
                class_ids=class_ids,
            )
        )
    return BagObservation(
        capture_id=case.unit_id,
        shot_index=shot.index,
        image_id=f"{case.unit_id}:{case.fault_type}:s{shot.index:02d}",
        instances=tuple(instances),
    )


def bom_of(bom: Mapping[int, int]) -> BOM:
    return BOM(entries=tuple(BOMEntry(class_id=c, quantity=q) for c, q in sorted(bom.items())))
