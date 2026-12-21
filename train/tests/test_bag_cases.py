from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from enaible2_train.bag import cases as c


def _unit(
    capture: str,
    bom: dict[int, int],
    per_shot: dict[int, int] | None = None,
    *,
    shots: int = 3,
    offset: int = 0,
) -> c.Unit:
    """A unit whose every photograph shows `per_shot` (default: exactly the BOM)."""
    contents = per_shot if per_shot is not None else bom
    built = []
    next_id = offset
    for index in range(shots):
        parts = []
        for class_id, quantity in sorted(contents.items()):
            for _ in range(quantity):
                parts.append(c.Part(instance_id=f"{capture}-{next_id}", class_id=class_id))
                next_id += 1
        built.append(c.Shot(index=index, parts=tuple(parts)))
    return c.Unit(capture_id=capture, article="a1", bom=dict(bom), shots=tuple(built))


def _population() -> list[c.Unit]:
    return [
        _unit("u1", {1: 3, 2: 2}, offset=0),
        _unit("u2", {1: 2, 3: 2}, offset=100),
        _unit("u3", {2: 1, 4: 3}, offset=200),
    ]


def _corpus(
    tmp_path: Path,
    *,
    bom: list[dict[str, int]],
    rows: list[dict[str, object]],
    unit_instances: list[dict[str, int]] | None = None,
    capture: str = "u1",
) -> tuple[Path, Path]:
    """A units file and an instance table."""
    units = tmp_path / "units.jsonl"
    units.write_text(
        json.dumps(
            {
                "capture_id": capture,
                "label": "order-a",
                "bom": bom,
                "shots": [{"index": 0, "instances": unit_instances or []}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    instances = tmp_path / "instances.jsonl"
    instances.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return units, instances


def _all_ids(units: list[c.Unit]) -> set[str]:
    return {p.instance_id for u in units for s in u.shots for p in s.parts}


class TestReading:
    def test_a_unit_keeps_its_photographs_apart(self) -> None:
        unit = _unit("u1", {1: 2, 2: 1})
        assert len(unit.shots) == 3
        assert [len(shot.parts) for shot in unit.shots] == [3, 3, 3]
        assert unit.bom == {1: 2, 2: 1}, "the BOM is the recorded one, not the union"

    def test_the_recorded_bill_of_materials_is_used_verbatim(self, tmp_path: Path) -> None:
        units, instances = _corpus(
            tmp_path,
            bom=[{"class_id": 7, "quantity": 2}],
            # Two ordered, one photographed: exactly the case a derived BOM would hide.
            rows=[
                {"annotation_id": 1, "class_id": 7, "capture_id": "u1", "shot_index": 0},
                {"annotation_id": 2, "class_id": 7, "capture_id": "u1", "shot_index": 1},
            ],
        )
        (unit,) = c.read_units(units, instances)
        assert unit.bom == {7: 2}
        assert [len(shot.parts) for shot in unit.shots] == [1, 1]

    def test_the_contents_come_from_the_instance_table(self, tmp_path: Path) -> None:
        units, instances = _corpus(
            tmp_path,
            bom=[{"class_id": 7, "quantity": 1}],
            rows=[{"annotation_id": 555, "class_id": 7, "capture_id": "u1", "shot_index": 0}],
            # The same capture in units.jsonl, with a *different* id for the same part.
            unit_instances=[{"annotation_id": 1, "class_id": 99}],
        )
        (unit,) = c.read_units(units, instances)
        assert [p.instance_id for p in unit.shots[0].parts] == ["555"]
        assert [p.class_id for p in unit.shots[0].parts] == [7]

    def test_a_capture_without_instances_is_skipped(self, tmp_path: Path) -> None:
        units, instances = _corpus(tmp_path, bom=[{"class_id": 7, "quantity": 1}], rows=[])
        assert c.read_units(units, instances) == []

    def test_both_spellings_of_a_bill_of_materials_are_read(self) -> None:
        assert c._bom_of([{"class_id": 3, "quantity": 2}]) == {3: 2}
        assert c._bom_of({"3": 2}) == {3: 2}

    def test_photographs_come_back_in_order(self, tmp_path: Path) -> None:
        units, instances = _corpus(
            tmp_path,
            bom=[{"class_id": 7, "quantity": 1}],
            rows=[
                {"annotation_id": 3, "class_id": 7, "capture_id": "u1", "shot_index": 2},
                {"annotation_id": 1, "class_id": 7, "capture_id": "u1", "shot_index": 0},
                {"annotation_id": 2, "class_id": 7, "capture_id": "u1", "shot_index": 1},
            ],
        )
        (unit,) = c.read_units(units, instances)
        assert [shot.index for shot in unit.shots] == [0, 1, 2]


class TestCoverage:
    def test_a_photograph_missing_one_instance_is_dropped(self) -> None:
        units = [_unit("u1", {1: 2})]
        known = _all_ids(units) - {units[0].shots[1].parts[0].instance_id}
        coverage = c.cover(units, known)
        assert [shot.index for shot in coverage.units[0].shots] == [0, 2]
        assert coverage.dropped_shots == 1
        assert coverage.dropped_units == ()

    def test_a_bag_survives_on_one_photograph(self) -> None:
        units = [_unit("u1", {1: 2})]
        keep = {p.instance_id for p in units[0].shots[0].parts}
        coverage = c.cover(units, keep)
        assert len(coverage.units) == 1
        assert coverage.kept_shots == 1
        assert coverage.dropped_shots == 2

    def test_a_bag_with_no_covered_photograph_is_dropped(self) -> None:
        coverage = c.cover([_unit("u1", {1: 2})], set())
        assert coverage.units == []
        assert coverage.dropped_units == ("u1",)
        assert not coverage.complete

    def test_full_coverage_reports_itself_complete(self) -> None:
        units = _population()
        assert c.cover(units, _all_ids(units)).complete


class TestInspectability:
    def test_a_bag_asking_for_an_unnameable_class_is_separated_out(self) -> None:
        units = [_unit("u1", {1: 2}), _unit("u2", {99: 1}, offset=50)]
        keep, dropped = c.inspectable(units, {1, 2, 3})
        assert [unit.capture_id for unit in keep] == ["u1"]
        assert dropped == ("u2",)

    def test_it_is_a_different_limit_from_coverage(self) -> None:
        units = [_unit("u1", {1: 2})]
        keep, dropped = c.inspectable(units, {1})
        assert keep and not dropped
        assert not c.cover(units, set()).units


class TestFaultInjection:
    @staticmethod
    def _pool() -> c.Pool:
        return c.pool_of(_population())

    def test_a_correct_case_keeps_the_ordered_bill_of_materials(self) -> None:
        case = c.correct_case(_unit("u1", {1: 3, 2: 2}))
        assert case.label == c.CORRECT
        assert case.fault_type == "none"
        assert case.bom == {1: 3, 2: 2}
        assert case.n_shots == 3

    @pytest.mark.parametrize("fault", c.FAULT_TYPES)
    def test_a_fault_applies_to_every_photograph(self, fault: c.FaultType) -> None:
        units = _population()
        case = c.inject(units[0], c.pool_of(units), fault, random.Random(3))
        assert case is not None, fault
        original = units[0]
        changed = [
            new.counts != old.counts for new, old in zip(case.shots, original.shots, strict=True)
        ]
        assert all(changed), f"{fault} left a photograph untouched: {changed}"
        assert case.label == c.FAULTY
        assert case.bom == original.bom, "the BOM is what was ordered; contents change"

    def test_every_photograph_is_changed_the_same_way(self) -> None:
        units = _population()
        case = c.inject(units[0], c.pool_of(units), "missing", random.Random(1))
        assert case is not None
        assert len({tuple(sorted(shot.counts.items())) for shot in case.shots}) == 1

    def test_missing_removes_a_class_entirely(self) -> None:
        units = _population()
        case = c.inject(units[0], c.pool_of(units), "missing", random.Random(0))
        assert case is not None
        gone = set(units[0].shots[0].counts) - set(case.shots[0].counts)
        assert len(gone) == 1

    def test_miscount_never_removes_the_last_of_a_class(self) -> None:
        units = [_unit("u1", {1: 3, 2: 1}), _unit("u2", {1: 3, 2: 1}, offset=100)]
        seen_downward = False
        for seed in range(60):
            case = c.inject(units[0], c.pool_of(units), "miscount", random.Random(seed))
            if case is None:
                continue
            before = units[0].shots[0].counts
            for shot in case.shots:
                assert set(shot.counts) == set(before), "a class vanished; that is `missing`"
            if sum(case.shots[0].counts.values()) < sum(before.values()):
                seen_downward = True
        assert seen_downward, "no downward miscount was produced; the check proved nothing"

    def test_miscount_can_also_go_upward(self) -> None:
        units = _population()
        for seed in range(60):
            case = c.inject(units[0], c.pool_of(units), "miscount", random.Random(seed))
            if case is None:
                continue
            if len(case.shots[0].parts) > len(units[0].shots[0].parts):
                return
        pytest.fail("no upward miscount in 60 draws; the direction is unreachable")

    def test_substitute_keeps_the_part_count(self) -> None:
        units = _population()
        case = c.inject(units[0], c.pool_of(units), "substitute", random.Random(1))
        assert case is not None
        for new, old in zip(case.shots, units[0].shots, strict=True):
            assert len(new.parts) == len(old.parts)

    def test_extra_adds_a_class_outside_the_bill_of_materials(self) -> None:
        units = _population()
        case = c.inject(units[0], c.pool_of(units), "extra", random.Random(0))
        assert case is not None
        added = set(case.shots[0].counts) - set(units[0].bom)
        assert len(added) == 1

    def test_borrowing_stays_inside_the_given_population(self) -> None:
        units = _population()
        available = _all_ids(units)
        for fault in c.FAULT_TYPES:
            case = c.inject(units[0], c.pool_of(units), fault, random.Random(2))
            if case is None:
                continue
            for shot in case.shots:
                assert {p.instance_id for p in shot.parts} <= available

    def test_a_bag_that_cannot_carry_a_fault_produces_none(self) -> None:
        alone = [_unit("only", {1: 1})]
        pool = c.pool_of(alone)
        assert c.inject(alone[0], pool, "substitute", random.Random(0)) is None
        assert c.inject(alone[0], pool, "extra", random.Random(0)) is None
        assert c.inject(alone[0], pool, "miscount", random.Random(0)) is None

    def test_an_unknown_fault_type_raises(self) -> None:
        units = _population()
        with pytest.raises(ValueError, match="unknown fault type"):
            c.inject(units[0], c.pool_of(units), "bent", random.Random(0))  # type: ignore[arg-type]

    def test_only_classes_in_every_photograph_can_carry_a_fault(self) -> None:
        full = _unit("u1", {1: 2, 2: 1})
        # Drop the single class-2 part from the last photograph only.
        thin = c.Shot(index=2, parts=tuple(p for p in full.shots[2].parts if p.class_id != 2))
        unit = c.Unit(full.capture_id, full.article, full.bom, (*full.shots[:2], thin))

        assert full.classes_present == (1, 2)
        assert unit.classes_present == (1,), "class 2 is not in every photograph"
        for seed in range(20):
            case = c.inject(unit, c.pool_of([unit]), "missing", random.Random(seed))
            if case is None:
                continue
            assert all(2 in shot.counts for shot in case.shots[:2]), (
                "class 2 was chosen as the victim even though a photograph lacks it"
            )


class TestBuildingTheCaseSet:
    def test_one_correct_case_per_bag_plus_the_faults(self) -> None:
        cases = c.build_cases(_population(), faulty_per_bag=4)
        correct = [case for case in cases if case.label == c.CORRECT]
        assert len(correct) == 3
        assert len(cases) > 3

    def test_a_repeated_fault_type_yields_a_different_case(self) -> None:
        cases = c.build_cases(_population(), faulty_per_bag=8, seed=5)
        for unit_id in {case.unit_id for case in cases}:
            faulty = [case for case in cases if case.unit_id == unit_id and case.label == c.FAULTY]
            fingerprints = [
                tuple(tuple(sorted(shot.counts.items())) for shot in case.shots) for case in faulty
            ]
            assert len(fingerprints) == len(set(fingerprints)), unit_id

    def test_asking_for_more_negatives_gives_more(self) -> None:
        few = c.build_cases(_population(), faulty_per_bag=1, seed=5)
        many = c.build_cases(_population(), faulty_per_bag=8, seed=5)
        assert sum(x.label == c.FAULTY for x in many) > sum(x.label == c.FAULTY for x in few)

    def test_a_bag_that_can_carry_little_is_not_padded(self) -> None:
        alone = [_unit("only", {1: 2}), _unit("other", {1: 2}, offset=50)]
        cases = c.build_cases(alone, faulty_per_bag=8, seed=1)
        for unit_id in {case.unit_id for case in cases}:
            faulty = [case for case in cases if case.unit_id == unit_id and case.label == c.FAULTY]
            assert len(faulty) <= 8

    def test_it_is_reproducible_from_the_seed(self) -> None:
        first = c.build_cases(_population(), seed=7, faulty_per_bag=2)
        second = c.build_cases(_population(), seed=7, faulty_per_bag=2)
        assert [(x.unit_id, x.fault_type) for x in first] == [
            (y.unit_id, y.fault_type) for y in second
        ]

    def test_asking_for_one_fault_gives_one(self) -> None:
        cases = c.build_cases(_population(), faulty_per_bag=1)
        assert sum(case.label == c.FAULTY for case in cases) <= 3
