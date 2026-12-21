from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from enaible2_train.corpus import planning, station
from enaible2_train.corpus.store import Store
from enaible2_train.data import atomic
from enaible2_train.datagen.run import PlannedScene

CLASSES = tuple(range(12))
SIZES = {"train": 3000, "cal": 600}


def _hash(*parts: object) -> float:
    key = "|".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") / 2**32


class ObjectsGenerator:
    """Places the planned objects; a small share fails to place (3 %)."""

    def __init__(self) -> None:
        self.calls = 0
        self.scenes = 0

    def generate(self, plan: Sequence[PlannedScene], out: Path) -> list[dict[str, Any]]:
        self.calls += 1
        described = []
        for entry in plan:
            instances: list[dict[str, Any]] = []
            for slot, (class_id, sprite) in enumerate(entry.objects):
                if _hash(entry.seed, slot) < 0.03:
                    continue
                instances.append(
                    {
                        "instance_id": len(instances) + 1,
                        "class_id": class_id,
                        "sprite": sprite,
                        "bbox": [float(70 * len(instances)), 10.0, 50.0, 40.0],
                        "area": 2000.0,
                    }
                )
            file_name = f"{entry.stem}.jpg"
            image = out / "images" / file_name
            if image.exists():
                raise FileExistsError(image)
            atomic.write_bytes(image, f"{entry.stem}|{entry.seed}".encode())
            scene = {**entry.as_dict(), "file_name": file_name, "width": 900, "height": 600,
                     "instances": instances}  # fmt: skip
            atomic.write_text(
                out / "_scene" / f"{entry.stem}.json", json.dumps(scene, sort_keys=True) + "\n"
            )
            described.append(scene)
            self.scenes += 1
        return described


class Detector:
    """Stand-in for SAM3: the truth boxes, with an optional per-class `miss` share."""

    def __init__(self, miss: dict[int, float] | None = None) -> None:
        self.miss = miss or {}
        self.calls = 0

    def detect(self, images: Path, files: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
        self.calls += 1
        found: dict[str, list[dict[str, Any]]] = {}
        for name in files:
            described = json.loads(
                (images.parent / "_scene" / f"{Path(name).stem}.json").read_text()
            )
            found[name] = [
                {"box_xywh": list(instance["bbox"]), "score": 0.9}
                for index, instance in enumerate(described["instances"])
                if _hash(described["scene_id"], index)
                >= self.miss.get(int(instance["class_id"]), 0.0)
            ]
        return found


def library(rounds: dict[int, tuple[int, ...]] | None = None, classes: Sequence[int] = CLASSES,
            gone: set[str] | None = None) -> planning.Library:  # fmt: skip
    by_class: dict[int, dict[int, tuple[str, ...]]] = {}
    round_of: dict[str, int] = {}
    for c in classes:
        for r in (rounds or {}).get(c, (0,)):
            names = tuple(
                n for n in (f"{c}/r{r}-{i}.png" for i in range(4)) if n not in (gone or set())
            )
            by_class.setdefault(c, {})[r] = names
            round_of.update(dict.fromkeys(names, r))
    return planning.Library(by_class=by_class, round_of=round_of)


def run(root: Path, *, classes: Sequence[int] = CLASSES, lib: planning.Library | None = None,
        seed: int = 1, miss: dict[int, float] | None = None, fingerprint: str = "sha256:F",
        generator: ObjectsGenerator | None = None, detector: Detector | None = None,
        **params: Any) -> dict[str, Any]:  # fmt: skip
    return station.run(
        Store(root),
        station.Job(tuple(classes), seed),
        library=lib or library(classes=classes),
        generator=generator or ObjectsGenerator(),
        detector=detector or Detector(miss),
        params=planning.Params(sizes=SIZES, **params),
        fingerprint=fingerprint,
        fingerprint_parts={"test": True},
        superclass_of=dict.fromkeys(range(100), "screw"),
    )


def worst(manifest: dict[str, Any], split: str = "train") -> float:
    return float(manifest["splits"][split]["worst_group"])


def test_the_first_job_builds_and_balances_the_corpus(tmp_path: Path) -> None:
    manifest = run(tmp_path, miss={5: 0.4})
    assert manifest["job"]["full_build"] and manifest["job"]["full_reason"] == "no corpus"
    assert manifest["splits"]["train"]["scenes"] == SIZES["train"]
    assert manifest["splits"]["cal"]["scenes"] == SIZES["cal"]
    assert worst(manifest) >= 0.95, "including the class SAM3 misses 40 % of the time"
    cal = manifest["splits"]["cal"]["target_reached"].values()
    assert min(cal) >= 0.8 and max(cal) <= 1.25


def test_a_new_class_is_added_like_a_rebuild_and_only_new_scenes_see_sam3(tmp_path: Path) -> None:
    run(tmp_path)
    before = Store(tmp_path).current()
    generator = ObjectsGenerator()
    manifest = run(tmp_path, classes=(*CLASSES, 40), seed=2, generator=generator)
    assert manifest["job"]["added"] == [40] and not manifest["job"]["full_build"]
    assert worst(manifest) >= 0.95
    train = manifest["splits"]["train"]
    assert train["scenes"] == SIZES["train"]
    # as in a rebuild: about the share of scenes that would carry class 40 (~40 %), not all
    assert generator.scenes < 0.6 * (SIZES["train"] + SIZES["cal"])
    # kept scenes are hard links of the previous version
    store = Store(tmp_path)
    old = store.path(before or 0) / "images"
    new = store.path(store.current() or 0) / "images"
    shared = [p.name for p in new.iterdir() if (old / p.name).exists()]
    assert shared and all((old / n).stat().st_ino == (new / n).stat().st_ino for n in shared[:50])


def test_one_sam3_batch_per_round_for_both_splits(tmp_path: Path) -> None:
    run(tmp_path)
    detector = Detector()
    manifest = run(tmp_path, classes=(*CLASSES, 40), seed=2, detector=detector)
    assert detector.calls == manifest["job"]["rounds"]


def test_reteaching_swaps_scenes_of_the_class_and_weights_the_new_round(tmp_path: Path) -> None:
    run(tmp_path)
    lib = library({3: (0, 7)})
    generator = ObjectsGenerator()
    manifest = run(tmp_path, lib=lib, seed=3, generator=generator)
    assert manifest["job"]["retaught"] == {"3": 7}
    assert manifest["splits"]["train"]["scenes"] == SIZES["train"]
    reached = manifest["splits"]["train"]["target_reached"]
    assert reached["3:7"] >= 0.95 and reached["3:0"] >= 0.95
    assert worst(manifest) >= 0.94
    # only a swap, no rebuild: far below half the corpus
    assert generator.scenes < 0.35 * (SIZES["train"] + SIZES["cal"])
    shares = planning.shares((0, 7), 2.0, 0.3)
    assert shares[7] > shares[0]


def test_a_deleted_class_and_a_deleted_capture_leave_no_scene(tmp_path: Path) -> None:
    run(tmp_path)
    lib = library(classes=CLASSES[:-1], gone={"2/r0-1.png"})
    manifest = run(tmp_path, classes=CLASSES[:-1], lib=lib, seed=4)
    assert manifest["job"]["deleted"] == [CLASSES[-1]]
    store = Store(tmp_path)
    inventory = (store.path(store.current() or 0) / "inventory.jsonl").read_text()
    for line in inventory.splitlines():
        scene = json.loads(line)
        assert all(c != CLASSES[-1] for c, _ in scene["sprites"])
        assert all(s != "2/r0-1.png" for _, s in scene["sprites"])
    assert manifest["splits"]["train"]["scenes"] == SIZES["train"]


def test_the_same_state_job_and_seed_give_the_same_version(tmp_path: Path) -> None:
    for name in ("a", "b"):
        run(tmp_path / name)
        run(tmp_path / name, classes=(*CLASSES, 40), seed=9)
    a = (tmp_path / "a" / "v2" / "inventory.jsonl").read_bytes()
    b = (tmp_path / "b" / "v2" / "inventory.jsonl").read_bytes()
    assert a == b
    assert (tmp_path / "a" / "v2" / "index" / "train" / "instances.jsonl").read_bytes() == (
        tmp_path / "b" / "v2" / "index" / "train" / "instances.jsonl"
    ).read_bytes()


def test_a_new_fingerprint_rebuilds(tmp_path: Path) -> None:
    run(tmp_path)
    manifest = run(tmp_path, fingerprint="sha256:G", seed=5)
    assert (
        manifest["job"]["full_build"] and manifest["job"]["full_reason"] == "different fingerprint"
    )


def test_very_many_new_classes_rebuild_instead_of_updating(tmp_path: Path) -> None:
    run(tmp_path)
    manifest = run(tmp_path, classes=(*CLASSES, *range(40, 70)), seed=6)
    assert manifest["job"]["full_build"]
    assert "limit" in manifest["job"]["full_reason"]


@pytest.mark.parametrize(
    ("known", "retaught", "added"), [(6, 3, 0), (12, 6, 0), (30, 10, 0), (6, 1, 2), (6, 6, 0)]
)
def test_reteaching_many_classes_rebuilds_instead_of_failing(
    tmp_path: Path, known: int, retaught: int, added: int
) -> None:
    before = tuple(range(known))
    run(tmp_path, classes=before)
    classes = (*before, *range(40, 40 + added))
    lib = library({c: (0, 7) for c in range(retaught)}, classes=classes)
    manifest = run(tmp_path, classes=classes, lib=lib, seed=6)
    assert manifest["job"]["retaught"] == {str(c): 7 for c in range(retaught)}
    assert manifest["job"]["full_build"] and "limit" in manifest["job"]["full_reason"]
    for name, size in SIZES.items():
        assert manifest["splits"][name]["scenes"] == size
    # small groups keep up to 2 sigma of counting noise
    assert worst(manifest) >= 0.85


@pytest.mark.parametrize("retaught", range(1, 7))
@pytest.mark.parametrize("rebuild_share", [0.8, 1.0])
def test_an_update_never_plans_more_scenes_than_the_corpus_holds(
    tmp_path: Path, retaught: int, rebuild_share: float
) -> None:
    run(tmp_path)
    lib = library({c: (0, 7) for c in range(retaught)})
    manifest = run(tmp_path, lib=lib, seed=6, rebuild_share=rebuild_share)
    for name, size in SIZES.items():
        assert manifest["splits"][name]["scenes"] == size
    # small groups keep up to 2 sigma of counting noise
    assert worst(manifest) >= 0.85


def test_the_training_index_is_capped_per_class_and_round(tmp_path: Path) -> None:
    run(tmp_path)
    run(tmp_path, lib=library({3: (0, 7)}), seed=3)
    store = Store(tmp_path)
    base = store.path(store.current() or 0)
    manifest = json.loads((base / "manifest.json").read_text())
    rows = [
        json.loads(line)
        for line in (base / "index" / "train" / "instances.jsonl").read_text().splitlines()
    ]
    sam3 = [r for r in rows if r["box_source"] == "sam3"]
    per_class: dict[int, int] = {}
    for row in sam3:
        per_class[row["class_id"]] = per_class.get(row["class_id"], 0) + 1
    t = manifest["targets"]["train"]
    assert max(per_class.values()) <= t + 1


def test_a_stale_staging_directory_can_be_discarded(tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / ".staging-v2" / "images").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run(tmp_path, seed=2)
    manifest = station.run(
        Store(tmp_path), station.Job(CLASSES, 2), library=library(), generator=ObjectsGenerator(),
        detector=Detector(), params=planning.Params(sizes=SIZES), fingerprint="sha256:F",
        fingerprint_parts={}, superclass_of={}, discard_stale=True,
    )  # fmt: skip
    assert manifest["version"] == 2


def test_a_job_goes_on_after_a_crash_just_before_publishing(tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / "v2" / "images").mkdir(parents=True)  # renamed, but `current` still names v1
    manifest = station.run(
        Store(tmp_path), station.Job(CLASSES, 2), library=library(), generator=ObjectsGenerator(),
        detector=Detector(), params=planning.Params(sizes=SIZES), fingerprint="sha256:F",
        fingerprint_parts={}, superclass_of={}, discard_stale=True,
    )  # fmt: skip
    assert manifest["version"] == 2 and Store(tmp_path).current() == 2


def test_prune_keeps_current_the_newest_and_protected(tmp_path: Path) -> None:
    run(tmp_path)
    for seed in (2, 3, 4):
        run(tmp_path, seed=seed, classes=(*CLASSES, 40 + seed))
    store = Store(tmp_path)
    removed = station.prune(store, keep=2, protect=[1])
    assert removed == [2]
    assert store.versions() == [1, 3, 4] and store.current() == 4


def test_shares_follow_the_half_life_with_a_floor() -> None:
    shares = planning.shares((0, 1, 3, 7), 2.0, 0.3)
    assert list(shares) == [7, 3, 1, 0]
    assert sum(shares.values()) == pytest.approx(1.0)
    assert round(shares[7], 3) == 0.348 and round(shares[0], 3) == 0.172
    assert planning.threshold(4000, 0.01) == pytest.approx(2 * 4000**0.5)


def test_a_class_without_sprites_stays_out_and_is_named(tmp_path: Path) -> None:
    manifest = run(tmp_path, classes=(*CLASSES, 69), lib=library())
    assert manifest["without_sprites"] == [69] and 69 not in manifest["classes"]
    assert worst(manifest) >= 0.95


def test_a_library_of_station_captures_alone_builds_the_corpus(tmp_path: Path) -> None:
    manifest = run(tmp_path, lib=library(dict.fromkeys(CLASSES, (1,))))
    assert manifest["job"]["full_build"]
    assert worst(manifest) >= 0.95
    later = run(tmp_path, lib=library({**dict.fromkeys(CLASSES, (1,)), 3: (1, 2)}), seed=2)
    assert later["job"]["retaught"] == {"3": 2}


class TestTheCommandLine:
    def test_a_superclass_is_parsed_and_checked(self) -> None:
        import argparse

        assert station.parse_superclass("83=screw") == (83, "screw")
        assert station.parse_superclass("7= Washer") == (7, "washer")
        with pytest.raises(argparse.ArgumentTypeError):
            station.parse_superclass("7=bolt")

    def test_missing_material_fails_before_any_work(self, tmp_path: Path) -> None:
        import cv2
        import numpy as np

        from enaible2_train.datagen.run import generator_config

        config = generator_config()
        with pytest.raises(station.CorpusError, match="no sprite library"):
            station.check_material(tmp_path, config)
        assets = tmp_path / "datasets" / "assets"
        assets.mkdir(parents=True)
        (assets / "sprites.records.json").write_text("[]")
        with pytest.raises(station.CorpusError, match="empty plate"):
            station.check_material(tmp_path, config)
        (assets / "backgrounds").mkdir()
        plate = np.zeros((200, 300, 3), np.uint8)
        plate[20:180, 20:280] = 220
        cv2.imwrite(str(assets / "backgrounds" / "plate.jpg"), plate)
        assert station.check_material(tmp_path, config) == assets / "sprites.records.json"

    def test_the_fingerprint_needs_no_bundle(self, tmp_path: Path) -> None:
        import numpy as np

        from enaible2_train.data.sam3_infer import OperatingPoint
        from enaible2_train.datagen.run import generator_config

        backgrounds = tmp_path / "datasets" / "assets" / "backgrounds"
        backgrounds.mkdir(parents=True)
        (backgrounds / "plate.jpg").write_bytes(np.arange(10, dtype=np.uint8).tobytes())
        parts = station.fingerprint_parts(
            tmp_path, generator_config(), sam3_sha256="sha256:x", operating_point=None,
            recipe="gray",
        )  # fmt: skip
        assert parts["operating_point"] == OperatingPoint().as_dict()
        (backgrounds / "plate-2.jpg").write_bytes(b"other")
        again = station.fingerprint_parts(
            tmp_path, generator_config(), sam3_sha256="sha256:x", operating_point=None,
            recipe="gray",
        )  # fmt: skip
        assert again["backgrounds"] != parts["backgrounds"]

    def test_the_checkpoint_hash_comes_from_the_bundle_or_the_file(self, tmp_path: Path) -> None:
        import hashlib

        checkpoint = tmp_path / "sam3.pt"
        checkpoint.write_bytes(b"weights")
        expected = "sha256:" + hashlib.sha256(b"weights").hexdigest()
        assert station.sam3_hash(checkpoint, None) == expected
        ref = tmp_path / "sam3.ref.json"
        ref.write_text(json.dumps({"sha256": "sha256:bundle"}))
        assert station.sam3_hash(checkpoint, ref) == "sha256:bundle"
