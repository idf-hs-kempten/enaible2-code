from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from enaible2_core.bag import pool
from enaible2_core.bag.policy import EvidenceSet, PoolSettings, Sampling, refit
from enaible2_core.bundle import (
    BundleError,
    ClassEntry,
    ClassTable,
    Registry,
    Sam3Ref,
    SuperclassPoint,
    build_bundle,
)


def _evidence(tmp: Path, weights: str) -> tuple[Path, EvidenceSet]:
    rng = np.random.default_rng(1)
    cands = np.array([[1, 0], [0, 0]], dtype=np.int64)
    cases, labels = [], []
    for i in range(300):
        good = i < 100
        s = rng.uniform(2, 5) if good else rng.uniform(-3, 1)
        lg = np.array([s, 0.0])
        cases.append(pool.Evidence(cands, 0, (lg - np.log(np.exp(lg).sum()),), (False,), 1.0))
        labels.append(int(good))
    es = EvidenceSet(tuple(cases), np.array(labels), weights, 1.0, Sampling())
    return es.save(tmp / f"ev-{weights[:4]}.npz"), es


def _bundle(root: Path, tmp: Path, weights: str, created: str) -> str:
    sam3 = root / "sam3" / "sam3.pt"
    sam3.parent.mkdir(parents=True, exist_ok=True)
    if not sam3.exists():
        sam3.write_bytes(b"sam3")
    from enaible2_core.bundle.io import sha256_file

    classifier = tmp / f"clf-{weights[:4]}.pt"
    classifier.write_bytes(weights.encode())
    evidence_path, es = _evidence(tmp, weights)
    policy = refit(es, PoolSettings(accept_target=0.02, final_target=0.05), check_edge=False)
    staging = build_bundle(
        tmp / "staging",
        classifier=classifier,
        state_dict_sha256=weights,
        arch="convnext_base",
        class_table=ClassTable(
            class_ids=(0,), classes=(ClassEntry(class_id=0, part_number="100-001"),)
        ),
        sam3=Sam3Ref(
            checkpoint="sam3/sam3.pt",
            sha256=sha256_file(sam3),
            operating_point={"screw": SuperclassPoint(conf=0.68, nms=0.49)},
        ),
        policy=policy,
        evidence=evidence_path,
        metrics={"frr": 0.14},
        created_at=created,
    )
    return Registry(root).install(staging)


@pytest.fixture
def two(tmp_path: Path) -> tuple[Registry, str, str]:
    root = tmp_path / "models"
    a = _bundle(root, tmp_path, "a" * 64, "2025-03-14T10:00:00+00:00")
    b = _bundle(root, tmp_path, "b" * 64, "2025-03-14T11:00:00+00:00")
    return Registry(root), a, b


def test_ids_carry_time_and_weights(two: tuple[Registry, str, str]) -> None:
    _registry, a, b = two
    assert a == "20250314-100000_aaaaaaaa" and b.endswith("_bbbbbbbb")


def test_activate_and_rollback(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.mark_factory(a)
    assert registry.activate(a, deep=False) is None
    assert registry.activate(b, deep=False) == a
    assert registry.active_id() == b
    assert registry.rollback(deep=False) == a
    statuses = {i.bundle_id: i.status for i in registry.list_bundles()}
    assert statuses == {a: "active", b: "retired"}
    assert next(i for i in registry.list_bundles() if i.bundle_id == a).factory


def test_a_failing_smoke_test_rolls_back(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.activate(a, deep=False)

    def broken(_bundle: object) -> None:
        raise RuntimeError("no detections on the golden image")

    with pytest.raises(BundleError, match="smoke test"):
        registry.activate(b, smoke_test=broken, deep=False)
    assert registry.active_id() == a


def test_a_first_model_failing_its_smoke_test_leaves_no_active_model(
    two: tuple[Registry, str, str],
) -> None:
    registry, a, b = two

    def broken(_bundle: object) -> None:
        raise RuntimeError("no detections on the golden image")

    with pytest.raises(BundleError, match="smoke test"):
        registry.activate(a, smoke_test=broken, deep=False)
    assert registry.active_id() is None
    assert {i.bundle_id: i.status for i in registry.list_bundles()}[a] == "candidate"
    assert registry.was_active(a), "tried once: automatic activation does not repeat it"
    # Boot repair must not bring the failed model back.
    with pytest.raises(BundleError, match="no usable bundle"):
        registry.ensure_active()
    assert registry.active_id() is None
    # A later model that passes becomes active; boot repair keeps it.
    registry.activate(b, deep=False)
    registry.active_link.unlink()
    assert registry.ensure_active().bundle_id == b


def test_the_smoke_test_runs_before_the_switch(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.activate(a, deep=False)
    seen: list[str | None] = []

    def check(_bundle: object) -> None:
        seen.append(registry.active_id())

    registry.activate(b, smoke_test=check, deep=False)
    assert seen == [a] and registry.active_id() == b


def test_a_crash_during_the_smoke_test_leaves_active_unchanged(
    two: tuple[Registry, str, str],
) -> None:
    # A hung CUDA call ends the process (watchdog, os._exit); a BaseException stands in.
    registry, a, b = two
    registry.activate(a, deep=False)

    def crash(_bundle: object) -> None:
        raise SystemExit(70)

    with pytest.raises(SystemExit):
        registry.activate(b, smoke_test=crash, deep=False)
    after_restart = Registry(registry.root)
    assert after_restart.active_id() == a and after_restart.ensure_active().bundle_id == a
    assert not after_restart.was_active(b), "never tested to the end: may be tried again"


def test_a_corrupt_file_is_detected(two: tuple[Registry, str, str]) -> None:
    registry, a, _b = two
    (registry.bundles / a / "classes.json").write_text("{}")
    with pytest.raises(BundleError, match="corrupt"):
        registry.open(a)
    assert {i.bundle_id: i.status for i in registry.list_bundles()}[a] == "invalid"


def test_boot_repair_never_switches_away_from_a_broken_active(
    two: tuple[Registry, str, str],
) -> None:
    registry, a, b = two
    registry.mark_factory(a)
    registry.activate(b, deep=False)
    (registry.bundles / b / "manifest.json").write_text("broken")
    with pytest.raises(BundleError, match="manifest"):
        registry.ensure_active()
    assert registry.active_id() == b
    assert [row["activated"] for row in registry.history()] == [b]


def test_boot_repair_restores_a_missing_link_from_the_log(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.mark_factory(a)
    registry.activate(b, deep=False)
    registry.active_link.unlink()
    assert registry.ensure_active().bundle_id == b
    assert registry.active_id() == b
    assert "missing" in registry.history()[-1]["reason"]


def test_boot_repair_of_a_dangling_link_takes_the_activation_before(
    two: tuple[Registry, str, str],
) -> None:
    import shutil

    registry, a, b = two
    registry.mark_factory(a)
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    shutil.rmtree(registry.bundles / b)
    assert registry.ensure_active().bundle_id == a
    row = registry.history()[-1]
    assert (row["activated"], row["previous"]) == (a, b) and "dangling" in row["reason"]


def test_boot_repair_restores_the_choice_even_if_it_does_not_open(
    two: tuple[Registry, str, str],
) -> None:
    # The latest activation is the operator's choice; if it is broken, the caller reports
    # that instead of silently falling back to an older one.
    registry, a, b = two
    registry.mark_factory(a)
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    registry.active_link.unlink()
    (registry.bundles / b / "classes.json").write_text("{}")
    with pytest.raises(BundleError, match="corrupt"):
        registry.ensure_active()
    assert registry.active_id() == b


def test_discard_incoming_removes_leftovers_only_when_the_lock_is_free(
    two: tuple[Registry, str, str],
) -> None:
    from enaible2_core.bundle.io import exclusive_lock

    registry, a, _b = two
    leftover = registry.bundles / f".incoming-{a}x"
    (leftover / "sub").mkdir(parents=True)
    (leftover / "sub" / "f").write_bytes(b"half")
    with exclusive_lock(registry.lock_file):
        # Another process holds the flock (an install is running): touch nothing.
        # flock is per open file description, so the same process is locked out too.
        assert registry.discard_incoming() == []
        assert leftover.exists()
    assert registry.discard_incoming() == [leftover.name]
    assert not leftover.exists()
    assert a in registry.ids()


def test_install_syncs_the_tree_before_it_is_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from enaible2_core.bundle.io import fsync_tree as original

    synced: list[Path] = []

    def record(path: Path) -> None:
        assert (path / "manifest.json").is_file()  # still under the staging name
        synced.append(path)
        original(path)

    monkeypatch.setattr("enaible2_core.bundle.registry.fsync_tree", record)
    bundle_id = _bundle(tmp_path / "models", tmp_path, "d" * 64, "2025-03-20T10:00:00+00:00")
    assert synced and all(p != tmp_path / "models" / "bundles" / bundle_id for p in synced)


def test_deep_verification_runs_outside_the_lock(
    two: tuple[Registry, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from enaible2_core.bundle.io import LockHeldError, exclusive_lock

    registry, a, _b = two
    original = Registry.open
    seen: list[bool] = []

    def watching(self: Registry, bundle_id: str, *, deep: bool = False):  # type: ignore[no-untyped-def]
        if deep:
            try:
                with exclusive_lock(self.lock_file, blocking=False):
                    seen.append(True)
            except LockHeldError:
                seen.append(False)
            return original(self, bundle_id, deep=False)
        return original(self, bundle_id, deep=False)

    monkeypatch.setattr(Registry, "open", watching)
    registry.activate(a, deep=True)
    assert seen == [True]


def test_a_torn_log_line_is_ignored(two: tuple[Registry, str, str]) -> None:
    registry, a, _b = two
    registry.activate(a, deep=False)
    with registry.log_file.open("a") as handle:
        handle.write('{"activated": "x", "prev')
    assert [row["activated"] for row in registry.history()] == [a]


def test_uncoupled_policy_is_refused(tmp_path: Path) -> None:
    evidence_path, es = _evidence(tmp_path, "a" * 64)
    policy = refit(es, PoolSettings(accept_target=0.02, final_target=0.05), check_edge=False)
    classifier = tmp_path / "c.pt"
    classifier.write_bytes(b"x")
    with pytest.raises(ValueError, match="fitted for"):
        build_bundle(
            tmp_path / "s",
            classifier=classifier,
            state_dict_sha256="c" * 64,
            arch="x",
            class_table=ClassTable(class_ids=(0,), classes=()),
            sam3=Sam3Ref(checkpoint="sam3/x.pt", sha256="sha256:0", operating_point={}),
            policy=policy,
            evidence=evidence_path,
        )


def test_prune_keeps_active_and_factory(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.mark_factory(a)
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    assert registry.prune(keep=0) == []  # a is factory, b is active
    assert json.loads((registry.bundles / b / "manifest.json").read_text())["bundle_id"] == b


def test_prune_removes_old_candidates_when_asked(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.mark_factory(a)
    registry.activate(a, deep=False)
    assert registry.prune(keep=5) == []  # b is a candidate, kept by default
    assert registry.prune(keep=5, keep_candidates=0) == [b]
    assert registry.ids() == [a]


def test_order_is_install_order_not_the_clock(tmp_path: Path) -> None:
    # The second bundle was built while the clock stood a year back: its id sorts first,
    # but it was installed last and is the newest.
    root = tmp_path / "models"
    a = _bundle(root, tmp_path, "a" * 64, "2025-03-14T10:00:00+00:00")
    b = _bundle(root, tmp_path, "b" * 64, "2024-03-14T10:00:00+00:00")
    registry = Registry(root)
    assert b < a
    assert registry.ids() == [a, b]
    assert (registry.generation(a), registry.generation(b)) == (1, 2)
    assert [i.generation for i in registry.list_bundles()] == [1, 2]


def test_prune_follows_install_order(tmp_path: Path) -> None:
    root = tmp_path / "models"
    a = _bundle(root, tmp_path, "a" * 64, "2025-03-14T10:00:00+00:00")
    old_clock = _bundle(root, tmp_path, "b" * 64, "2020-01-01T00:00:00+00:00")
    registry = Registry(root)
    registry.mark_factory(a)
    registry.activate(a, deep=False)
    third = _bundle(root, tmp_path, "c" * 64, "2019-01-01T00:00:00+00:00")
    # Two candidates; keep one: the older install goes, whatever its id says.
    assert registry.prune(keep=5, keep_candidates=1) == [old_clock]
    assert registry.ids() == [a, third]


def test_boot_repair_retires_a_second_active(two: tuple[Registry, str, str]) -> None:
    # Power cut after the link switched to b but before a's status became `retired`.
    registry, a, b = two
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    registry.set_status(a, "active")
    assert registry.ensure_active().bundle_id == b
    statuses = {i.bundle_id: i.status for i in registry.list_bundles()}
    assert statuses == {a: "retired", b: "active"}


def test_rollback_without_a_log_row(two: tuple[Registry, str, str]) -> None:
    # Power cut after the link switched but before the activation was logged.
    registry, a, b = two
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    registry.log_file.write_text("")
    assert registry.rollback(deep=False) == a


@pytest.fixture
def three(tmp_path: Path) -> tuple[Registry, str, str, str]:
    root = tmp_path / "models"
    a = _bundle(root, tmp_path, "a" * 64, "2025-03-14T10:00:00+00:00")
    b = _bundle(root, tmp_path, "b" * 64, "2025-03-14T11:00:00+00:00")
    c = _bundle(root, tmp_path, "c" * 64, "2025-03-14T12:00:00+00:00")
    return Registry(root), a, b, c


def test_previous_is_none_without_an_earlier_model(two: tuple[Registry, str, str]) -> None:
    registry, a, _b = two
    assert registry.previous_id() is None
    registry.activate(a, deep=False)
    assert registry.previous_id() is None
    with pytest.raises(BundleError, match="no earlier bundle"):
        registry.rollback(deep=False)
    assert registry.active_id() == a


def test_previous_toggles_between_the_last_two(three: tuple[Registry, str, str, str]) -> None:
    registry, a, b, c = three
    for bundle_id in (a, b, c):
        registry.activate(bundle_id, deep=False)
    assert registry.previous_id() == b
    assert registry.rollback(deep=False) == b
    assert registry.previous_id() == c
    assert registry.rollback(deep=False) == c
    assert registry.previous_id() == b


def test_previous_follows_activations_not_install_order(
    three: tuple[Registry, str, str, str],
) -> None:
    # c was installed last but never activated; going from b back to a by hand makes b
    # the previous one, not c and not a's predecessor.
    registry, a, b, _c = three
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    registry.activate(a, deep=False)
    assert registry.previous_id() == b


def test_previous_skips_a_model_whose_smoke_test_failed(
    three: tuple[Registry, str, str, str],
) -> None:
    registry, a, b, c = three
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)

    def broken(_bundle: object) -> None:
        raise RuntimeError("no detections on the golden image")

    with pytest.raises(BundleError, match="smoke test"):
        registry.activate(c, smoke_test=broken, deep=False)
    assert registry.active_id() == b
    # c never inspected anything: the way back is to a, as before the failed attempt.
    assert registry.previous_id() == a
    assert registry.rollback(deep=False) == a


def test_previous_skips_a_pruned_model(three: tuple[Registry, str, str, str]) -> None:
    registry, a, b, c = three
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    registry.activate(c, deep=False)
    registry.activate(b, deep=False)
    shutil.rmtree(registry.bundles / c)
    # b's latest activation came from c, which is gone; the one before came from a.
    assert registry.previous_id() == a


def test_previous_ignores_reactivating_the_active_one(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    registry.activate(a, deep=False)
    registry.activate(b, deep=False)
    registry.activate(b, deep=False)
    assert registry.previous_id() == a


def test_a_newer_manifest_field_does_not_invalidate(two: tuple[Registry, str, str]) -> None:
    registry, a, _b = two
    path = registry.bundles / a / "manifest.json"
    data = json.loads(path.read_text())
    data["field_from_the_future"] = 1
    path.write_text(json.dumps(data))
    # Only the manifest's own content changed, and it is not hashed in itself.
    assert registry.open(a).bundle_id == a


def test_install_across_mount_points_copies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno

    staging_root = tmp_path / "staging"
    original = Path.rename

    def rename(self: Path, target: Path) -> Path:
        if self.parent == staging_root:
            raise OSError(errno.EXDEV, "Invalid cross-device link", str(self))
        return original(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    root = tmp_path / "models"
    bundle_id = _bundle(root, tmp_path, "c" * 64, "2025-03-20T10:00:00+00:00")
    registry = Registry(root)
    assert {i.bundle_id: i.status for i in registry.list_bundles()} == {bundle_id: "candidate"}
    registry.open(bundle_id)
    assert not any(p.name.startswith(".incoming-") for p in registry.bundles.iterdir())


def test_capture_sets_round_trip_through_the_manifest(tmp_path: Path) -> None:
    from enaible2_core.bundle.manifest import Manifest
    from enaible2_core.station.api import capture_fingerprint

    fingerprint = capture_fingerprint(["b", "a"])
    assert fingerprint == capture_fingerprint(["a", "b"]) != capture_fingerprint(["a"])
    root = tmp_path / "models"
    bundle_id = _bundle(root, tmp_path, "d" * 64, "2025-03-20T11:00:00+00:00")
    manifest = Registry(root).open(bundle_id).manifest
    assert manifest.capture_sets == {}
    data = json.loads(manifest.model_dump_json())
    data["capture_sets"] = {"78": fingerprint}
    assert Manifest.model_validate(data).capture_sets == {78: fingerprint}


def test_was_active_follows_the_log_the_link_and_retired(two: tuple[Registry, str, str]) -> None:
    registry, a, b = two
    assert not registry.was_active(a) and not registry.was_active(b)
    registry.activate(a, deep=False)
    assert registry.was_active(a) and not registry.was_active(b)

    def broken(_bundle: object) -> None:
        raise RuntimeError("no detections on the golden image")

    with pytest.raises(BundleError):
        registry.activate(b, smoke_test=broken, deep=False)
    assert registry.active_id() == a and registry.was_active(b)
    registry.log_file.unlink()  # without the log, the link and `retired` still count
    assert registry.was_active(a)
    registry.set_status(b, "retired")
    assert registry.was_active(b)


def test_boot_repair_skips_a_bundle_whose_latest_smoke_test_failed(
    two: tuple[Registry, str, str],
) -> None:
    registry, a, b = two
    registry.mark_factory(b)
    registry.activate(a, deep=False)

    def broken(_bundle: object) -> None:
        raise RuntimeError("no detections on the golden image")

    with pytest.raises(BundleError):
        registry.activate(b, smoke_test=broken, deep=False)
    registry.active_link.unlink()
    assert registry.ensure_active().bundle_id == a, "a passed; the factory b was rejected"
    with pytest.raises(BundleError):
        registry.activate(a, smoke_test=broken, deep=False)  # now a fails too
    registry.active_link.unlink()
    with pytest.raises(BundleError, match="no usable bundle"):
        registry.ensure_active()
    registry.activate(b, deep=False)  # b passes later: usable again
    registry.active_link.unlink()
    assert registry.ensure_active().bundle_id == b
