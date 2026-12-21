"""The model registry: plain files, every mutation atomic and under one flock.

    <root>/
        bundles/<id>/        one directory per model, unchanged after install
        sam3/<file>.pt       detector checkpoints, referenced by hash
        active -> bundles/<id>
        factory              id of the shipped bundle, if any
        activations.jsonl    append-only history, used for rollback
        .lock                flock for every mutation

Order follows the install generation, not the clock. Slow verification happens before the
lock is taken.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from enaible2_core.bag.policy import CouplingError, PoolPolicy
from enaible2_core.bundle import manifest as mf
from enaible2_core.bundle.io import (
    LockHeldError,
    atomic_symlink,
    atomic_write_text,
    exclusive_lock,
    fsync_dir,
    fsync_tree,
    sha256_file,
)

SMOKE_TEST_UNDO_REASON = "rollback: smoke test failed"
"""Prefix of the `activations.jsonl` reason when an activation was undone because the new
bundle failed its smoke test. Written by older versions, which tested after the switch."""

SMOKE_TEST_REJECT_REASON = "rejected: smoke test failed"
"""Prefix of the `activations.jsonl` reason when `activate` refused a bundle because it
failed its smoke test; the row names it in `rejected` and the request in `request`."""


class BundleError(RuntimeError):
    """A bundle is incomplete, corrupt or inconsistent. It must not be activated."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class Bundle:
    """A verified bundle on disk and its parsed parts."""

    root: Path
    directory: Path
    manifest: mf.Manifest
    sam3: mf.Sam3Ref
    policy: PoolPolicy
    classes: mf.ClassTable

    @property
    def bundle_id(self) -> str:
        return self.manifest.bundle_id

    @property
    def classifier_path(self) -> Path:
        return self.directory / mf.CLASSIFIER

    @property
    def evidence_path(self) -> Path:
        return self.directory / mf.EVIDENCE

    @property
    def sam3_path(self) -> Path:
        return self.root / self.sam3.checkpoint

    def metrics(self) -> dict[str, Any]:
        path = self.directory / mf.METRICS
        if not path.exists():
            return {}
        try:
            data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data


class Registry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.bundles = self.root / "bundles"
        self.active_link = self.root / "active"
        self.factory_file = self.root / "factory"
        self.log_file = self.root / "activations.jsonl"
        self.lock_file = self.root / ".lock"
        self._hashes: dict[tuple[str, int, int, int], str] = {}
        """File hashes by (path, inode, size, mtime). Bundles are immutable once installed,
        so a listing need not re-read 400 MB per bundle; `deep=True` always re-hashes."""

    def _hash(self, path: Path, *, fresh: bool) -> str:
        stat = path.stat()
        key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if not fresh and key in self._hashes:
            return self._hashes[key]
        digest = sha256_file(path)
        self._hashes[key] = digest
        return digest

    def ids(self) -> list[str]:
        """All bundle ids, oldest install first."""
        if not self.bundles.is_dir():
            return []
        names = [
            p.name for p in self.bundles.iterdir() if p.is_dir() and not p.name.startswith(".")
        ]
        generations = {name: _stored_generation(self.bundles / name) for name in names}
        return sorted(names, key=lambda name: (generations.get(name) or 0, name))

    def generation(self, bundle_id: str) -> int | None:
        return _stored_generation(self.bundles / bundle_id)

    def active_id(self) -> str | None:
        if not self.active_link.is_symlink():
            return None
        return Path(str(self.active_link.readlink())).name

    def factory_id(self) -> str | None:
        try:
            text = self.factory_file.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        return text or None

    def open(self, bundle_id: str, *, deep: bool = False) -> Bundle:
        """Load and verify one bundle. `deep` also recomputes the weights hash (needs torch)."""
        directory = self.bundles / bundle_id
        if not directory.is_dir():
            raise BundleError(f"bundle {bundle_id} does not exist")
        try:
            manifest = mf.Manifest.model_validate_json(
                (directory / mf.MANIFEST).read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as error:
            raise BundleError(f"bundle {bundle_id}: unreadable manifest ({error})") from error
        if manifest.bundle_id != bundle_id:
            raise BundleError(f"bundle {bundle_id}: manifest names {manifest.bundle_id}")
        for name in mf.REQUIRED_FILES:
            if name not in manifest.files:
                raise BundleError(f"bundle {bundle_id}: {name} missing from the manifest")
        for name, expected in manifest.files.items():
            path = directory / name
            if not path.is_file():
                raise BundleError(f"bundle {bundle_id}: {name} is missing")
            actual = self._hash(path, fresh=deep)
            if actual != expected:
                raise BundleError(f"bundle {bundle_id}: {name} is corrupt ({actual} != {expected})")
        try:
            sam3 = mf.Sam3Ref.model_validate_json((directory / mf.SAM3_REF).read_text("utf-8"))
            policy = PoolPolicy.load(directory / mf.POOL_POLICY)
            classes = mf.ClassTable.model_validate_json((directory / mf.CLASSES).read_text("utf-8"))
        except (OSError, ValueError) as error:
            raise BundleError(f"bundle {bundle_id}: {error}") from error
        try:
            policy.require_coupled(manifest.state_dict_sha256)
        except CouplingError as error:
            raise BundleError(f"bundle {bundle_id}: {error}") from error
        if len(classes.class_ids) != manifest.num_classes:
            raise BundleError(
                f"bundle {bundle_id}: {len(classes.class_ids)} classes listed, "
                f"model has {manifest.num_classes}"
            )
        sam3_path = self.root / sam3.checkpoint
        if not sam3_path.is_file():
            raise BundleError(f"bundle {bundle_id}: SAM3 checkpoint {sam3.checkpoint} is missing")
        if deep:
            if sha256_file(sam3_path) != sam3.sha256:
                raise BundleError(f"bundle {bundle_id}: SAM3 checkpoint does not match its hash")
            _verify_weights(directory / mf.CLASSIFIER, manifest.state_dict_sha256, bundle_id)
        return Bundle(self.root, directory, manifest, sam3, policy, classes)

    def active(self, *, deep: bool = False) -> Bundle | None:
        bundle_id = self.active_id()
        return None if bundle_id is None else self.open(bundle_id, deep=deep)

    def list_bundles(self) -> list[mf.BundleInfo]:
        active, factory = self.active_id(), self.factory_id()
        out: list[mf.BundleInfo] = []
        for bundle_id in self.ids():
            try:
                bundle = self.open(bundle_id)
            except BundleError as error:
                out.append(
                    mf.BundleInfo(
                        bundle_id=bundle_id,
                        status="invalid",
                        generation=self.generation(bundle_id),
                        error=str(error),
                    )
                )
                continue
            status = "active" if bundle_id == active else _stored_status(bundle.directory)
            out.append(
                mf.BundleInfo(
                    bundle_id=bundle_id,
                    status=status,  # type: ignore[arg-type]
                    factory=bundle_id == factory,
                    generation=self.generation(bundle_id),
                    manifest=bundle.manifest,
                    metrics=bundle.metrics(),
                )
            )
        return out

    def history(self) -> list[dict[str, Any]]:
        if not self.log_file.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.log_file.read_text(encoding="utf-8").splitlines():
            with contextlib.suppress(ValueError):  # a torn last line after a power cut
                rows.append(json.loads(line))
        return rows

    def was_active(self, bundle_id: str) -> bool:
        """Whether `bundle_id` was ever active or rejected by its smoke test. Automatic
        activation skips such candidates."""
        if self.active_id() == bundle_id:
            return True
        if any(bundle_id in (row.get("activated"), row.get("rejected")) for row in self.history()):
            return True
        return _stored_status(self.bundles / bundle_id) == "retired"

    def install(self, staging: Path, *, status: str = "candidate") -> str:
        """Move a finished staging directory into `bundles/`. Verifies before and after."""
        manifest = mf.Manifest.model_validate_json((staging / mf.MANIFEST).read_text("utf-8"))
        bundle_id = manifest.bundle_id
        with exclusive_lock(self.lock_file):
            self.bundles.mkdir(parents=True, exist_ok=True)
            target = self.bundles / bundle_id
            if target.exists():
                raise BundleError(f"bundle {bundle_id} already installed")
            atomic_write_text(staging / ".status", status + "\n")
            atomic_write_text(staging / GENERATION, f"{self._next_generation()}\n")
            # Content first, then the name: a renamed but unwritten bundle would look
            # installed after a power cut and be empty.
            fsync_tree(staging)
            try:
                staging.rename(target)
            except OSError as error:
                # Another mount point, even of the same filesystem (e.g. two separate
                # bind mounts): rename(2)
                # gives EXDEV there, the same st_dev notwithstanding.
                if error.errno != errno.EXDEV:
                    raise
                tmp = self.bundles / f".incoming-{bundle_id}"
                shutil.rmtree(tmp, ignore_errors=True)
                shutil.copytree(staging, tmp)
                # Make the fresh copy durable before `bundles/<id>` exposes it. A power cut
                # before that leaves only `.incoming-<id>`, which `ids` ignores and the next
                # attempt or `discard_incoming` removes.
                fsync_tree(tmp)
                tmp.rename(target)
            # Make the new name itself durable.
            fsync_dir(self.bundles)
        try:
            self.open(bundle_id)
        except BundleError:
            self.set_status(bundle_id, "invalid")
            raise
        return bundle_id

    def _next_generation(self) -> int:
        """Caller holds the lock. Reads only."""
        if not self.bundles.is_dir():
            return 1
        stored = (_stored_generation(p) for p in self.bundles.iterdir() if p.is_dir())
        return max((g for g in stored if g is not None), default=0) + 1

    def set_status(self, bundle_id: str, status: str) -> None:
        atomic_write_text(self.bundles / bundle_id / ".status", status + "\n")

    def mark_factory(self, bundle_id: str) -> None:
        self.open(bundle_id)
        atomic_write_text(self.factory_file, bundle_id + "\n")

    def activate(
        self,
        bundle_id: str,
        *,
        reason: str = "",
        smoke_test: Callable[[Bundle], None] | None = None,
        deep: bool = True,
    ) -> str | None:
        """Switch `active` to `bundle_id` and return the previous id.

        With `smoke_test` the new bundle is exercised before the switch, so a failure or a
        crash during the test leaves `active` as it was. A failure is logged as rejected
        (the bundle then counts as tried, see `was_active`) and re-raised.
        """
        # Deep verification (re-hash everything, torch.load the weights) and the smoke test
        # run before the flock so a concurrent install from training does not wait for
        # them. Bundles are immutable after install; under the flock a shallow check suffices.
        bundle = self.open(bundle_id, deep=deep)
        if smoke_test is not None:
            try:
                smoke_test(bundle)
            except Exception as error:
                with exclusive_lock(self.lock_file):
                    self._log(
                        {
                            "at": _now(),
                            "activated": None,
                            "rejected": bundle_id,
                            "request": reason,
                            "reason": f"{SMOKE_TEST_REJECT_REASON}: {error}",
                        }
                    )
                raise BundleError(f"bundle {bundle_id} failed its smoke test: {error}") from error
        with exclusive_lock(self.lock_file):
            self.open(bundle_id)
            previous = self.active_id()
            atomic_symlink(Path("bundles") / bundle_id, self.active_link)
            self._log(
                {"at": _now(), "activated": bundle_id, "previous": previous, "reason": reason}
            )
            if previous and previous != bundle_id:
                with contextlib.suppress(FileNotFoundError):
                    self.set_status(previous, "retired")
            self.set_status(bundle_id, "active")
        return previous

    def rollback(
        self, *, smoke_test: Callable[[Bundle], None] | None = None, deep: bool = True
    ) -> str:
        """Re-activate the bundle that was active before the current one (`previous_id`)."""
        target = self.previous_id()
        if target is None:
            raise BundleError("no earlier bundle to roll back to")
        self.activate(target, reason="rollback", smoke_test=smoke_test, deep=deep)
        return target

    def previous_id(self) -> str | None:
        """The bundle active before the current one that still exists, or `None`.

        Taken from the activation log; without a matching row, the newest retired bundle.
        """
        current = self.active_id()
        if current is None:
            return None
        ids = self.ids()
        for row in reversed(self.history()):
            if row.get("activated") != current:
                continue
            if str(row.get("reason", "")).startswith(SMOKE_TEST_UNDO_REASON):
                continue
            previous = row.get("previous")
            if previous and previous != current and previous in ids:
                return str(previous)
        retired = [i for i in ids if i != current and _stored_status(self.bundles / i) == "retired"]
        return retired[-1] if retired else None

    def ensure_active(self) -> Bundle:
        """Boot repair: restore a missing or dangling `active` link from the activation log.

        An existing link is never switched, even if its bundle fails to open; the caller
        reports the error and a person decides in the GUI.
        """
        current_id = self.active_id()
        if current_id is not None and (self.bundles / current_id).is_dir():
            current = self.open(current_id)
            self._reconcile_statuses(current.bundle_id)
            return current
        # Newest first; an activation undone after a failed smoke test is skipped, and so is
        # a bundle whose latest smoke test failed (also as factory fallback).
        order: list[str] = []
        undone: set[str] = set()
        rejected: set[str] = set()
        seen: set[str] = set()
        for row in reversed(self.history()):
            activated = row.get("activated")
            if row.get("rejected") and str(row["rejected"]) not in seen:
                rejected.add(str(row["rejected"]))
            if str(row.get("reason", "")).startswith(SMOKE_TEST_UNDO_REASON):
                undone.add(str(row.get("previous")))
            elif activated and str(activated) in undone:
                undone.discard(str(activated))
                continue
            if activated:
                seen.add(str(activated))
                if str(activated) not in rejected:
                    order.append(str(activated))
        factory = self.factory_id()
        if factory and factory not in rejected:
            order.append(factory)
        for bundle_id in dict.fromkeys(order):
            if not (self.bundles / bundle_id).is_dir():
                continue
            with exclusive_lock(self.lock_file):
                if self.active_id() != current_id:
                    break  # someone else activated meanwhile: their choice wins
                atomic_symlink(Path("bundles") / bundle_id, self.active_link)
                what = "missing" if current_id is None else f"dangling ({current_id})"
                self._log(
                    {
                        "at": _now(),
                        "activated": bundle_id,
                        "previous": current_id,
                        "reason": f"boot repair: active link {what}",
                    }
                )
            break
        repaired = self.active_id()
        if repaired is None or not (self.bundles / repaired).is_dir():
            tried = list(dict.fromkeys(order))
            raise BundleError(f"no usable bundle under {self.root} (tried {tried or 'nothing'})")
        bundle = self.open(repaired)
        self._reconcile_statuses(bundle.bundle_id)
        return bundle

    def discard_incoming(self) -> list[str]:
        """Remove `.incoming-<id>` leftovers of interrupted installs, unless another install holds the lock."""
        if not self.bundles.is_dir():
            return []
        try:
            with exclusive_lock(self.lock_file, blocking=False):
                leftovers = [p for p in self.bundles.iterdir() if p.name.startswith(".incoming-")]
                for path in leftovers:
                    shutil.rmtree(path, ignore_errors=True)
                return [p.name for p in leftovers if not p.exists()]
        except LockHeldError:
            return []

    def _reconcile_statuses(self, active: str) -> None:
        """The link is the truth. A power cut between the link switch and the status files
        can leave the old bundle marked `active` too; it is retired here, at boot."""
        for bundle_id in self.ids():
            stored = _stored_status(self.bundles / bundle_id)
            fixed = (
                "active"
                if bundle_id == active and stored != "active"
                else "retired"
                if bundle_id != active and stored == "active"
                else None
            )
            if fixed is not None:
                with contextlib.suppress(OSError):  # read-only registry: the link still rules
                    self.set_status(bundle_id, fixed)

    def prune(self, keep: int, *, keep_candidates: int | None = None) -> list[str]:
        """Delete the oldest retired bundles beyond `keep`, and old never-activated candidates.

        The active and the factory bundle are never deleted.
        """
        protected = {self.active_id(), self.factory_id()}

        def with_status(status: str) -> list[str]:
            return [
                i
                for i in self.ids()
                if i not in protected and _stored_status(self.bundles / i) == status
            ]

        order = {bundle_id: n for n, bundle_id in enumerate(self.ids())}
        doomed: list[str] = []
        retired = with_status("retired")  # oldest install first, as `ids`
        doomed += retired[: max(0, len(retired) - keep)]
        if keep_candidates is not None:
            candidates = with_status("candidate") + with_status("invalid")
            candidates.sort(key=order.__getitem__)
            doomed += candidates[: max(0, len(candidates) - keep_candidates)]
        removed = []
        with exclusive_lock(self.lock_file):
            for bundle_id in doomed:
                if bundle_id in {self.active_id(), self.factory_id()}:
                    continue
                shutil.rmtree(self.bundles / bundle_id, ignore_errors=True)
                removed.append(bundle_id)
        return removed

    def _log(self, row: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


GENERATION = ".generation"


def _stored_generation(directory: Path) -> int | None:
    try:
        return int((directory / GENERATION).read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _stored_status(directory: Path) -> str:
    try:
        text = (directory / ".status").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "candidate"
    return text if text in {"active", "candidate", "retired", "invalid"} else "candidate"


def _verify_weights(classifier: Path, expected: str, bundle_id: str) -> None:
    import torch

    from enaible2_core.artifacts.checkpoint_hash import state_dict_sha256

    blob = torch.load(classifier, map_location="cpu", weights_only=False)
    actual = state_dict_sha256(blob["state_dict"])
    if actual != expected:
        raise BundleError(f"bundle {bundle_id}: weights hash {actual[:12]}… != {expected[:12]}…")
    prototypes = blob.get("prototypes")
    if isinstance(prototypes, dict) and prototypes.get("state_dict_sha256") not in (None, actual):
        raise BundleError(f"bundle {bundle_id}: prototypes belong to other weights")
