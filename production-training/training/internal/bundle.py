"""Stage 8: build the candidate bundle and install it in the registry without activating it.

Idempotent: a bundle of this job with the same weights is reused.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from enaible2_core.bag.policy import PoolPolicy
from enaible2_core.bundle import BundleError, ClassEntry, ClassTable, Registry, build_bundle
from enaible2_core.bundle.io import atomic_write_text
from enaible2_core.bundle.manifest import Sam3Ref
from training import captures
from training.commands import find_blob
from training.settings import Settings
from training.spec import JobSpec, Layout, Sam3Spec, read_json


def blob_identity(blob: Path, *, fake: bool) -> tuple[str, tuple[int, ...] | None, str | None]:
    """(state_dict_sha256, class_ids, arch) of the blob."""
    if fake:
        meta = read_json(blob.with_suffix(".meta.json"))
        ids = meta.get("class_ids")
        return (
            str(meta["state_dict_sha256"]),
            tuple(int(i) for i in ids) if isinstance(ids, list) else None,
            str(meta.get("arch")) if meta.get("arch") else None,
        )
    import torch

    from enaible2_core.artifacts.checkpoint_hash import state_dict_sha256

    payload = torch.load(blob, map_location="cpu", weights_only=False)
    spec = payload.get("spec") or {}
    ids = spec.get("class_ids")
    return (
        state_dict_sha256(payload["state_dict"]),
        tuple(int(i) for i in ids) if ids else None,
        str(payload.get("arch") or spec.get("arch") or "") or None,
    )


def label_for(spec: JobSpec) -> str:
    """For example "+ class 7 (100-001), ↻ class 3"."""
    parts = []
    for entry in spec.new_classes:
        text = f"{'↻' if spec.mode(entry.class_id) == 'reteach' else '+'} class {entry.class_id}"
        if entry.part_number:
            text += f" ({entry.part_number})"
        parts.append(text)
    return ", ".join(parts)


def existing_for(registry: Registry, job_id: str, digest: str) -> str | None:
    for bundle_id in registry.ids():
        try:
            bundle = registry.open(bundle_id)
        except BundleError:
            continue
        if bundle.manifest.job_id == job_id and bundle.manifest.state_dict_sha256 == digest:
            return bundle_id
    return None


def sam3_reference(spec: JobSpec, layout: Layout, registry: Registry) -> Sam3Ref:
    """The base bundle's SAM3 reference, or the configured checkpoint placed in the registry."""
    if spec.base is not None:
        return registry.open(spec.base.bundle_id).sam3
    sam3 = (
        Sam3Spec.model_validate_json(layout.sam3_file.read_text(encoding="utf-8"))
        if layout.sam3_file.is_file()
        else spec.sam3
    )
    if sam3 is None and spec.fake:
        stub = registry.root / "sam3" / "fake-sam3.pt"
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_bytes(b"fake sam3")
        sam3 = Sam3Spec(
            checkpoint=str(stub),
            operating_point={name: {"conf": 0.5, "nms": 0.5} for name in ("screw", "washer", "nut")},
        )
    if sam3 is None:
        raise ValueError("no SAM3 checkpoint in the job")
    sam3 = sam3.completed()
    source = Path(sam3.checkpoint)
    digest = sam3.sha256
    if not digest:
        from enaible2_core.bundle.io import sha256_file

        digest = sha256_file(source)
    relative = sam3.registry_path or f"sam3/{digest.removeprefix('sha256:')[:16]}{source.suffix or '.pt'}"
    target = registry.root / relative
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f".{target.name}.tmp")
        staging.unlink(missing_ok=True)
        try:
            os.link(source, staging)
        except OSError:
            shutil.copyfile(source, staging)
        staging.replace(target)
    return Sam3Ref(
        checkpoint=relative,
        sha256=digest,
        tag=sam3.tag or source.stem,
        operating_point=sam3.operating_point,  # type: ignore[arg-type]
        resolution=sam3.resolution,
    )


def build_candidate(
    spec: JobSpec, layout: Layout, registry: Registry, settings: Settings | None = None
) -> str:
    run = layout.model_run(spec)
    blob = find_blob(run)
    if blob is None:
        raise FileNotFoundError(f"no blob under {run}")
    digest, class_ids, arch = blob_identity(blob, fake=spec.fake)
    existing = existing_for(registry, spec.job_id, digest)
    if existing is not None:
        print(f"candidate {existing} is already in the registry, reused", flush=True)
        return existing
    policy = PoolPolicy.load(layout.pool_dir / "pool_policy.json")
    ids = class_ids or spec.class_order
    missing = [c for c in spec.new_class_ids if c not in ids]
    if missing:
        raise ValueError(f"the blob does not know the job's classes {missing}; wrong run?")
    names = {entry.class_id: entry for entry in (spec.base.classes if spec.base else ())}
    names |= {entry.class_id: entry for entry in spec.new_classes}
    table = ClassTable(class_ids=tuple(ids), classes=tuple(names.get(i, ClassEntry(class_id=i)) for i in ids))
    settings = settings or Settings.current()
    staging = layout.stage_dir("bundle") / "staging"
    shutil.rmtree(staging, ignore_errors=True)
    directory = build_bundle(
        staging,
        classifier=blob,
        state_dict_sha256=digest,
        arch=arch
        or (spec.anchor.arch if spec.anchor else "")
        or (spec.base.arch if spec.base else "")
        or "convnext_base",
        class_table=table,
        sam3=sam3_reference(spec, layout, registry),
        policy=policy,
        evidence=layout.pool_dir / "evidence-synth.npz",
        metrics=read_json(layout.metrics_file),
        base_bundle=spec.base.bundle_id if spec.base else None,
        job_id=spec.job_id,
        new_classes=spec.new_class_ids,
        capture_sets=(
            captures.fingerprints(layout.captures_dir, spec.new_class_ids)
            if layout.captures_dir.is_dir()
            else {}
        ),
        label=label_for(spec),
        code_commits=code_commits(spec, settings),
    )
    bundle_id = registry.install(directory, status="candidate")
    shutil.rmtree(staging, ignore_errors=True)
    print(f"candidate {bundle_id} installed", flush=True)
    return bundle_id


def code_commits(spec: JobSpec, settings: Settings) -> dict[str, str]:
    def known(*values: str) -> str:
        return next((v for v in values if v and v != "unknown"), "unknown")

    return {
        "train": known(spec.code_commit, settings.code_commit),
        "production-training": known(spec.ptrain_commit, settings.ptrain_commit),
        "core": known(spec.core_commit, settings.core_commit),
    }


def run(spec: JobSpec, layout: Layout, settings: Settings) -> int:
    registry = Registry(settings.models_dir)
    try:
        bundle_id = build_candidate(spec, layout, registry, settings)
    except (FileNotFoundError, ValueError) as error:
        print(str(error), flush=True)
        return 1
    registry.open(bundle_id, deep=not spec.fake)
    atomic_write_text(
        layout.bundle_result,
        json.dumps({"bundle_id": bundle_id, "registry": str(registry.root)}, indent=2) + "\n",
    )
    return 0
