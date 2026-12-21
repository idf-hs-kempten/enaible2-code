"""Assemble and check a bundle in a staging directory; `Registry.install` moves it into place."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from enaible2_core.bag.policy import CouplingError, EvidenceSet, PoolPolicy
from enaible2_core.bundle import manifest as mf
from enaible2_core.bundle.io import atomic_write_text, sha256_file


def core_version() -> str:
    try:
        return metadata.version("enaible2-core")
    except metadata.PackageNotFoundError:
        return "unknown"


def build_bundle(
    staging_root: str | Path,
    *,
    classifier: str | Path,
    state_dict_sha256: str,
    arch: str,
    class_table: mf.ClassTable,
    sam3: mf.Sam3Ref,
    policy: PoolPolicy,
    evidence: str | Path,
    metrics: Mapping[str, Any] | None = None,
    base_bundle: str | None = None,
    job_id: str | None = None,
    new_classes: tuple[int, ...] = (),
    capture_sets: Mapping[int, str] | None = None,
    label: str = "",
    code_commits: Mapping[str, str] | None = None,
    created_at: str | None = None,
    link_classifier: bool = False,
) -> Path:
    """Write `<staging_root>/<bundle_id>/` and return it.

    `state_dict_sha256` is passed in to keep this module free of torch.
    """
    created = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        policy.require_coupled(state_dict_sha256)
    except CouplingError as error:
        raise ValueError(str(error)) from error
    loaded = EvidenceSet.load(evidence)
    if loaded.state_dict_sha256 != state_dict_sha256:
        raise ValueError("the evidence was computed with other weights than the classifier")
    if abs(loaded.temperature - policy.temperature) > 1e-9:
        raise ValueError(
            f"evidence temperature {loaded.temperature} != policy temperature {policy.temperature}"
        )
    if loaded.sampling != policy.sampling:
        raise ValueError("evidence and policy were drawn with different sampling parameters")

    bundle_id = mf.bundle_id_for(created, state_dict_sha256)
    directory = Path(staging_root) / bundle_id
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)

    target = directory / mf.CLASSIFIER
    if link_classifier:
        try:
            target.hardlink_to(Path(classifier))
        except OSError:
            shutil.copy2(classifier, target)
    else:
        shutil.copy2(classifier, target)
    shutil.copy2(evidence, directory / mf.EVIDENCE)
    atomic_write_text(directory / mf.SAM3_REF, sam3.model_dump_json(indent=2) + "\n")
    policy.save(directory / mf.POOL_POLICY)
    atomic_write_text(directory / mf.CLASSES, class_table.model_dump_json(indent=2) + "\n")
    atomic_write_text(
        directory / mf.METRICS, json.dumps(dict(metrics or {}), indent=2, ensure_ascii=False) + "\n"
    )

    files = {
        name: sha256_file(directory / name)
        for name in (
            mf.CLASSIFIER,
            mf.EVIDENCE,
            mf.SAM3_REF,
            mf.POOL_POLICY,
            mf.CLASSES,
            mf.METRICS,
        )
    }
    manifest = mf.StrictManifest(
        bundle_id=bundle_id,
        created_at=created,
        state_dict_sha256=state_dict_sha256,
        arch=arch,
        num_classes=len(class_table.class_ids),
        files=files,
        core_version=core_version(),
        code_commits=dict(code_commits or {}),
        base_bundle=base_bundle,
        job_id=job_id,
        new_classes=new_classes,
        capture_sets=dict(capture_sets or {}),
        label=label,
    )
    atomic_write_text(directory / mf.MANIFEST, manifest.model_dump_json(indent=2) + "\n")
    return directory
