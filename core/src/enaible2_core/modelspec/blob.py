"""The checkpoint blob: weights plus the `ModelSpec` needed to rebuild them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from enaible2_core.artifacts import naming
from enaible2_core.modelspec.spec import ModelSpec

BLOB_VERSION = 2
"""Bumped when the blob layout changes. A loader that meets a newer version refuses
rather than guessing which keys moved."""


def blob(spec: ModelSpec, state_dict: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Assemble what goes on disk. `arch` is repeated at the top level for `artifacts.verify`."""
    return {
        "blob_version": BLOB_VERSION,
        "arch": spec.arch,
        "spec": spec.model_dump(mode="json"),
        "state_dict": state_dict,
        **extra,
    }


def canonical_name(
    spec: ModelSpec, *, role: str, variant: str | None = None, proto: bool = False
) -> str:
    """The filename this spec must be saved under."""
    return naming.artifact_name(
        arch=spec.arch,
        role=role,
        input_mode=spec.input_mode.value,
        variant=variant,
        proto=proto,
    )


def save(
    path: str | Path,
    spec: ModelSpec,
    state_dict: dict[str, Any],
    *,
    strict_name: bool = True,
    **extra: Any,
) -> Path:
    """Write the checkpoint; the filename must agree with the spec unless `strict_name=False`."""
    import torch

    target = Path(path)
    payload = blob(spec, state_dict, **extra)
    naming.verify(target, payload, strict=strict_name)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target)
    return target


def load(path: str | Path, *, strict_name: bool = True) -> tuple[ModelSpec, dict[str, Any]]:
    """Read a checkpoint back into spec and weights. Raises for newer layouts and, with `strict_name`, for misnamed files."""
    import torch

    target = Path(path)
    payload: dict[str, Any] = torch.load(target, map_location="cpu", weights_only=False)

    spec = spec_of(payload, name=target.name)
    naming.verify(target, payload, strict=strict_name)
    return spec, payload["state_dict"]


def spec_of(payload: dict[str, Any], *, name: str = "blob") -> ModelSpec:
    """The spec of a loaded payload. Every reader that holds the raw payload goes
    through here, so the layout check happens in one place."""
    version = int(payload.get("blob_version", 0))
    if version > BLOB_VERSION:
        raise ValueError(
            f"{name} was written with blob layout {version}; this core understands "
            f"{BLOB_VERSION}. Upgrade enaible2-core rather than guessing which keys moved."
        )
    if "spec" not in payload:
        raise ValueError(f"{name} carries no model spec and cannot be rebuilt")
    raw: dict[str, Any] = dict(payload["spec"])
    return ModelSpec.model_validate(raw)
