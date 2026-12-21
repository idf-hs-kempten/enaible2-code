"""Canonical filenames for model artifacts, and the check that a name matches its contents.

Grammar: `{arch}-{role}-{dataset}[-{input_mode}][-{superclass}][-{variant}][-proto]{ext}`.
Parsing anchors on the role token because `arch` can span several hyphenated tokens;
`input_mode=aabb` writes no token.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from enaible2_core.contracts.enums import Superclass

logger = logging.getLogger(__name__)

ROLES = (
    "classifier",
    "metric-arcface",
    "metric-supcon",
    "detector",
    "store",
    "head",
)
"""Closed vocabulary. Widening it changes what every parser downstream accepts, so it
belongs in a review and not in a caller's keyword argument."""

DATASETS = ("aabb",)
"""The crop geometry a model was trained on. Only one exists; the slot is explicit so
that further geometries can be added without changing the grammar."""

INPUT_MODES = ("aabb", "masked", "rgbm", "obb")
DEFAULT_INPUT_MODE = "aabb"

SUPERCLASS_TOKENS = {superclass: superclass.value for superclass in Superclass}
"""Filename token per superclass."""

SUPERCLASSES = tuple(SUPERCLASS_TOKENS.values())

_VARIANT = re.compile(r"^[a-z0-9]+$")
# Longest role first, so "metric-arcface" matches before a bare "metric" could.
_ROLES_BY_LENGTH = tuple(sorted(ROLES, key=lambda role: -len(role.split("-"))))


def _superclass_token(value: Superclass | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, Superclass):
        return SUPERCLASS_TOKENS[value]
    if value in SUPERCLASSES:
        return value
    raise ValueError(f"unknown superclass {value!r}, expected one of {SUPERCLASSES}")


def artifact_name(
    *,
    arch: str,
    role: str,
    dataset: str = "aabb",
    input_mode: str = DEFAULT_INPUT_MODE,
    superclass: Superclass | str | None = None,
    variant: str | None = None,
    proto: bool = False,
    ext: str = ".pt",
) -> str:
    """Build the canonical filename. Unknown vocabulary raises."""
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}, expected one of {ROLES}")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {DATASETS}")
    if input_mode not in INPUT_MODES:
        raise ValueError(f"unknown input_mode {input_mode!r}, expected one of {INPUT_MODES}")
    if variant and not _VARIANT.match(variant):
        raise ValueError(f"invalid variant {variant!r}, expected a slug matching [a-z0-9]+")

    token = _superclass_token(superclass)
    parts = [arch.replace("_", "-"), role, dataset]
    if input_mode != DEFAULT_INPUT_MODE:
        parts.append(input_mode)
    parts += [part for part in (token, variant) if part]
    if proto:
        parts.append("proto")
    return "-".join(parts) + ext


def parse_artifact_name(name: str) -> dict[str, Any]:
    """Inverse of `artifact_name`. Raises for anything outside the grammar."""
    tokens = Path(name).stem.split("-")

    for role in _ROLES_BY_LENGTH:
        role_tokens = role.split("-")
        width = len(role_tokens)
        # Start at 1: the arch is mandatory, so a role at position 0 means no arch.
        for index in range(1, len(tokens) - width + 1):
            if tokens[index : index + width] != role_tokens:
                continue
            tail = tokens[index + width :]
            if not tail or tail[0] not in DATASETS:
                continue

            rest = tail[1:]
            if rest and rest[0] in INPUT_MODES and rest[0] != DEFAULT_INPUT_MODE:
                input_mode, rest = rest[0], rest[1:]
            else:
                input_mode = DEFAULT_INPUT_MODE
            proto = bool(rest) and rest[-1] == "proto"
            if proto:
                rest = rest[:-1]
            superclass = rest[0] if rest and rest[0] in SUPERCLASSES else None
            variant_tokens = rest[1:] if superclass else rest
            return {
                "arch": "-".join(tokens[:index]),
                "role": role,
                "dataset": tail[0],
                "input_mode": input_mode,
                "superclass": superclass,
                "variant": "-".join(variant_tokens) or None,
                "proto": proto,
            }

    raise ValueError(
        f"{name!r} does not match the artifact grammar "
        "'{arch}-{role}-{dataset}[-{input_mode}][-{superclass}][-{variant}][-proto]'"
    )


def verify(path: str | Path, blob: dict[str, Any], *, strict: bool) -> None:
    """Check that a checkpoint's filename agrees with the architecture inside it.

    `strict=True` raises, `strict=False` warns. Names outside the convention are not checked.
    """
    filename = Path(path).name
    blob_arch = str(blob.get("arch", "")).replace("_", "-")

    try:
        parsed = parse_artifact_name(filename)
    except ValueError:
        logger.info(
            "artifact name %r is outside the naming convention (blob arch=%s); not checked",
            filename,
            blob_arch or "<missing>",
        )
        return

    if not blob_arch:
        logger.warning("%s carries no 'arch' key; cannot verify its name", filename)
        return

    if parsed["arch"] != blob_arch:
        suggested = artifact_name(
            arch=blob_arch,
            role=parsed["role"],
            dataset=parsed["dataset"],
            input_mode=parsed["input_mode"],
            superclass=parsed["superclass"],
            variant=parsed["variant"],
            proto=parsed["proto"],
            ext=Path(filename).suffix,
        )
        message = (
            f"artifact name lies: {filename} claims arch={parsed['arch']!r} but the blob "
            f"contains arch={blob_arch!r}. Rename it to {suggested!r} or re-save it."
        )
        if strict:
            raise ValueError(message)
        logger.warning(message)
