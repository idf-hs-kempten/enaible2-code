"""Start a run from an existing classifier blob instead of ImageNet (anchor training).

Columns are `data.class_ids`. Known classes take the blob's head row, new classes start
fresh, dropped classes disappear. Everything outside the head is copied unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _plain(tensor: Any) -> Any:
    """The value without autograd history."""
    detach = getattr(tensor, "detach", None)
    return detach() if callable(detach) else tensor


def rows_by_class_id(base_ids: Sequence[int], class_ids: Sequence[int]) -> list[int | None]:
    """Per column of `class_ids`, the row of the same class in `base_ids`, else `None`."""
    where = {int(c): i for i, c in enumerate(base_ids)}
    return [where.get(int(c)) for c in class_ids]


def remap_head(
    base: Mapping[str, Any],
    target: Mapping[str, Any],
    *,
    head_prefix: str,
    base_classes: int,
    rows: Sequence[int | None],
) -> dict[str, Any]:
    """The base weights with the head rearranged: column `i` is base row `rows[i]`; columns
    without a row keep the values of `target`.
    """
    if not head_prefix:
        raise ValueError("remap_head needs the head prefix")
    prefix = head_prefix if head_prefix.endswith(".") else head_prefix + "."
    taken = [r for r in rows if r is not None]
    if not taken:
        raise ValueError("no column comes from the base model; that would be a fresh training")
    if len(set(taken)) != len(taken) or not all(0 <= r < base_classes for r in taken):
        raise ValueError(f"row mapping {list(rows)} does not fit {base_classes} base classes")
    stray = set(base) - set(target)
    if stray:
        raise ValueError(
            f"the base blob carries {len(stray)} unknown keys, e.g. {sorted(stray)[:2]}"
        )

    merged: dict[str, Any] = {}
    remapped: list[str] = []
    for name, fresh in target.items():
        if name not in base:
            raise ValueError(f"{name} is missing in the base blob: a different architecture")
        source = _plain(base[name])
        fresh = _plain(fresh)
        if not name.startswith(prefix):
            if tuple(source.shape) != tuple(fresh.shape):
                raise ValueError(
                    f"{name} has shape {tuple(source.shape)} instead of {tuple(fresh.shape)} "
                    f"outside the head ({head_prefix!r})"
                )
            merged[name] = source
            continue
        if int(source.shape[0]) != base_classes or tuple(source.shape[1:]) != tuple(
            fresh.shape[1:]
        ):
            # A head parameter without a class axis stays as it is.
            if tuple(source.shape) != tuple(fresh.shape):
                raise ValueError(
                    f"{name}: base {tuple(source.shape)}, new {tuple(fresh.shape)}, no class axis"
                )
            merged[name] = source
            continue
        if int(fresh.shape[0]) != len(rows):
            raise ValueError(f"{name}: {int(fresh.shape[0])} outputs, the mapping has {len(rows)}")
        mapped = fresh.clone()
        for column, row in enumerate(rows):
            if row is not None:
                mapped[column] = source[row]
        merged[name] = mapped
        remapped.append(name)
    if not remapped:
        raise ValueError(f"no parameter under {head_prefix!r} has a class axis")
    return merged


def load_anchor_weights(model: Any, blob_path: str | Path, *, class_ids: Sequence[int]) -> int:
    """Initialise `model` from a blob. Returns its class count."""
    from enaible2_core.modelspec import blob

    spec, state = blob.load(Path(blob_path), strict_name=False)
    if spec.preprocessing.color != model.config.model.input_color:
        raise ValueError(
            f"{Path(blob_path).name} is a {spec.preprocessing.color} model, this run uses "
            f"input_color={model.config.model.input_color}"
        )
    if spec.arch != model.spec.arch or spec.input_mode != model.spec.input_mode:
        raise ValueError(
            f"the blob is {spec.arch}/{spec.input_mode.value}, this run "
            f"{model.spec.arch}/{model.spec.input_mode.value}"
        )
    if tuple(class_ids) == tuple(spec.class_ids):
        model.model.load_state_dict(dict(state), strict=True)
        return int(spec.num_classes)
    merged = remap_head(
        state,
        model.model.state_dict(),
        head_prefix=model.head_prefix,
        base_classes=spec.num_classes,
        rows=rows_by_class_id(spec.class_ids, class_ids),
    )
    model.model.load_state_dict(merged, strict=True)
    return int(spec.num_classes)
