"""Turn a trainable policy into the parameters it selects on a given architecture."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from enaible2_core.modelspec.spec import TrainableSpec

if TYPE_CHECKING:  # torch is an optional extra
    import torch

_BLOCK_INDEX = re.compile(r"\.(\d+)\.")


@dataclass(frozen=True)
class TrainableResult:
    """What a policy resolved to on one concrete model."""

    trainable_params: int
    total_params: int
    trainable_names: tuple[str, ...]
    """Parameter names, not module names: a module can be partly frozen."""

    @property
    def fraction(self) -> float:
        return self.trainable_params / self.total_params if self.total_params else 0.0

    def summary(self) -> str:
        """The line that goes into a run log."""
        return (
            f"{self.trainable_params:,} / {self.total_params:,} "
            f"({self.fraction:.1%}) in {len(self.trainable_names)} tensors"
        )


def _normalisation_parameters(model: torch.nn.Module, names: list[str]) -> set[str]:
    """Parameters of every normalisation layer, found by module type rather than name."""
    from torch import nn

    kinds = (nn.modules.batchnorm._BatchNorm, nn.GroupNorm, nn.LayerNorm, nn.LocalResponseNorm)
    prefixes = [
        module_name
        for module_name, module in model.named_modules()
        if isinstance(module, kinds) and module_name
    ]
    return {name for name in names if any(name.startswith(f"{p}.") for p in prefixes)}


def _blocks(names: list[str]) -> list[str]:
    """Top-level prefixes that carry a numeric block index, in order."""
    seen: dict[str, None] = {}
    for name in names:
        match = _BLOCK_INDEX.search(name)
        if match:
            seen.setdefault(name[: match.end() - 1], None)
    return list(seen)


def resolve(
    model: torch.nn.Module, spec: TrainableSpec, *, head_prefix: str = ""
) -> TrainableResult:
    """Select parameters according to `spec` and report what was selected. `head_prefix` names the head."""
    named = [(name, parameter) for name, parameter in model.named_parameters()]
    total = sum(parameter.numel() for _, parameter in named)
    names = [name for name, _ in named]

    if spec.policy == "all":
        selected = set(names)
    elif spec.policy == "head_only":
        if not head_prefix:
            raise ValueError("policy=head_only needs head_prefix; guessing it freezes the head")
        selected = {name for name in names if name.startswith(head_prefix)}
        if not selected:
            raise ValueError(f"head_prefix {head_prefix!r} matches no parameter")
    elif spec.policy == "bn_only":
        selected = _normalisation_parameters(model, names)
        if not selected:
            raise ValueError("policy=bn_only matched no normalisation parameter")
    elif spec.policy == "pattern":
        selected = {
            name
            for name in names
            if any(fnmatch.fnmatch(name, pattern) for pattern in spec.patterns)
        }
        if not selected:
            raise ValueError(f"none of the patterns {spec.patterns} matched a parameter")
    else:  # last_n_blocks
        blocks = _blocks(names)
        if not blocks:
            raise ValueError("no numbered blocks found; use policy=pattern for this architecture")
        keep = blocks[-(spec.n or 0) :]
        selected = {name for name in names if any(name.startswith(block) for block in keep)}
        if head_prefix:
            selected |= {name for name in names if name.startswith(head_prefix)}

    for name, parameter in named:
        parameter.requires_grad_(name in selected)

    trainable = sum(parameter.numel() for name, parameter in named if name in selected)
    return TrainableResult(
        trainable_params=trainable,
        total_params=total,
        trainable_names=tuple(name for name in names if name in selected),
    )
