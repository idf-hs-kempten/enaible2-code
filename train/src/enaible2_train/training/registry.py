"""Build the torchvision classifier a `ModelSpec` describes.

ImageNet weights are downloaded by torchvision on first use. With `ENAIBLE_OFFLINE=1`
missing weights fail the build with the path to put them in.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import torch
from enaible2_core.modelspec import ModelSpec

HEAD_ATTRIBUTES = ("classifier", "fc", "head", "heads")

OFFLINE_ENV = "ENAIBLE_OFFLINE"


class HeadNotFoundError(ValueError):
    """No linear classifier under any known name."""


def offline() -> bool:
    return os.environ.get(OFFLINE_ENV, "").strip().lower() in ("1", "true", "yes")


def cached_weights_path(arch: str, weights_tag: str) -> Path:
    """Where torchvision looks for the weights `arch`/`weights_tag`."""
    from torchvision.models import get_model_weights

    try:
        enum = get_model_weights(arch)[weights_tag]
    except (KeyError, ValueError) as error:
        raise ValueError(f"torchvision has no weights {arch}/{weights_tag}") from error
    return Path(torch.hub.get_dir()) / "checkpoints" / str(enum.url).rsplit("/", 1)[-1]


def require_cached_weights(arch: str, weights_tag: str) -> Path:
    path = cached_weights_path(arch, weights_tag)
    if not path.is_file():
        raise FileNotFoundError(
            f"{OFFLINE_ENV}=1 and the pretrained weights {arch}/{weights_tag} are missing at "
            f"{path}. Download them once (e.g. on a machine with network access) and place "
            "the file there, or unset the variable to let torchvision download them"
        )
    return path


def build(spec: ModelSpec, *, pretrained: bool = True) -> torch.nn.Module:
    """Construct the model. `pretrained=False` skips the start weights (they get overwritten)."""
    if spec.source != "torchvision":
        raise ValueError(f"source={spec.source!r} is not supported; only torchvision is")
    if spec.fusion != "none":
        raise ValueError(f"fusion={spec.fusion!r} is not supported")
    if spec.head.kind.produces_embeddings:
        raise ValueError(f"head={spec.head.kind.value} is not supported; only softmax is")

    from torchvision import models

    factory = getattr(models, spec.arch, None)
    if factory is None:
        raise ValueError(f"torchvision has no architecture {spec.arch!r}")

    weights = spec.weights_tag if spec.init == "pretrained" and pretrained else None
    if weights is not None and offline():
        require_cached_weights(spec.arch, weights)
    kwargs = {}
    if spec.stochastic_depth_prob is not None:
        if not spec.arch.startswith("convnext"):
            raise ValueError(f"stochastic_depth_prob is set, but {spec.arch!r} is not a ConvNeXt")
        kwargs["stochastic_depth_prob"] = spec.stochastic_depth_prob
    model = cast("torch.nn.Module", factory(weights=weights, **kwargs))
    _replace_head(model, spec.num_classes)
    if spec.input_mode.channels != 3:
        _widen_first_conv(model, spec.input_mode.channels)
    return model


def head_attribute(model: torch.nn.Module) -> str:
    """Dotted name of the head module (`classifier`, `fc`, `head` or `heads`)."""
    for attribute in HEAD_ATTRIBUTES:
        head = getattr(model, attribute, None)
        if isinstance(head, torch.nn.Linear):
            return attribute
        if isinstance(head, torch.nn.Sequential) and any(
            isinstance(layer, torch.nn.Linear) for layer in head
        ):
            return attribute
    raise HeadNotFoundError(
        f"no linear classifier under {HEAD_ATTRIBUTES} on a {type(model).__name__}"
    )


def _replace_head(model: torch.nn.Module, num_classes: int) -> None:
    """Resize the last linear layer of the head to `num_classes` outputs."""
    attribute = head_attribute(model)
    head = getattr(model, attribute)
    if isinstance(head, torch.nn.Linear):
        setattr(model, attribute, torch.nn.Linear(head.in_features, num_classes))
        return
    for index in range(len(head) - 1, -1, -1):
        layer = head[index]
        if isinstance(layer, torch.nn.Linear):
            head[index] = torch.nn.Linear(layer.in_features, num_classes)
            return


def _widen_first_conv(model: torch.nn.Module, channels: int) -> None:
    """Add input channels for `rgbm`; the new one starts as the mean of the RGB weights."""
    for module in model.modules():
        if isinstance(module, torch.nn.Conv2d):
            if module.in_channels == channels:
                return
            weight = module.weight.data
            extra = weight.mean(dim=1, keepdim=True).repeat(1, channels - weight.shape[1], 1, 1)
            module.weight = torch.nn.Parameter(torch.cat([weight, extra], dim=1))
            module.in_channels = channels
            return
    raise ValueError("no convolution found to widen")
