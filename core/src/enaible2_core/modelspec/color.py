"""Grayscale input stage in front of the classifier, shared by training and inference.

Works on the normalised tensor (BT.601 luma replicated to three channels). Needs torch, so it
is not re-exported from `enaible2_core.modelspec`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch

from enaible2_core.contracts.instances import PreprocSpec

LUMA = (0.299, 0.587, 0.114)
"""ITU-R BT.601, the same weights as `cv2.COLOR_RGB2GRAY` and PIL's `convert("L")`."""


class GrayscaleInput(torch.nn.Module):
    """Normalised RGB(+mask) in, normalised gray on three channels out; the mask passes through."""

    def __init__(self, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        self.register_buffer(
            "mean", torch.tensor(mean[:3], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(std[:3], dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "luma", torch.tensor(LUMA, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        mean = cast(torch.Tensor, self.mean).to(batch.dtype)
        std = cast(torch.Tensor, self.std).to(batch.dtype)
        rgb = batch[:, :3] * std + mean
        luma = (rgb * cast(torch.Tensor, self.luma).to(batch.dtype)).sum(dim=1, keepdim=True)
        gray = (luma - mean) / std
        if batch.shape[1] == 3:
            return gray
        return torch.cat([gray, batch[:, 3:]], dim=1)


def input_stage(preprocessing: PreprocSpec) -> GrayscaleInput | None:
    """The stage to put in front of the network, or `None` for RGB."""
    if preprocessing.color == "rgb":
        return None
    return GrayscaleInput(preprocessing.mean, preprocessing.std)


def wrap_for_color(model: torch.nn.Module, preprocessing: PreprocSpec) -> torch.nn.Module:
    """`model` with the colour stage in front; for RGB the model itself."""
    stage = input_stage(preprocessing)
    if stage is None:
        return model
    return torch.nn.Sequential(stage, model)
