"""Contain the global TF32 switches SAM3 sets on import.

`isolated()` enables TF32 inside the block and restores the previous state and CUDA device
afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def isolated() -> Iterator[None]:
    """Save the TF32 flags and the current CUDA device, and restore them on exit."""
    import torch

    before = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    card = torch.cuda.current_device() if torch.cuda.is_available() else None
    if _tf32_capable():
        # Same condition SAM3 uses on import (compute capability 8.0+).
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before[0]
        torch.backends.cudnn.allow_tf32 = before[1]
        if card is not None:
            torch.cuda.set_device(card)


def _tf32_capable() -> bool:
    """Whether the GPU supports TF32 (Ampere and newer)."""
    import torch

    if not torch.cuda.is_available():
        return False
    return bool(torch.cuda.get_device_properties(0).major >= 8)
