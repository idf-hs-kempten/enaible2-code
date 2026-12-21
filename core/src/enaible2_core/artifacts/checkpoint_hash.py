"""A deterministic hash of a set of weights: key names, dtypes, shapes and raw tensor bytes.

Pickle output is not used because it varies with protocol, torch version and device.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def state_dict_sha256(state_dict: dict[str, Any]) -> str:
    """Hash of the weights, stable across machines and torch versions."""
    import torch

    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        if not torch.is_tensor(value):
            # Non-tensor entries (step counters, class lists) still belong to the
            # identity; a checkpoint differing only in them is a different checkpoint.
            digest.update(b"\x00")
            digest.update(key.encode("utf-8"))
            digest.update(b"\x00")
            digest.update(repr(value).encode("utf-8"))
            digest.update(b"\n")
            continue

        tensor = value.detach().to("cpu")
        # numpy has no bfloat16; the bit pattern is what is being hashed, so viewing
        # it as int16 is exact rather than a conversion.
        array = (
            tensor.view(torch.int16).numpy() if tensor.dtype is torch.bfloat16 else tensor.numpy()
        )
        array = np.ascontiguousarray(array)
        digest.update(key.encode("utf-8"))
        digest.update(b"|")
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(b"|")
        digest.update(",".join(str(dimension) for dimension in tensor.shape).encode("utf-8"))
        digest.update(b"|")
        digest.update(array.tobytes())
        digest.update(b"\n")
    return digest.hexdigest()
