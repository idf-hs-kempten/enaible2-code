"""COCO compressed run-length encoding in numpy, without pycocotools.

Run lengths are column-major, alternating background and foreground, each written as a
variable-length integer (5 bits per character, `0x20` continuation, `0x10` sign, offset 48).
From the fourth run on, a length is stored as the difference to the run two places earlier.
See `rleFrString` and `rleToString` in pycocotools' `maskApi.c`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Mask = npt.NDArray[np.uint8]

_PAYLOAD = 0x1F
_CONTINUE = 0x20
_SIGN = 0x10
_SHIFT = 48
_DELTA_FROM = 3
"""Runs 0, 1 and 2 are absolute; from index 3 on they are deltas."""


def decode_counts(counts: str) -> list[int]:
    """Variable-length integers back to run lengths."""
    runs: list[int] = []
    position = 0
    while position < len(counts):
        value = 0
        group = 0
        while True:
            character = ord(counts[position]) - _SHIFT
            value |= (character & _PAYLOAD) << (5 * group)
            position += 1
            group += 1
            if not character & _CONTINUE:
                if character & _SIGN:
                    value |= -1 << (5 * group)
                break
        if len(runs) >= _DELTA_FROM:
            value += runs[-2]
        runs.append(value)
    return runs


def encode_counts(runs: list[int]) -> str:
    """Run lengths to the printable form. Inverse of `decode_counts`."""
    out: list[str] = []
    for index, run in enumerate(runs):
        value = run - runs[index - 2] if index >= _DELTA_FROM else run
        while True:
            character = value & _PAYLOAD
            value >>= 5
            more = value != -1 if character & _SIGN else value != 0
            if more:
                character |= _CONTINUE
            out.append(chr(character + _SHIFT))
            if not more:
                break
    return "".join(out)


def decode(counts: str, size: tuple[int, int]) -> Mask:
    """Decode to an `(height, width)` array of 0 and 1. Raises if the runs do not match the size."""
    height, width = size
    runs = decode_counts(counts)
    total = sum(runs)
    if total != height * width:
        raise ValueError(f"runs cover {total} pixels, but the mask declares {height * width}")

    flat = np.zeros(height * width, dtype=np.uint8)
    position = 0
    value = 0
    for run in runs:
        if run < 0:
            raise ValueError(f"negative run length {run} after delta decoding")
        if value:
            flat[position : position + run] = 1
        position += run
        value ^= 1
    # Column-major: COCO walks the mask down each column, not across each row.
    return flat.reshape((width, height)).transpose()


def encode(mask: Mask) -> str:
    """Encode an `(height, width)` array of 0/1 (or any non-zero) back to `counts`."""
    flat = (mask.transpose().reshape(-1) > 0).astype(np.uint8)
    if flat.size == 0:
        return ""
    # Run boundaries are exactly the positions where the value changes.
    changes = np.flatnonzero(np.diff(flat)) + 1
    edges = np.concatenate(([0], changes, [flat.size]))
    runs = np.diff(edges).tolist()
    if flat[0] == 1:
        # The sequence must start with a background run, even an empty one.
        runs = [0, *runs]
    return encode_counts(runs)


def area(counts: str) -> int:
    """Foreground pixel count, without materialising the mask."""
    return sum(run for index, run in enumerate(decode_counts(counts)) if index % 2)
