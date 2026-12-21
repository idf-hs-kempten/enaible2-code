from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from enaible2_core.geometry import rle


def _mask(rows: list[str]) -> np.ndarray:
    return np.array([[1 if c == "#" else 0 for c in row] for row in rows], dtype=np.uint8)


def test_counts_are_column_major() -> None:
    mask = _mask(["#.", "##"])
    # Down the first column: 1,1, then down the second: 0,1.
    assert rle.decode_counts(rle.encode(mask)) == [0, 2, 1, 1]


@given(
    height=st.integers(min_value=1, max_value=24),
    width=st.integers(min_value=1, max_value=24),
    seed=st.integers(min_value=0, max_value=2**16),
)
@settings(max_examples=60, deadline=None)
def test_round_trip_over_random_masks(height: int, width: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    mask = rng.integers(0, 2, size=(height, width), dtype=np.uint8)
    restored = rle.decode(rle.encode(mask), (height, width))
    assert np.array_equal(restored, mask)


@given(runs=st.lists(st.integers(min_value=0, max_value=10**6), min_size=1, max_size=40))
def test_counts_survive_their_own_encoding(runs: list[int]) -> None:
    assert rle.decode_counts(rle.encode_counts(runs)) == runs


def test_empty_and_full_masks() -> None:
    empty = np.zeros((5, 7), dtype=np.uint8)
    full = np.ones((5, 7), dtype=np.uint8)
    assert np.array_equal(rle.decode(rle.encode(empty), (5, 7)), empty)
    assert np.array_equal(rle.decode(rle.encode(full), (5, 7)), full)
    assert rle.area(rle.encode(empty)) == 0
    assert rle.area(rle.encode(full)) == 35


def test_area_matches_the_decoded_mask_without_decoding_it() -> None:
    mask = _mask(["#.#", ".##", "..#"])
    assert rle.area(rle.encode(mask)) == int(mask.sum()) == 5


def test_runs_that_do_not_add_up_raise() -> None:
    counts = rle.encode_counts([3, 4])
    with pytest.raises(ValueError, match="runs cover 7 pixels"):
        rle.decode(counts, (5, 5))


def test_a_mask_starting_with_foreground_gets_a_leading_zero_run() -> None:
    mask = _mask(["##", "##"])
    assert rle.decode_counts(rle.encode(mask))[0] == 0
