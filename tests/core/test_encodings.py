"""Round-trip and property tests for the L1 card encodings."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from gnn_cards.core.encodings import (
    from_bitmask,
    from_counts,
    from_multi_hot,
    from_one_hot,
    to_bitmask,
    to_counts,
    to_multi_hot,
    to_one_hot,
)

_IDS = st.lists(st.integers(min_value=0, max_value=63), max_size=64)
_SMALL_IDS = st.lists(st.integers(min_value=0, max_value=15), max_size=16)


def test_bitmask_round_trip() -> None:
    hand = [0, 12, 51]
    assert from_bitmask(to_bitmask(hand, 52)) == (0, 12, 51)
    assert from_bitmask(to_bitmask([], 52)) == ()
    assert from_bitmask(to_bitmask([7, 7], 52)) == (7,)
    with pytest.raises(ValueError):
        to_bitmask([64], 65)


def test_counts_round_trip() -> None:
    assert from_counts(to_counts([0, 0, 51], 52)) == (0, 0, 51)
    assert from_counts(to_counts([], 52)) == ()
    with pytest.raises(ValueError):
        from_counts(np.array([-1], dtype=np.int8))
    with pytest.raises(ValueError):
        to_counts([52], 52)


def test_one_hot_round_trip() -> None:
    vector = to_one_hot(51, 52)
    assert vector.dtype == np.float64
    assert from_one_hot(vector) == 51
    with pytest.raises(ValueError):
        from_one_hot(np.zeros(5, dtype=np.float64))
    with pytest.raises(ValueError):
        from_one_hot(np.array([1.0, 2.0], dtype=np.float64))


def test_multi_hot_round_trip() -> None:
    assert from_multi_hot(to_multi_hot([3, 1, 3], 8)) == (1, 3)
    assert from_multi_hot(to_multi_hot([], 8)) == ()
    with pytest.raises(ValueError):
        from_multi_hot(np.array([0.5], dtype=np.float64))


@given(_IDS)
def test_bitmask_property(card_ids: list[int]) -> None:
    expected = tuple(sorted(set(card_ids)))
    assert from_bitmask(to_bitmask(card_ids, 64)) == expected


@given(_SMALL_IDS)
def test_counts_property(card_ids: list[int]) -> None:
    expected = tuple(sorted(card_ids))
    assert from_counts(to_counts(card_ids, 16)) == expected
    counts = to_counts(card_ids, 16)
    for card_id, count in enumerate(counts):
        assert int(count) == card_ids.count(card_id)


@given(st.integers(min_value=0, max_value=31))
def test_one_hot_property(card_id: int) -> None:
    assert from_one_hot(to_one_hot(card_id, 32)) == card_id


@given(_SMALL_IDS)
def test_multi_hot_property(card_ids: list[int]) -> None:
    expected = tuple(sorted(set(card_ids)))
    assert from_multi_hot(to_multi_hot(card_ids, 16)) == expected
