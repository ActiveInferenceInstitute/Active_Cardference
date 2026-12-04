"""L1 card encodings with bijective round-trips.

Round-trips are exact on the relevant domain: a bitmask is a *set* of card-type
ids (duplicate ids collapse to one bit), the count vector is a *multiset*
(``from_counts(to_counts(ids, n))`` returns the same ids sorted ascending), and
one-hot and multi-hot vectors are set-valued float vectors. Handoff §5.2.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def _validate_n(n_cards: int, maximum: int | None = None) -> None:
    if isinstance(n_cards, bool) or not isinstance(n_cards, int) or n_cards <= 0:
        raise ValueError("n_cards must be a positive int")
    if maximum is not None and n_cards > maximum:
        raise ValueError(f"this encoding supports at most {maximum} card types, got {n_cards}")


def _validate_ids(card_ids: Sequence[int], n_cards: int) -> list[int]:
    ids: list[int] = []
    for card_id in card_ids:
        if isinstance(card_id, bool) or not isinstance(card_id, (int, np.integer)):
            raise ValueError(f"card id {card_id!r} is not an int")
        value = int(card_id)
        if not 0 <= value < n_cards:
            raise ValueError(f"card id {value} is outside [0, {n_cards})")
        ids.append(value)
    return ids


def to_bitmask(card_ids: Sequence[int], n_cards: int) -> npt.NDArray[np.uint64]:
    """Encode card-type ids as a ``uint64`` bitmask (``n_cards <= 64``)."""
    _validate_n(n_cards, maximum=64)
    mask = np.uint64(0)
    for card_id in sorted(set(_validate_ids(card_ids, n_cards))):
        mask |= np.uint64(1) << np.uint64(card_id)
    return np.array(mask, dtype=np.uint64)


def from_bitmask(mask: npt.NDArray[np.uint64]) -> tuple[int, ...]:
    """Decode a ``uint64`` bitmask into sorted card-type ids."""
    array = np.asarray(mask)
    if array.size != 1:
        raise ValueError("a bitmask is one uint64 value")
    value = int(array.reshape(-1)[0])
    if value < 0:
        raise ValueError("a bitmask must be non-negative")
    return tuple(bit for bit in range(64) if (value >> bit) & 1)


def to_counts(card_ids: Sequence[int], n_cards: int) -> npt.NDArray[np.int8]:
    """Encode card-type ids as an ``int8`` count vector."""
    _validate_n(n_cards, maximum=127)
    counts = np.zeros(n_cards, dtype=np.int8)
    for card_id in _validate_ids(card_ids, n_cards):
        if counts[card_id] == 127:
            raise ValueError("count vector overflow: an int8 count reached 127")
        counts[card_id] += 1
    return counts


def from_counts(counts: npt.NDArray[np.int8]) -> tuple[int, ...]:
    """Decode an ``int8`` count vector into sorted card-type ids."""
    array = np.asarray(counts)
    if array.ndim != 1:
        raise ValueError("a count vector must be 1-D")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("a count vector must have an integer dtype")
    if np.any(array < 0):
        raise ValueError("a count vector must be non-negative")
    ids: list[int] = []
    for card_id, count in enumerate(array):
        ids.extend([card_id] * int(count))
    return tuple(ids)


def to_one_hot(card_id: int, n_cards: int) -> npt.NDArray[np.float64]:
    """Encode one card-type id as a one-hot vector."""
    _validate_n(n_cards)
    _validate_ids([card_id], n_cards)
    vector = np.zeros(n_cards, dtype=np.float64)
    vector[card_id] = 1.0
    return vector


def from_one_hot(vector: npt.NDArray[np.float64]) -> int:
    """Decode a one-hot vector into one card-type id."""
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("a one-hot vector must be 1-D")
    ones = np.flatnonzero(array == 1.0)
    zeros = np.flatnonzero(array != 0.0)
    if len(ones) != 1 or len(zeros) != 1:
        raise ValueError("a one-hot vector has exactly one 1.0 and no other non-zero value")
    return int(ones[0])


def to_multi_hot(card_ids: Sequence[int], n_cards: int) -> npt.NDArray[np.float64]:
    """Encode card-type ids as a multi-hot vector (duplicates collapse)."""
    _validate_n(n_cards)
    vector = np.zeros(n_cards, dtype=np.float64)
    for card_id in sorted(set(_validate_ids(card_ids, n_cards))):
        vector[card_id] = 1.0
    return vector


def from_multi_hot(vector: npt.NDArray[np.float64]) -> tuple[int, ...]:
    """Decode a multi-hot vector into sorted card-type ids."""
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("a multi-hot vector must be 1-D")
    if np.any((array != 0.0) & (array != 1.0)):
        raise ValueError("a multi-hot vector may only contain 0.0 and 1.0")
    return tuple(int(index) for index in np.flatnonzero(array == 1.0))
