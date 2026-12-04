"""Five- and seven-card poker hand evaluators.

Hand classes follow the classical five-card table (handoff §11.1).  A *hand key*
is a lexicographically comparable tuple whose first element is the hand-class
rank; two keys of the same class carry class-specific tie-breakers.  The key is
the total order used by equity calculations; ``evaluate_five`` returns only the
class rank, as the published API requires.

Card ids are the repository's rank-major French 52 ids; use
:mod:`gnn_cards.eval.card_ids` for symbolic ``(rank, suit)`` translation.  The
evaluator never assumes anything about suits beyond equality.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from itertools import combinations
from numbers import Integral
from typing import Final

import numpy as np
import numpy.typing as npt

from gnn_cards.eval.card_ids import (
    N_FRENCH52,
    N_RANKS,
    N_SUITS,
    french52_rank_index,
    french52_suit_index,
)

HAND_CLASS_NAMES: Final[tuple[str, ...]] = (
    "high_card",
    "one_pair",
    "two_pair",
    "three_of_a_kind",
    "straight",
    "flush",
    "full_house",
    "four_of_a_kind",
    "straight_flush",
)
"""Class names from weakest (index 0) to strongest (index 8)."""

HAND_CLASS_RANK: Final[dict[str, int]] = {
    name: index for index, name in enumerate(HAND_CLASS_NAMES)
}

N_HAND_CLASSES: Final[int] = len(HAND_CLASS_NAMES)

_WHEEL_MASK: Final[int] = (1 << (N_RANKS - 1)) | 0b1111
_WHEEL_HIGH: Final[int] = 3
"""The A-5 wheel is ranked as a five-high straight (rank index 3)."""


def _validate_cards(card_ids: Sequence[int], *, expected: int) -> None:
    if len(card_ids) != expected:
        raise ValueError(f"expected {expected} card ids, got {len(card_ids)}")
    seen: set[int] = set()
    for card_id in card_ids:
        if isinstance(card_id, bool) or not isinstance(card_id, Integral):
            raise ValueError(f"french52 card id must be an integer: {card_id!r}")
        if not 0 <= card_id < N_FRENCH52:
            raise ValueError(f"french52 card id out of range: {card_id}")
        if card_id in seen:
            raise ValueError(f"duplicate card id in hand: {card_id}")
        seen.add(card_id)


def _straight_high(mask: int) -> int | None:
    """Return the highest straight in a rank mask, including the wheel."""
    starts = mask & (mask >> 1) & (mask >> 2) & (mask >> 3) & (mask >> 4)
    if starts:
        return starts.bit_length() + 3
    if mask & _WHEEL_MASK == _WHEEL_MASK:
        return _WHEEL_HIGH
    return None


def five_card_key(card_ids: Sequence[int]) -> tuple[int, ...]:
    """Return the total-order key for exactly five French 52 card ids.

    The first element is the hand-class rank in ``HAND_CLASS_NAMES``; later
    elements break ties within the class.  A larger key is a stronger hand.
    """
    _validate_cards(card_ids, expected=5)
    rank_indices = [french52_rank_index(card_id) for card_id in card_ids]
    suit_indices = [french52_suit_index(card_id) for card_id in card_ids]

    counts = [0] * N_RANKS
    for rank in rank_indices:
        counts[rank] += 1

    flush = len(set(suit_indices)) == 1
    straight_high = _straight_high(sum(1 << rank for rank, count in enumerate(counts) if count))
    ordered = sorted(range(N_RANKS), key=lambda rank: (counts[rank], rank), reverse=True)
    pattern = tuple(counts[rank] for rank in ordered[:5])

    if flush and straight_high is not None:
        return (HAND_CLASS_RANK["straight_flush"], straight_high)
    if pattern[0] == 4:
        return (HAND_CLASS_RANK["four_of_a_kind"], ordered[0], ordered[1])
    if pattern[0] == 3 and pattern[1] == 2:
        return (HAND_CLASS_RANK["full_house"], ordered[0], ordered[1])
    if flush:
        return (HAND_CLASS_RANK["flush"], *sorted(rank_indices, reverse=True))
    if straight_high is not None:
        return (HAND_CLASS_RANK["straight"], straight_high)
    if pattern[0] == 3:
        kickers = tuple(rank for rank in ordered if counts[rank] == 1)
        return (HAND_CLASS_RANK["three_of_a_kind"], ordered[0], *kickers)
    if pattern[0] == 2 and pattern[1] == 2:
        pairs = sorted((rank for rank in ordered if counts[rank] == 2), reverse=True)
        kicker = next(rank for rank in ordered if counts[rank] == 1)
        return (HAND_CLASS_RANK["two_pair"], pairs[0], pairs[1], kicker)
    if pattern[0] == 2:
        kickers = tuple(rank for rank in ordered if counts[rank] == 1)
        return (HAND_CLASS_RANK["one_pair"], ordered[0], *kickers)
    return (HAND_CLASS_RANK["high_card"], *sorted(rank_indices, reverse=True))


def evaluate_five(card_ids: Sequence[int]) -> int:
    """Return the hand-class rank for five card-type ids.

    The returned value indexes :data:`HAND_CLASS_NAMES`; use
    :func:`five_card_key` when tie-breakers matter.
    """
    return five_card_key(card_ids)[0]


def seven_card_key(card_ids: Sequence[int]) -> tuple[int, ...]:
    """Return the strongest five-card key contained in seven card ids."""
    _validate_cards(card_ids, expected=7)
    rank_counts = [0] * N_RANKS
    suit_masks = [0] * N_SUITS
    for card_id in card_ids:
        rank, suit = divmod(int(card_id), N_SUITS)
        rank_counts[rank] += 1
        suit_masks[suit] |= 1 << rank

    for mask in suit_masks:
        if mask.bit_count() >= 5:
            straight = _straight_high(mask)
            if straight is not None:
                return (HAND_CLASS_RANK["straight_flush"], straight)
            # With five distinct ranks in this suit and only two other cards,
            # neither quads nor a full house can beat the flush.
            ranks = [rank for rank in range(N_RANKS - 1, -1, -1) if mask & (1 << rank)]
            return (HAND_CLASS_RANK["flush"], *ranks[:5])

    rank_mask = 0
    ranks = []
    by_count: list[list[int]] = [[] for _ in range(N_SUITS + 1)]
    for rank in range(N_RANKS - 1, -1, -1):
        count = rank_counts[rank]
        if count:
            ranks.append(rank)
            by_count[count].append(rank)
            rank_mask |= 1 << rank
    singles, pairs, trips, quads = by_count[1:]
    if quads:
        kicker = next(rank for rank in ranks if rank != quads[0])
        return (HAND_CLASS_RANK["four_of_a_kind"], quads[0], kicker)
    if trips and (pairs or len(trips) > 1):
        pair = max(pairs + trips[1:])
        return (HAND_CLASS_RANK["full_house"], trips[0], pair)
    straight = _straight_high(rank_mask)
    if straight is not None:
        return (HAND_CLASS_RANK["straight"], straight)
    if trips:
        return (HAND_CLASS_RANK["three_of_a_kind"], trips[0], *singles[:2])
    if len(pairs) >= 2:
        high_pair, low_pair = pairs[:2]
        kicker = next(rank for rank in ranks if rank not in (high_pair, low_pair))
        return (HAND_CLASS_RANK["two_pair"], high_pair, low_pair, kicker)
    if pairs:
        return (HAND_CLASS_RANK["one_pair"], pairs[0], *singles[:3])
    return (HAND_CLASS_RANK["high_card"], *ranks[:5])


def evaluate_seven(card_ids: Sequence[int]) -> int:
    """Return the best five-card hand-class rank for seven card-type ids."""
    return seven_card_key(card_ids)[0]


def combinatorial_five_card_counts() -> dict[str, int]:
    """Return the exact five-card class counts by closed-form combinatorics.

    The total is :math:`\\binom{52}{5} = 2{,}598{,}960`.  These values are the
    "exact combinatorics" against which the full enumeration and Monte Carlo
    samples are checked (handoff §11.1).
    """
    choose = math.comb
    straight_flush = 10 * 4
    four_of_a_kind = 13 * choose(48, 1)
    full_house = 13 * choose(4, 3) * 12 * choose(4, 2)
    flush = 4 * choose(13, 5) - straight_flush
    straight = 10 * 4**5 - straight_flush
    three_of_a_kind = 13 * choose(4, 3) * choose(12, 2) * 4**2
    two_pair = choose(13, 2) * choose(4, 2) ** 2 * 44
    one_pair = 13 * choose(4, 2) * choose(12, 3) * 4**3
    total = choose(52, 5)
    high_card = total - (
        straight_flush
        + four_of_a_kind
        + full_house
        + flush
        + straight
        + three_of_a_kind
        + two_pair
        + one_pair
    )
    counts = {
        "straight_flush": straight_flush,
        "four_of_a_kind": four_of_a_kind,
        "full_house": full_house,
        "flush": flush,
        "straight": straight,
        "three_of_a_kind": three_of_a_kind,
        "two_pair": two_pair,
        "one_pair": one_pair,
        "high_card": high_card,
    }
    if sum(counts.values()) != total:  # pragma: no cover - defensive invariant
        raise AssertionError("five-card class counts do not sum to C(52,5)")
    return counts


def iter_five_card_hands() -> Iterator[tuple[int, ...]]:
    """Yield all :math:`\\binom{52}{5}` five-card type combinations in id order."""
    return combinations(range(N_FRENCH52), 5)


def enumerate_five_card_counts() -> dict[str, int]:
    """Return the five-card class counts by full enumeration.

    This visits all 2,598,960 hands.  It is the exact enumeration check required
    by handoff §11.1 and is intended for the ``golden``/``slow`` test tier.
    """
    counts = [0] * N_HAND_CLASSES
    rank_of = tuple(french52_rank_index(card_id) for card_id in range(N_FRENCH52))
    suit_of = tuple(french52_suit_index(card_id) for card_id in range(N_FRENCH52))
    for hand in iter_five_card_hands():
        ranks = [rank_of[card_id] for card_id in hand]
        # Inline the flush test: five ids with equal suit bits.
        flush = (
            suit_of[hand[0]]
            == suit_of[hand[1]]
            == suit_of[hand[2]]
            == suit_of[hand[3]]
            == suit_of[hand[4]]
        )
        rank_counts = [0] * N_RANKS
        for rank in ranks:
            rank_counts[rank] += 1
        straight_high = _straight_high(
            sum(1 << rank for rank, count in enumerate(rank_counts) if count)
        )
        ordered = sorted(range(N_RANKS), key=lambda r: (rank_counts[r], r), reverse=True)
        pattern = tuple(rank_counts[r] for r in ordered[:5])
        if flush and straight_high is not None:
            hand_class = HAND_CLASS_RANK["straight_flush"]
        elif pattern[0] == 4:
            hand_class = HAND_CLASS_RANK["four_of_a_kind"]
        elif pattern[0] == 3 and pattern[1] == 2:
            hand_class = HAND_CLASS_RANK["full_house"]
        elif flush:
            hand_class = HAND_CLASS_RANK["flush"]
        elif straight_high is not None:
            hand_class = HAND_CLASS_RANK["straight"]
        elif pattern[0] == 3:
            hand_class = HAND_CLASS_RANK["three_of_a_kind"]
        elif pattern[0] == 2 and pattern[1] == 2:
            hand_class = HAND_CLASS_RANK["two_pair"]
        elif pattern[0] == 2:
            hand_class = HAND_CLASS_RANK["one_pair"]
        else:
            hand_class = HAND_CLASS_RANK["high_card"]
        counts[hand_class] += 1
    return {
        name: counts[rank] for rank, name in enumerate(HAND_CLASS_NAMES)
    }


def _sample_hands(
    rng: np.random.Generator, n_deals: int, batch_size: int
) -> Iterator[npt.NDArray[np.int64]]:
    """Yield batches of five distinct card ids sampled uniformly without replacement."""
    if n_deals <= 0:
        raise ValueError("n_deals must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    remaining = n_deals
    while remaining > 0:
        size = min(batch_size, remaining)
        # Random keys then a partial sort: an exchangeable, unbiased selection
        # of five distinct card types per deal.
        keys = rng.random((size, N_FRENCH52))
        top = np.argpartition(keys, 5, axis=1)[:, :5]
        yield np.sort(top, axis=1)
        remaining -= size


def monte_carlo_five_card_counts(
    n_deals: int,
    rng: np.random.Generator,
    *,
    batch_size: int = 20_000,
) -> dict[str, int]:
    """Count five-card classes over ``n_deals`` uniformly sampled hands.

    Args:
        n_deals: Number of five-card hands to sample.  Bounded sample counts are
            the caller's responsibility; the default test tier uses a small run
            and the full-scale run is opt-in.
        rng: A NumPy generator from the repository RNG service.  The caller owns
            seeding and common-random-number discipline.
        batch_size: Hands generated per batch.  Bounds peak memory.

    Returns:
        Class-name to observed-count mapping, summing to ``n_deals``.
    """
    counts = [0] * N_HAND_CLASSES
    for batch in _sample_hands(rng, n_deals, batch_size):
        for hand in batch.tolist():
            counts[five_card_key(hand)[0]] += 1
    return {name: counts[rank] for rank, name in enumerate(HAND_CLASS_NAMES)}


__all__ = [
    "HAND_CLASS_NAMES",
    "HAND_CLASS_RANK",
    "N_HAND_CLASSES",
    "combinatorial_five_card_counts",
    "enumerate_five_card_counts",
    "evaluate_five",
    "evaluate_seven",
    "five_card_key",
    "iter_five_card_hands",
    "monte_carlo_five_card_counts",
    "seven_card_key",
]
