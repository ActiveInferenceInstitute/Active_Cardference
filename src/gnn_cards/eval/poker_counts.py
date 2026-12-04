"""Exact hand-class counts by rank-pattern decomposition (handoff §11.1, §11.2).

The classical five- and seven-card class frequencies are usually obtained by
visiting every hand.  Both instead fall out of one decomposition:

* Enumerate the *rank patterns* of a hand: how many of its cards carry each of
  the thirteen ranks.  A pattern holding ``m`` cards of a rank has ``C(4, m)``
  suit assignments, because one rank never repeats a suit.
* A pattern loses its flush assignments to the flush classes.  A suit covers a
  set of ranks when every covered rank contributes one card of that suit
  (``C(3, m - 1)`` choices) and every other rank stays off it (``C(3, m)``
  choices); the covered set must hold five or more ranks.  A covered set that
  contains five consecutive ranks makes the flush a straight flush.  At most
  one suit can cover five of seven cards, so the four suits' assignments are
  disjoint and the count is exact.
* What remains is classified by rank multiplicities alone -- quads, full
  house, straight, trips, two pair, pair, high card -- with the straight test
  ahead of trips and the pairs.

Every count is an integer product; nothing in this module samples.  The
seven-card sweep takes about a second, so its tests are not marked slow.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from itertools import combinations, combinations_with_replacement
from typing import Final

from gnn_cards.eval.card_ids import N_RANKS, N_SUITS
from gnn_cards.eval.evaluators import HAND_CLASS_NAMES

FIVE_CARDS: Final[int] = 5
SEVEN_CARDS: Final[int] = 7
N_CARD_TYPES: Final[int] = N_RANKS * N_SUITS
"""Card types in the French 52 deck: 52."""

_STRAIGHT_RANKS: Final[tuple[tuple[int, ...], ...]] = (
    *(tuple(range(low, low + FIVE_CARDS)) for low in range(N_RANKS - FIVE_CARDS + 1)),
    (0, 1, 2, 3, 12),
)
"""The ten five-card straights, as rank indices; the last is the wheel."""

_STRAIGHT_MASKS: Final[tuple[int, ...]] = tuple(
    sum(1 << rank for rank in straight) for straight in _STRAIGHT_RANKS
)

_SUIT_CHOICES: Final[tuple[int, ...]] = tuple(
    math.comb(N_SUITS, multiplicity) for multiplicity in range(N_SUITS + 1)
)
_COVERED_CHOICES: Final[tuple[int, ...]] = tuple(
    math.comb(N_SUITS - 1, multiplicity - 1) if multiplicity else 0
    for multiplicity in range(N_SUITS + 1)
)
_OFF_SUIT_CHOICES: Final[tuple[int, ...]] = tuple(
    math.comb(N_SUITS - 1, multiplicity) for multiplicity in range(N_SUITS + 1)
)


def rank_mask(counts: Sequence[int]) -> int:
    """Return the bit mask of ranks a pattern covers (bit ``r`` set for rank ``r``)."""
    mask = 0
    for rank, multiplicity in enumerate(counts):
        if multiplicity:
            mask |= 1 << rank
    return mask


def contains_straight(mask: int) -> bool:
    """Return whether ``mask`` holds five consecutive ranks (the wheel counts)."""
    return any(mask & straight == straight for straight in _STRAIGHT_MASKS)


def iter_rank_patterns(n_cards: int) -> Iterator[tuple[int, ...]]:
    """Yield every reachable rank pattern of exactly ``n_cards`` cards once.

    A pattern is a 13-tuple whose ``rank`` entry is how many cards of that rank
    the hand holds.  Patterns come from the non-decreasing rank multisets of
    :func:`itertools.combinations_with_replacement`, and a pattern that would
    hold more than four cards of one rank is skipped: the deck has four.
    """
    if n_cards <= 0:
        raise ValueError(f"n_cards must be positive, got {n_cards}")
    for ranks in combinations_with_replacement(range(N_RANKS), n_cards):
        counts = [0] * N_RANKS
        for rank in ranks:
            counts[rank] += 1
        if max(counts) > N_SUITS:
            continue
        yield tuple(counts)


def suit_assignments(counts: Sequence[int]) -> int:
    """Return how many suit assignments a rank pattern has, flush or not."""
    total = 1
    for multiplicity in counts:
        total *= _SUIT_CHOICES[multiplicity]
    return total


def class_without_flush(counts: Sequence[int]) -> str:
    """Return the class a pattern reaches when no suit covers five cards."""
    multiplicities = [multiplicity for multiplicity in counts if multiplicity]
    quads = any(multiplicity == N_SUITS for multiplicity in multiplicities)
    trips = sum(1 for multiplicity in multiplicities if multiplicity == 3)
    pairs = sum(1 for multiplicity in multiplicities if multiplicity == 2)
    if quads:
        return "four_of_a_kind"
    if trips >= 2 or (trips == 1 and pairs >= 1):
        return "full_house"
    if contains_straight(rank_mask(counts)):
        return "straight"
    if trips == 1:
        return "three_of_a_kind"
    if pairs >= 2:
        return "two_pair"
    if pairs == 1:
        return "one_pair"
    return "high_card"


def flush_assignments(counts: Sequence[int]) -> tuple[int, int]:
    """Return ``(flush, straight_flush)`` suit assignments over the four suits.

    ``flush`` counts assignments whose best hand is a flush but not a straight
    flush.  Together with ``straight_flush`` it covers exactly the assignments
    in which one suit holds five or more cards, and nothing else.
    """
    covered_ranks = [rank for rank, multiplicity in enumerate(counts) if multiplicity]
    flush = 0
    straight_flush = 0
    for size in range(FIVE_CARDS, len(covered_ranks) + 1):
        for covered in combinations(covered_ranks, size):
            covered_set = set(covered)
            ways = 1
            for rank in covered_ranks:
                multiplicity = counts[rank]
                if rank in covered_set:
                    ways *= _COVERED_CHOICES[multiplicity]
                else:
                    ways *= _OFF_SUIT_CHOICES[multiplicity]
            if contains_straight(sum(1 << rank for rank in covered)):
                straight_flush += ways
            else:
                flush += ways
    return N_SUITS * flush, N_SUITS * straight_flush


def hand_class(hand: Sequence[int]) -> str:
    """Return one concrete hand's class by the decomposition's own rules.

    :func:`hand_class_counts` is these rules applied to every hand at once.
    Class only: no tie-breakers, and no substitute for
    :func:`gnn_cards.eval.evaluators.evaluate_seven` when hand strength
    matters.  At most one suit can hold five of the hand's cards, so the flush
    is decided by that suit's ranks alone.
    """
    if len(hand) < FIVE_CARDS:
        raise ValueError(f"a hand class needs at least five cards, got {len(hand)}")
    if len(set(hand)) != len(hand):
        raise ValueError("duplicate card id in hand")
    counts = [0] * N_RANKS
    suit_counts = [0] * N_SUITS
    for card_id in hand:
        if not 0 <= card_id < N_CARD_TYPES:
            raise ValueError(f"card id out of range: {card_id}")
        counts[card_id // N_SUITS] += 1
        suit_counts[card_id % N_SUITS] += 1
    covering = [suit for suit, count in enumerate(suit_counts) if count >= FIVE_CARDS]
    if covering:
        assert len(covering) == 1, "two suits cannot cover five cards of one hand"
        mask = 0
        for card_id in hand:
            if card_id % N_SUITS == covering[0]:
                mask |= 1 << (card_id // N_SUITS)
        return "straight_flush" if contains_straight(mask) else "flush"
    return class_without_flush(counts)


def hand_class_counts(n_cards: int) -> dict[str, int]:
    """Return exact class counts over every ``n_cards``-card type set.

    The total is :math:`\\binom{52}{n}` for the deck's 52 card types.  Counts
    are keyed by :data:`gnn_cards.eval.evaluators.HAND_CLASS_NAMES`.
    """
    counts = dict.fromkeys(HAND_CLASS_NAMES, 0)
    for pattern in iter_rank_patterns(n_cards):
        flush, straight_flush = flush_assignments(pattern)
        counts["straight_flush"] += straight_flush
        counts["flush"] += flush
        counts[class_without_flush(pattern)] += suit_assignments(pattern) - (
            flush + straight_flush
        )
    total = math.comb(N_CARD_TYPES, n_cards) if n_cards <= N_CARD_TYPES else 0
    if sum(counts.values()) != total:  # pragma: no cover - defensive invariant
        raise AssertionError(f"{n_cards}-card class counts do not sum to C(52, {n_cards})")
    return counts


def five_card_class_counts() -> dict[str, int]:
    """Return the exact five-card class counts of handoff §11.1."""
    return hand_class_counts(FIVE_CARDS)


def seven_card_class_counts() -> dict[str, int]:
    """Return the exact seven-card (best five of seven) class counts of §11.2."""
    return hand_class_counts(SEVEN_CARDS)


STARTING_COMBOS_BY_CLASS: Final[dict[str, int]] = {
    "pair": math.comb(N_SUITS, 2),
    "suited": N_SUITS,
    "offsuit": (N_SUITS - 1) * N_SUITS,
}
"""Combos behind one strategic starting hand: a pair, suited, offsuit."""

N_STARTING_COMBOS: Final[int] = math.comb(N_CARD_TYPES, 2)
"""Two-card starting hands: 1,326."""

N_STARTING_CLASSES: Final[int] = N_RANKS + 2 * math.comb(N_RANKS, 2)
"""Strategic classes: 13 pairs + 78 suited + 78 offsuit = 169."""


def starting_hand_totals() -> dict[str, int]:
    """Return the two-card starting-hand totals behind §11.2's 1,326 / 169."""
    pairs = N_RANKS * STARTING_COMBOS_BY_CLASS["pair"]
    suited = math.comb(N_RANKS, 2) * STARTING_COMBOS_BY_CLASS["suited"]
    offsuit = math.comb(N_RANKS, 2) * STARTING_COMBOS_BY_CLASS["offsuit"]
    totals = {
        "classes": N_STARTING_CLASSES,
        "pair": pairs,
        "suited": suited,
        "offsuit": offsuit,
        "combos": pairs + suited + offsuit,
    }
    if totals["combos"] != N_STARTING_COMBOS:  # pragma: no cover - defensive invariant
        raise AssertionError("starting-hand classes do not cover C(52, 2)")
    return totals


__all__ = [
    "FIVE_CARDS",
    "N_CARD_TYPES",
    "N_STARTING_CLASSES",
    "N_STARTING_COMBOS",
    "SEVEN_CARDS",
    "STARTING_COMBOS_BY_CLASS",
    "class_without_flush",
    "contains_straight",
    "five_card_class_counts",
    "flush_assignments",
    "hand_class",
    "hand_class_counts",
    "iter_rank_patterns",
    "rank_mask",
    "seven_card_class_counts",
    "starting_hand_totals",
    "suit_assignments",
]
