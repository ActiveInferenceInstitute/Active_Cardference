"""Exact blackjack dealer distributions and basic-strategy house edge.

The dealer's final total depends only on the shoe composition and the hit/stand
rule, so an exact dynamic program over the remaining value-class counts gives
the distribution without any simulation.  Value classes collapse the ranks that
share a blackjack value: class ``0`` is ten/jack/queen/king, class ``1`` is the
ace, and classes ``2..9`` are the pip cards.

For a six-deck shoe the counts are ``(96, 24, 24, ..., 24)``: 96 ten-value
cards and 24 cards of every other class, 312 total.  The infinite-deck limit
uses class probabilities ``(4/13, 1/13, 1/13, ..., 1/13)``.

Totals are reported as ``17..21`` plus ``22`` for bust.  The upcard is a rank
index over ``[2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A]`` (0..12), matching the
French 52 rank domain.  See handoff §11.4.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Final

from gnn_cards.eval.card_ids import N_RANKS

BUST_TOTAL: Final[int] = 22
"""The bucket used for dealer totals above 21."""

TOTAL_BUCKETS: Final[tuple[int, ...]] = (17, 18, 19, 20, 21, BUST_TOTAL)
"""Dealer final-total keys, in order."""

DEFAULT_DECKS: Final[int] = 6

_RANK_TO_CLASS: Final[tuple[int, ...]] = (2, 3, 4, 5, 6, 7, 8, 9, 0, 0, 0, 0, 1)
"""Rank index (2..A) to blackjack value class (0 = ten-value, 1 = ace)."""

_INFINITE_CLASS_PROB: Final[tuple[float, ...]] = (
    4.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
    1.0 / 13.0,
)


def shoe_class_counts(decks: int = DEFAULT_DECKS) -> tuple[int, ...]:
    """Return the ten blackjack value-class counts for a ``decks``-deck shoe."""
    if decks <= 0:
        raise ValueError("decks must be positive")
    return (4 * 4 * decks,) + (4 * decks,) * 9


def rank_class(rank_index: int) -> int:
    """Return the blackjack value class for a French 52 rank index."""
    if not 0 <= rank_index < N_RANKS:
        raise ValueError(f"rank index out of range: {rank_index}")
    return _RANK_TO_CLASS[rank_index]


def _add_card(total: int, soft: bool, value: int) -> tuple[int, bool]:
    """Add one card value (2..10, or 11 for an ace) to a blackjack total.

    ``total`` is the best (largest) total not above 21 when one exists; ``soft``
    records whether an ace is currently counted as eleven.
    """
    if value == 11:
        if total + 11 <= 21:
            return total + 11, True
        return total + 1, soft
    if total + value <= 21:
        return total + value, soft
    if soft:
        total -= 10
    return total + value, False


def _class_value(value_class: int) -> int:
    """Card value for a blackjack class; the ace returns 11."""
    if value_class == 0:
        return 10
    if value_class == 1:
        return 11
    return value_class


def _stands(total: int, soft: bool, s17: bool) -> bool:
    """Return whether the dealer stands on ``total`` under the rule set."""
    if total > 21:
        return True
    if s17:
        return total >= 17
    return total >= 18 or (total == 17 and not soft)


def _bucketed(total: int) -> int:
    """Map a final total to a distribution key."""
    return BUST_TOTAL if total > 21 else total


def _merge(target: list[float], source: tuple[float, ...], weight: float) -> None:
    for index, value in enumerate(source):
        target[index] += weight * value


def _distribution_infinite(total: int, soft: bool, s17: bool) -> tuple[float, ...]:
    """Exact infinite-deck dealer distribution from ``(total, soft)``."""
    if _stands(total, soft, s17):
        result = [0.0] * len(TOTAL_BUCKETS)
        result[TOTAL_BUCKETS.index(_bucketed(total))] = 1.0
        return tuple(result)
    result = [0.0] * len(TOTAL_BUCKETS)
    for value_class, probability in enumerate(_INFINITE_CLASS_PROB):
        new_total, new_soft = _add_card(total, soft, _class_value(value_class))
        child = _distribution_infinite_cached(new_total, new_soft, s17)
        _merge(result, child, probability)
    return tuple(result)


@cache
def _distribution_infinite_cached(
    total: int, soft: bool, s17: bool
) -> tuple[float, ...]:
    return _distribution_infinite(total, soft, s17)


def _distribution_finite(
    total: int, soft: bool, counts: tuple[int, ...], s17: bool
) -> tuple[float, ...]:
    """Exact finite-shoe dealer distribution from a remaining composition."""
    if _stands(total, soft, s17):
        result = [0.0] * len(TOTAL_BUCKETS)
        result[TOTAL_BUCKETS.index(_bucketed(total))] = 1.0
        return tuple(result)
    remaining = sum(counts)
    result = [0.0] * len(TOTAL_BUCKETS)
    for value_class, count in enumerate(counts):
        if count == 0:
            continue
        new_counts = list(counts)
        new_counts[value_class] -= 1
        new_total, new_soft = _add_card(total, soft, _class_value(value_class))
        child = _distribution_finite_cached(
            new_total, new_soft, tuple(new_counts), s17
        )
        _merge(result, child, count / remaining)
    return tuple(result)


@cache
def _distribution_finite_cached(
    total: int, soft: bool, counts: tuple[int, ...], s17: bool
) -> tuple[float, ...]:
    return _distribution_finite(total, soft, counts, s17)


def dealer_distribution(
    upcard: int, rules: Mapping[str, object] | None = None
) -> Mapping[int, float]:
    """Return the dealer's exact final-total distribution given the upcard.

    Args:
        upcard: Rank index over ``[2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A]``
            (0..12).
        rules: Optional mapping with ``decks`` (default 6), ``s17`` (default
            ``True``), and ``infinite`` (default ``False``).  ``decks=0`` or
            ``infinite=True`` selects the infinite-deck limit.

    Returns:
        Mapping from final total (17..21, and 22 for bust) to probability.  The
        probabilities sum to one up to floating-point rounding.
    """
    settings: Mapping[str, object] = {} if rules is None else rules
    s17 = bool(settings.get("s17", True))
    decks_value = int(settings.get("decks", DEFAULT_DECKS))  # type: ignore[call-overload]
    infinite = bool(settings.get("infinite", False)) or decks_value == 0
    upcard_class = rank_class(upcard)
    upcard_value = _class_value(upcard_class)
    total, soft = _add_card(0, False, upcard_value)

    if infinite:
        distribution = _distribution_infinite_cached(total, soft, s17)
    else:
        counts = list(shoe_class_counts(decks_value))
        counts[upcard_class] -= 1
        distribution = _distribution_finite_cached(total, soft, tuple(counts), s17)
    return dict(zip(TOTAL_BUCKETS, distribution, strict=True))


def hand_total(values: tuple[int, ...]) -> tuple[int, bool]:
    """Return the best blackjack total and soft flag for card values.

    ``values`` are card values where an ace is ``11`` and face cards are ``10``.
    The total is the largest value not exceeding 21 when one exists; a busted
    total is returned as-is with ``soft=False``.
    """
    total = 0
    soft = False
    for value in values:
        total, soft = _add_card(total, soft, value)
    return total, soft


__all__ = [
    "BUST_TOTAL",
    "DEFAULT_DECKS",
    "TOTAL_BUCKETS",
    "dealer_distribution",
    "hand_total",
    "rank_class",
    "shoe_class_counts",
]
