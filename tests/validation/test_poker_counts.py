"""The rank-pattern decomposition behind the §11.1 and §11.2 class tables.

Three independent checks guard the decomposition: the published class tables,
the shipped closed-form five-card formula, and the shipped best-five classifier
on sampled and hand-built hands.  The classifier check is the one that catches
a wrong *rule* -- flush precedence over a full house that cannot coexist with
it, the wheel, the five-or-more-cards-of-one-suit condition -- because it
compares one concrete hand's decomposition class with ``evaluate_seven``.

The whole seven-card sweep runs in about 0.4 s, so these tests are not marked
``slow``.
"""

from __future__ import annotations

import math

import pytest

from gnn_cards.core.rng import SeedTree
from gnn_cards.eval.card_ids import N_FRENCH52, N_RANKS, N_SUITS
from gnn_cards.eval.evaluators import (
    HAND_CLASS_NAMES,
    combinatorial_five_card_counts,
    evaluate_seven,
)
from gnn_cards.eval.poker_counts import (
    FIVE_CARDS,
    SEVEN_CARDS,
    contains_straight,
    five_card_class_counts,
    flush_assignments,
    hand_class,
    iter_rank_patterns,
    seven_card_class_counts,
    starting_hand_totals,
    suit_assignments,
)

PUBLISHED_FIVE_CARD: dict[str, int] = {
    "straight_flush": 40,
    "four_of_a_kind": 624,
    "full_house": 3_744,
    "flush": 5_108,
    "straight": 10_200,
    "three_of_a_kind": 54_912,
    "two_pair": 123_552,
    "one_pair": 1_098_240,
    "high_card": 1_302_540,
}
"""Handoff §11.1's five-card table, out of C(52, 5) = 2,598,960."""

PUBLISHED_SEVEN_CARD: dict[str, int] = {
    "straight_flush": 41_584,
    "four_of_a_kind": 224_848,
    "full_house": 3_473_184,
    "flush": 4_047_644,
    "straight": 6_180_020,
    "three_of_a_kind": 6_461_620,
    "two_pair": 31_433_400,
    "one_pair": 58_627_800,
    "high_card": 23_294_460,
}
"""The published seven-card best-five table, out of C(52, 7) = 133,784,560."""

SAMPLE_HANDS = 1_500


def card_ids(*cards: tuple[int, int]) -> list[int]:
    """Return rank-major French 52 ids for ``(rank, suit)`` pairs."""
    return [rank * N_SUITS + suit for rank, suit in cards]


def test_the_five_card_table_matches_the_handoff() -> None:
    counts = five_card_class_counts()
    assert counts == PUBLISHED_FIVE_CARD
    assert sum(counts.values()) == math.comb(N_FRENCH52, FIVE_CARDS) == 2_598_960


def test_the_seven_card_table_matches_the_published_table() -> None:
    counts = seven_card_class_counts()
    assert counts == PUBLISHED_SEVEN_CARD
    assert sum(counts.values()) == math.comb(N_FRENCH52, SEVEN_CARDS) == 133_784_560


def test_the_decomposition_agrees_with_the_closed_form_five_card_counts() -> None:
    """The shipped product formula is a second exact method, not the same one."""
    assert five_card_class_counts() == combinatorial_five_card_counts()


def test_the_pattern_walk_visits_every_reachable_pattern_once() -> None:
    """Patterns are rank multisets capped at four cards of a rank."""
    patterns = {
        FIVE_CARDS: list(iter_rank_patterns(FIVE_CARDS)),
        SEVEN_CARDS: list(iter_rank_patterns(SEVEN_CARDS)),
    }
    for n_cards, walk in patterns.items():
        assert len(walk) == len(set(walk))
        assert all(sum(pattern) == n_cards for pattern in walk)
        assert all(max(pattern) <= N_SUITS for pattern in walk)
    assert len(patterns[FIVE_CARDS]) == math.comb(N_RANKS + FIVE_CARDS - 1, FIVE_CARDS) - N_RANKS
    assert len(patterns[SEVEN_CARDS]) == math.comb(
        N_RANKS + SEVEN_CARDS - 1, SEVEN_CARDS
    ) - N_RANKS * math.comb(SEVEN_CARDS - FIVE_CARDS + N_RANKS - 1, N_RANKS - 1)


def test_a_seven_card_flush_pattern_splits_by_the_runs_it_covers() -> None:
    """Seven distinct consecutive ranks: 844 flush assignments, 160 straight flushes.

    With no repeated rank, a covered set of ``j`` ranks contributes
    ``3 ** (7 - j)`` assignments: the covered ranks' only remaining choice is
    which of the three other suits they also hold, and every uncovered rank
    avoids the flush suit.  Sizes 5, 6 and 7 have 21, 7 and 1 covered sets,
    and 3, 4 and 1 of them hold five consecutive ranks, so one suit sees
    21*9 + 7*3 + 1 = 211 assignments, 40 of them straight flushes.  Times four
    suits: 844 total, 160 straight flushes, 684 plain flushes.
    """
    pattern = tuple([1] * SEVEN_CARDS + [0] * (N_RANKS - SEVEN_CARDS))
    assert suit_assignments(pattern) == N_SUITS**SEVEN_CARDS
    assert flush_assignments(pattern) == (684, 160)


def test_a_five_card_straight_pattern_has_only_straight_flushes() -> None:
    """Five distinct consecutive ranks cannot make a plain flush."""
    pattern = tuple(1 if rank < FIVE_CARDS else 0 for rank in range(N_RANKS))
    assert flush_assignments(pattern) == (0, N_SUITS)


def test_the_straight_test_knows_the_wheel_and_five_consecutive_ranks() -> None:
    def mask(*ranks: int) -> int:
        return sum(1 << rank for rank in ranks)

    assert contains_straight(mask(0, 1, 2, 3, 12))
    assert contains_straight(mask(8, 9, 10, 11, 12))
    assert contains_straight(mask(0, 1, 2, 3, 4, 5, 6))
    assert not contains_straight(mask(12, 0, 1, 2, 4))
    assert not contains_straight(mask(0, 1, 2, 3))
    assert not contains_straight(mask(12, 9, 10, 11, 7))
    assert not contains_straight(mask(1, 2, 3, 4, 6, 7, 8))


def test_hand_built_hands_classify_the_way_the_rules_say() -> None:
    seven_run = card_ids(*((rank, 0) for rank in range(SEVEN_CARDS)))
    assert hand_class(seven_run) == "straight_flush"

    gapped_flush = card_ids(*((rank, 0) for rank in (0, 1, 2, 3, 5)), (6, 1), (7, 1))
    assert hand_class(gapped_flush) == "flush"

    five_run = card_ids(*((rank, 0) for rank in range(FIVE_CARDS)), (5, 1), (6, 1))
    assert hand_class(five_run) == "straight_flush"

    wheel = card_ids(*((rank, 0) for rank in (12, 0, 1, 2, 3)), (5, 1), (6, 1))
    assert hand_class(wheel) == "straight_flush"

    full_house = card_ids((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (5, 3), (7, 2))
    assert hand_class(full_house) == "full_house"

    for hand in (seven_run, gapped_flush, five_run, wheel, full_house):
        assert hand_class(hand) == HAND_CLASS_NAMES[evaluate_seven(hand)]


def test_hand_class_matches_the_best_five_classifier_on_sampled_hands() -> None:
    """1,500 random seven-card hands, classified both ways.

    The sample is asserted to be non-vacuous: a run that agreed because it saw
    one class would be green and worthless.
    """
    rng = SeedTree(root_seed=20261102).child("poker-counts", "sample").generator("deck")
    hands = [rng.choice(N_FRENCH52, size=SEVEN_CARDS, replace=False) for _ in range(SAMPLE_HANDS)]
    assert all(len(set(hand.tolist())) == SEVEN_CARDS for hand in hands)
    seen: dict[str, int] = {}
    for hand in hands:
        expected = HAND_CLASS_NAMES[evaluate_seven(hand)]
        got = hand_class(hand)
        assert got == expected, f"hand {hand.tolist()} classified {got}, classifier said {expected}"
        seen[expected] = seen.get(expected, 0) + 1
    assert len(seen) >= 6, f"sample touched only {sorted(seen)}"


def test_hand_class_refuses_a_short_or_repeated_hand() -> None:
    with pytest.raises(ValueError, match=r"at least five cards"):
        hand_class([0, 1, 2, 3])
    with pytest.raises(ValueError, match=r"duplicate card id"):
        hand_class([0, 0, 1, 2, 3])
    with pytest.raises(ValueError, match=r"out of range"):
        hand_class([0, 1, 2, 3, N_FRENCH52])


def test_the_starting_hand_classes_cover_every_combo() -> None:
    totals = starting_hand_totals()
    assert totals == {
        "classes": 169,
        "pair": 78,
        "suited": 312,
        "offsuit": 936,
        "combos": 1_326,
    }
    assert totals["combos"] == math.comb(N_FRENCH52, 2)


def test_a_non_positive_card_count_is_refused() -> None:
    with pytest.raises(ValueError, match=r"must be positive"):
        list(iter_rank_patterns(0))
