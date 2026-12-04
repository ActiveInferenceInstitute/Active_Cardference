"""Cross-check exact board completion and seven-card tie-breaks."""

from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from gnn_cards.core.rng import SeedTree
from gnn_cards.eval.card_ids import N_FRENCH52, french52_id
from gnn_cards.eval.equity import EquityResult, holdem_equity, preflop_equity
from gnn_cards.eval.evaluators import five_card_key, seven_card_key


def _cards(*cards: str) -> tuple[int, ...]:
    return tuple(french52_id(card[0], card[1]) for card in cards)


def _best_of_five_subsets(cards: tuple[int, ...]) -> tuple[int, ...]:
    return max(five_card_key(hand) for hand in combinations(cards, 5))


@pytest.mark.parametrize(
    "cards",
    [
        ("Ac", "2c", "3c", "4c", "5c", "6c", "7d"),  # highest straight flush
        ("Ac", "2d", "3c", "4c", "5c", "6d", "7c"),  # wheel cannot beat a flush
        ("Ah", "Ad", "As", "Kh", "Kd", "Ks", "2c"),  # lower trips become a pair
        ("Ah", "Ad", "Kh", "Kd", "Qh", "Qd", "2c"),  # third pair supplies the kicker
        ("Ah", "Ad", "As", "Ac", "2h", "2d", "Kc"),  # best quad kicker
        ("Ac", "2d", "3h", "4s", "5c", "Kd", "Qd"),  # ace-low straight
    ],
)
def test_seven_card_key_matches_best_five_card_key(cards: tuple[str, ...]) -> None:
    hand = _cards(*cards)
    assert seven_card_key(hand) == _best_of_five_subsets(hand)


def test_seven_card_keys_match_five_card_reference_on_seeded_hands() -> None:
    rng = SeedTree(root_seed=20261107).generator("seven-card-key")
    for _ in range(256):
        hand = tuple(int(card) for card in rng.choice(N_FRENCH52, 7, replace=False))
        assert seven_card_key(hand) == _best_of_five_subsets(hand)


def test_flop_equity_counts_every_legal_completion() -> None:
    hand_a = _cards("Ah", "Ad")
    hand_b = _cards("Kh", "Kd")
    flop = _cards("Qh", "Jc", "2s")
    known = set(hand_a + hand_b + flop)
    wins = ties = losses = 0
    for turn_river in combinations(sorted(set(range(N_FRENCH52)) - known), 2):
        a = _best_of_five_subsets(hand_a + flop + turn_river)
        b = _best_of_five_subsets(hand_b + flop + turn_river)
        wins += a > b
        ties += a == b
        losses += a < b
    result = holdem_equity(hand_a, hand_b, board=flop)
    assert result == EquityResult(wins, ties, losses)
    assert result.boards == comb(45, 2)
    reverse = holdem_equity(hand_b, hand_a, board=flop)
    assert reverse == EquityResult(result.losses, result.ties, result.wins)
    assert result.equity + reverse.equity == pytest.approx(1)


def test_shared_royal_flush_splits_the_pot() -> None:
    result = holdem_equity(
        _cards("2c", "3d"),
        _cards("4c", "5d"),
        board=_cards("Ts", "Js", "Qs", "Ks", "As"),
    )
    assert result == EquityResult(0, 1, 0)
    assert result.equity == 0.5


def test_invalid_holdem_cards_are_rejected_before_enumeration() -> None:
    with pytest.raises(ValueError, match="two hole cards"):
        holdem_equity((0,), (1, 2))
    with pytest.raises(ValueError, match="at most five"):
        holdem_equity((0, 1), (2, 3), board=(4, 5, 6, 7, 8, 9))
    with pytest.raises(ValueError, match="distinct"):
        holdem_equity((0, 1), (2, 3), board=(0,))
    for invalid in (-1, 52, True, 5.0):
        with pytest.raises(ValueError, match="integer ids"):
            holdem_equity((0, 1), (2, invalid))


@pytest.mark.golden
@pytest.mark.slow
def test_exact_preflop_equity_is_half_for_suit_symmetric_aces() -> None:
    assert preflop_equity(_cards("Ah", "Ad"), _cards("Ac", "As")) == 0.5
