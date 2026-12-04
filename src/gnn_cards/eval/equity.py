"""Hold'em preflop equity by exact board enumeration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

from gnn_cards.eval.card_ids import N_FRENCH52
from gnn_cards.eval.evaluators import seven_card_key


@dataclass(frozen=True, slots=True)
class EquityResult:
    """Counts over equally likely board completions from hand A's perspective."""

    wins: int
    ties: int
    losses: int

    @property
    def boards(self) -> int:
        return self.wins + self.ties + self.losses

    @property
    def equity(self) -> float:
        """Expected share of the pot, counting a tie as half a win."""
        return (self.wins + self.ties / 2) / self.boards


def holdem_equity(
    hand_a: tuple[int, int],
    hand_b: tuple[int, int],
    *,
    board: Sequence[int] = (),
) -> EquityResult:
    """Enumerate every board completion for two fixed hands of French 52 ids.

    ``board`` can contain zero to five known community cards. Each completion
    excludes those cards and all four hole cards and is visited once.
    """
    if len(hand_a) != 2 or len(hand_b) != 2:
        raise ValueError("each hand must contain two hole cards")
    community = tuple(board)
    if len(community) > 5:
        raise ValueError("the board can contain at most five community cards")
    known = (*hand_a, *hand_b, *community)
    if any(
        isinstance(card, bool) or not isinstance(card, Integral) or not 0 <= card < N_FRENCH52
        for card in known
    ):
        raise ValueError("cards must be French 52 integer ids in [0, 51]")
    excluded = set(known)
    if len(excluded) != len(known):
        raise ValueError("hole cards and board must be distinct")

    remaining = [card for card in range(N_FRENCH52) if card not in excluded]
    prefix_a = (*hand_a, *community)
    prefix_b = (*hand_b, *community)
    wins = ties = losses = 0
    for runout in combinations(remaining, 5 - len(community)):
        key_a = seven_card_key((*prefix_a, *runout))
        key_b = seven_card_key((*prefix_b, *runout))
        if key_a > key_b:
            wins += 1
        elif key_a == key_b:
            ties += 1
        else:
            losses += 1
    return EquityResult(wins, ties, losses)


def preflop_equity(hand_a: tuple[int, int], hand_b: tuple[int, int]) -> float:
    """Return hand A's equity against hand B over all five-card boards."""
    return holdem_equity(hand_a, hand_b).equity
