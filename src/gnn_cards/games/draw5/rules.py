"""Heads-up fixed-limit five-card draw rules independent of the engine."""

from __future__ import annotations

from gnn_cards.api import Action
from gnn_cards.eval.evaluators import five_card_key

HAND_SIZE = 5
DRAW_MASKS = tuple(range(1 << HAND_SIZE))


def betting_actions(to_call: int, raised: bool) -> tuple[Action, ...]:
    """Return the options with one raise allowed after the opening bet."""
    if not to_call:
        return ("check", "bet")
    if raised:
        return ("call", "fold")
    return ("call", "raise", "fold")


def showdown_winner(hands: tuple[tuple[int, ...], tuple[int, ...]]) -> int | None:
    """Compare hands of French52 type ids. Equal keys split the pot."""
    first, second = map(five_card_key, hands)
    if first == second:
        return None
    return 0 if first > second else 1


def net_payoffs(contributions: tuple[int, int], winner: int | None) -> dict[int, float]:
    """Pay out the pot and subtract each player's own chips."""
    pot = sum(contributions)
    if winner is None:
        return {seat: pot / 2 - paid for seat, paid in enumerate(contributions)}
    return {
        seat: float((pot if seat == winner else 0) - paid)
        for seat, paid in enumerate(contributions)
    }
