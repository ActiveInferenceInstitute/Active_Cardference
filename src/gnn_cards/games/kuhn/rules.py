"""Kuhn poker's rule core: the betting tree, its payoffs, and the action tables.

Handoff §11.9 (game value -1/18 at equilibrium) and §15.1. Two seats, a
three-card deck dealt one card each, one ante of 1 each, and a single bet of 1;
the third card is never seen. The whole game is four decision moments and nine
histories, so the tree is written out here rather than generated — and the
validation oracle in ``gnn_cards.validation.reference_solvers`` builds its own
tree, so the two must agree (``tests/games/test_kuhn.py`` compares them).

Action names and their canonical order per decision point (the bench contract):

- node 0 (seat 0 opens): ``pass`` = check, ``bet``;
- node 1 (seat 1 answers a check): ``pass`` = check, ``bet``;
- node 2 (seat 1 answers a bet): ``fold``, ``call``;
- node 4 (seat 0 answers a check-bet): ``fold``, ``call``.

The index of an action is its position in the decision point's own table, so a
policy index never shifts with the history: index 0 in the opening is ``pass``,
index 0 facing a bet is ``fold``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gnn_cards.core.deck import DeckSpec
from gnn_cards.games import decode

__all__ = [
    "ANTE",
    "BET",
    "CARD_LABELS",
    "DECISIONS",
    "HISTORIES",
    "HISTORY_INDEX",
    "KUHN_RULES",
    "NEXT_NODE",
    "OUTCOME_ORDER",
    "OUTCOME_VALUES",
    "TERMINAL_NODES",
    "Policy",
    "actions",
    "actor",
    "history",
    "outcome_index",
    "play_out",
    "rank_keys",
    "successor",
    "terminal_payoffs",
]

ANTE = 1
BET = 1
CARD_LABELS: tuple[str, ...] = ("J", "Q", "K")
OUTCOME_ORDER: tuple[str | int, ...] = ("ongoing", -2, -1, 1, 2)
OUTCOME_VALUES: tuple[float, ...] = (0.0, -2.0, -1.0, 1.0, 2.0)

KUHN_RULES: Mapping[str, Any] = {
    "n_players": 2,
    "deck": "kuhn3",
    "cards_each": 1,
    "ante": ANTE,
    "bet": BET,
    "comparison": "declared-rank-order",
    "showdown_after_bet_stake": 2 * ANTE,
    "lines": ("check-check", "check-bet-fold", "check-bet-call", "bet-fold", "bet-call"),
}

HISTORIES: tuple[tuple[str, ...], ...] = (
    (),  # 0: seat 0 opens: pass (check) or bet
    ("pass",),  # 1: seat 1 answers a check: pass (check) or bet
    ("bet",),  # 2: seat 1 answers a bet: fold or call
    ("pass", "pass"),  # 3: terminal, showdown for the antes
    ("pass", "bet"),  # 4: seat 0 answers a check-bet: fold or call
    ("bet", "fold"),  # 5: terminal, seat 0 takes the ante
    ("bet", "call"),  # 6: terminal, showdown for antes and bets
    ("pass", "bet", "fold"),  # 7: terminal, seat 1 takes the ante
    ("pass", "bet", "call"),  # 8: terminal, showdown for antes and bets
)

HISTORY_INDEX: Mapping[tuple[str, ...], int] = {
    value: index for index, value in enumerate(HISTORIES)
}

DECISIONS: Mapping[int, tuple[int, tuple[str, ...]]] = {
    0: (0, ("pass", "bet")),
    1: (1, ("pass", "bet")),
    2: (1, ("fold", "call")),
    4: (0, ("fold", "call")),
}

NEXT_NODE: Mapping[tuple[int, str], int] = {
    (0, "pass"): 1,
    (0, "bet"): 2,
    (1, "pass"): 3,
    (1, "bet"): 4,
    (2, "fold"): 5,
    (2, "call"): 6,
    (4, "fold"): 7,
    (4, "call"): 8,
}

TERMINAL_NODES: frozenset[int] = frozenset({3, 5, 6, 7, 8})

_STAKES: Mapping[int, float] = {3: float(ANTE), 6: float(ANTE + BET), 8: float(ANTE + BET)}
_FOLD_WINNER: Mapping[int, int] = {5: 0, 7: 1}

Policy = Callable[[int, tuple[str, ...]], str]
"""A seat's policy: ``(node, history) -> action name``."""


def history(node: int) -> tuple[str, ...]:
    """Return the action history that leads to ``node``."""
    return HISTORIES[node]


def actor(node: int) -> int | None:
    """Return the seat to act at ``node``, or ``None`` when it is terminal."""
    decision = DECISIONS.get(node)
    return None if decision is None else decision[0]


def actions(node: int) -> tuple[str, ...]:
    """Return the canonical action table of ``node`` (empty when terminal)."""
    decision = DECISIONS.get(node)
    return () if decision is None else decision[1]


def successor(node: int, action: str) -> int:
    """Return the node reached by ``action`` at ``node``."""
    try:
        return NEXT_NODE[(node, action)]
    except KeyError as exc:
        raise ValueError(
            f"action {action!r} is not available at node {node} ({history(node)}); "
            f"actions are {actions(node)}"
        ) from exc


def rank_keys(deck: DeckSpec, *, attribute: str = "rank") -> dict[int, int]:
    """Return one rank key per card instance in the deck's declared order."""
    return decode.rank_keys(deck, attribute=attribute)


def terminal_payoffs(node: int, ranks: Sequence[int]) -> tuple[float, float]:
    """Return the payoff of both seats at a terminal ``node``.

    ``ranks`` is ``(seat 0 rank key, seat 1 rank key)``. A fold pays the other
    seat the ante; a showdown pays the whole stake, which is the before-tax ante
    plus one bet once anyone has bet.
    """
    if node not in TERMINAL_NODES:
        raise ValueError(f"node {node} is not terminal")
    if node in _FOLD_WINNER:
        winner = _FOLD_WINNER[node]
        return (float(ANTE), -float(ANTE)) if winner == 0 else (-float(ANTE), float(ANTE))
    stake = _STAKES[node]
    winner = 0 if ranks[0] > ranks[1] else 1
    if ranks[0] == ranks[1]:
        raise ValueError("kuhn cards are distinct, so a showdown cannot tie")
    return (stake, -stake) if winner == 0 else (-stake, stake)


def outcome_index(payoff: float) -> int:
    """Return the outcome-observation index of one seat's payoff.

    The order is the GNN document's ``(ongoing, -2, -1, +1, +2)``, so index 0
    means "still playing" and the rest name a settled payoff exactly.
    """
    for index, value in enumerate(OUTCOME_ORDER):
        if isinstance(value, int) and float(value) == float(payoff):
            return index
    raise ValueError(f"payoff {payoff!r} is not one of {OUTCOME_ORDER[1:]}")


@dataclass(frozen=True, slots=True)
class Line:
    """One full line of play and its payoff for seat 0."""

    history: tuple[str, ...]
    node: int
    seat_zero_payoff: float


def play_out(
    cards: Sequence[int], policy_zero: Policy, policy_one: Policy, ranks: Mapping[int, int]
) -> Line:
    """Play one Kuhn hand out under two policies and return the line taken.

    ``cards`` is ``(seat 0 card, seat 1 card)``. This is the fast path the game's
    tests compare the engine against; the engine path walks the same tree one
    ``apply`` at a time.
    """
    if len(cards) != 2:
        raise ValueError(f"kuhn deals one card to each seat, got {len(cards)}")
    node = 0
    while node not in TERMINAL_NODES:
        seat = actor(node)
        assert seat is not None
        policy = policy_zero if seat == 0 else policy_one
        action = policy(node, history(node))
        node = successor(node, action)
    pair = (ranks[cards[0]], ranks[cards[1]])
    return Line(
        history=history(node), node=node, seat_zero_payoff=terminal_payoffs(node, pair)[0]
    )
