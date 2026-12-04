"""Leduc Hold'em's rule core: the two-round betting tree, its payoffs, its tables.

Handoff §11.9 (Leduc's exploitability falls under CFR+) and §15.1. Two seats, a
six-card deck (two copies each of J, Q, K), one private card each, one public
board card revealed after the first betting round, an ante of 1, a bet of 2 in
round 1 and 4 in round 2, and at most two raises per round (the opening bet
counts as one).

The tree is built, not written out: the two rounds share one betting structure,
so the builder walks the rules once and the round-2 nodes hang off the five
round-1 endings. Node ids come from that walk and are the game's public
vocabulary: an observation names the node, and the node names its round, the
round-1 path, the betting history, the chips already committed and whose turn
it is.

Action names follow the same contract as Kuhn: the index of an action is its
position in the decision point's own table, so an index never shifts with the
history. Facing no bet the table is ``check``/``bet``; facing a bet it is
``fold``/``call``/``raise``, and a round that has spent its raises offers
``fold``/``call``. ``fold`` is illegal when there is nothing to call, which is
the oracle's rule as well.

A showdown compares pairs first (a card matching the board beats any high card)
and then ranks in the deck's declared order; two equal ranks tie and the hand is
a push.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from gnn_cards.core.deck import DeckSpec
from gnn_cards.games import decode

__all__ = [
    "ANTE",
    "BET",
    "BET_ROUND_1",
    "BET_ROUND_2",
    "CALL",
    "CARD_LABELS",
    "CHECK",
    "COPIES",
    "FOLD",
    "LEDUC_RULES",
    "MAX_RAISES",
    "NODES",
    "NODE_INDEX",
    "ORACLE_SYMBOL",
    "RAISE",
    "SUCCESSORS",
    "TERMINAL",
    "LeducNode",
    "Line",
    "actions",
    "actor",
    "bet_size",
    "contributions",
    "history",
    "is_terminal",
    "path",
    "play_out",
    "rank_keys",
    "round_of",
    "successor",
    "symbols",
    "terminal_payoffs",
]

ANTE: Final[int] = 1
BET_ROUND_1: Final[int] = 2
BET_ROUND_2: Final[int] = 4
MAX_RAISES: Final[int] = 2
ROUNDS: Final[int] = 2
CARD_LABELS: Final[tuple[str, ...]] = ("J", "Q", "K")
COPIES: Final[int] = 2
BOARD_CARDS: Final[int] = 1

FOLD: Final[str] = "fold"
CHECK: Final[str] = "check"
CALL: Final[str] = "call"
BET: Final[str] = "bet"
RAISE: Final[str] = "raise"

#: The oracle's one-letter alphabet for the same actions. The validation oracle
#: keys its information sets by a symbol string, so a policy that plays the
#: oracle's strategy has to name the history the way the oracle does; this is
#: that translation and nothing more.
ORACLE_SYMBOL: Final[Mapping[str, str]] = {
    FOLD: "f",
    CHECK: "c",
    CALL: "c",
    BET: "r",
    RAISE: "r",
}

LEDUC_RULES: Mapping[str, Any] = {
    "n_players": 2,
    "deck": "leduc6",
    "cards_each": 1,
    "board_cards": BOARD_CARDS,
    "ante": ANTE,
    "bet_round_1": BET_ROUND_1,
    "bet_round_2": BET_ROUND_2,
    "max_raises": MAX_RAISES,
    "rounds": ROUNDS,
    "comparison": "pair-with-board, then declared-rank-order",
    "ties": "push",
}

Policy = Callable[[int, tuple[str, ...]], str]


@dataclass(frozen=True, slots=True)
class LeducNode:
    """One node of the betting tree.

    ``kind`` is ``decision``, ``fold`` or ``showdown``. ``history`` is the
    current round's action names in order and ``path`` is the round-1 history
    that ended the first round (empty in round 1); together they are the public
    information that identifies the node. ``contributions`` is the chips each
    seat has committed, ante included.
    """

    id: int
    kind: str
    round: int
    path: tuple[str, ...]
    history: tuple[str, ...]
    seat: int | None
    actions: tuple[str, ...]
    raises: int
    to_call: int
    contributions: tuple[int, int]
    folder: int | None


def bet_size(round_: int) -> int:
    """Return the chips a bet or raise adds in ``round_`` (1 or 2)."""
    if round_ == 1:
        return BET_ROUND_1
    if round_ == 2:
        return BET_ROUND_2
    raise ValueError(f"leduc has rounds 1 and 2, got {round_!r}")


def seat_to_act(history: Sequence[str]) -> int:
    """Return the seat whose turn it is after ``history`` in one round."""
    return len(history) % 2


def actions_for(*, to_call: int, raises: int) -> tuple[str, ...]:
    """Return the canonical action table facing ``to_call`` with ``raises`` spent."""
    if to_call > 0:
        names = [FOLD, CALL]
        if raises < MAX_RAISES:
            names.append(RAISE)
        return tuple(names)
    names = [CHECK]
    if raises < MAX_RAISES:
        names.append(BET)
    return tuple(names)


def symbols(history: Sequence[str]) -> str:
    """Return ``history`` in the oracle's one-letter alphabet."""
    return "".join(ORACLE_SYMBOL[name] for name in history)


def _round_over(history: Sequence[str], action: str) -> bool:
    """Return whether ``action`` ends the betting round."""
    if action == FOLD:
        return True
    if action == CALL:
        return True
    if action == CHECK:
        return bool(history) and history[-1] == CHECK
    return False


def _after(
    contributions: tuple[int, int], action: str, *, seat: int, round_: int
) -> tuple[int, int]:
    """Return the contributions after ``seat`` plays ``action``."""
    chips = list(contributions)
    if action == CALL:
        chips[seat] = max(chips)
    elif action in (BET, RAISE):
        chips[seat] = max(chips) + bet_size(round_)
    return (chips[0], chips[1])


def _build() -> tuple[tuple[LeducNode, ...], dict[tuple[int, str], int]]:
    """Walk the rules once and return the node table and its successor map."""
    nodes: list[LeducNode] = []
    successors: dict[tuple[int, str], int] = {}

    def add(**fields: Any) -> int:
        index = len(nodes)
        nodes.append(LeducNode(id=index, **fields))
        return index

    def decision(
        round_: int,
        path: tuple[str, ...],
        history: tuple[str, ...],
        contributions: tuple[int, int],
        raises: int,
    ) -> int:
        seat = seat_to_act(history)
        to_call = max(contributions) - contributions[seat]
        names = actions_for(to_call=to_call, raises=raises)
        index = add(
            kind="decision",
            round=round_,
            path=path,
            history=history,
            seat=seat,
            actions=names,
            raises=raises,
            to_call=to_call,
            contributions=contributions,
            folder=None,
        )
        for name in names:
            successors[(index, name)] = step(
                round_, path, history, contributions, raises, seat, name
            )
        return index

    def step(
        round_: int,
        path: tuple[str, ...],
        history: tuple[str, ...],
        contributions: tuple[int, int],
        raises: int,
        seat: int,
        action: str,
    ) -> int:
        played = (*history, action)
        if action == FOLD:
            return add(
                kind="fold",
                round=round_,
                path=path,
                history=played,
                seat=None,
                actions=(),
                raises=raises,
                to_call=0,
                contributions=contributions,
                folder=seat,
            )
        updated = _after(contributions, action, seat=seat, round_=round_)
        spent = raises + (1 if action in (BET, RAISE) else 0)
        if not _round_over(history, action):
            return decision(round_, path, played, updated, spent)
        if round_ == 1:
            return decision(2, played, (), updated, 0)
        return add(
            kind="showdown",
            round=2,
            path=path,
            history=played,
            seat=None,
            actions=(),
            raises=spent,
            to_call=0,
            contributions=updated,
            folder=None,
        )

    decision(1, (), (), (ANTE, ANTE), 0)
    return tuple(nodes), successors


NODES, SUCCESSORS = _build()

#: ``(round, path, history)`` to node id, the public identity of a node.
NODE_INDEX: Final[Mapping[tuple[int, tuple[str, ...], tuple[str, ...]], int]] = {
    (node.round, node.path, node.history): node.id for node in NODES
}

#: Terminal node ids: folds and showdowns.
TERMINAL: Final[tuple[int, ...]] = tuple(
    node.id for node in NODES if node.kind != "decision"
)


def _node(node_id: int) -> LeducNode:
    if not 0 <= node_id < len(NODES):
        raise ValueError(f"leduc node {node_id} is outside the tree of {len(NODES)} nodes")
    return NODES[node_id]


def actor(node_id: int) -> int | None:
    """Return the seat to act at ``node_id``, or ``None`` at a terminal."""
    return _node(node_id).seat


def actions(node_id: int) -> tuple[str, ...]:
    """Return the canonical action table at ``node_id``."""
    return _node(node_id).actions


def is_terminal(node_id: int) -> bool:
    """Return whether ``node_id`` ends the hand."""
    return _node(node_id).kind != "decision"


def round_of(node_id: int) -> int:
    """Return the betting round ``node_id`` belongs to."""
    return _node(node_id).round


def path(node_id: int) -> tuple[str, ...]:
    """Return the round-1 history that ended round 1 (empty in round 1)."""
    return _node(node_id).path


def history(node_id: int) -> tuple[str, ...]:
    """Return the current round's action names."""
    return _node(node_id).history


def contributions(node_id: int) -> tuple[int, int]:
    """Return the chips each seat has committed at ``node_id``."""
    return _node(node_id).contributions


def successor(node_id: int, action: str) -> int:
    """Return the node ``action`` leads to from ``node_id``."""
    try:
        return SUCCESSORS[(node_id, action)]
    except KeyError as exc:
        raise ValueError(
            f"{action!r} is not legal at leduc node {node_id} ({actions(node_id)})"
        ) from exc


def rank_keys(deck: DeckSpec, *, attribute: str = "rank") -> dict[int, int]:
    """Return one rank index per card instance in the deck's declared order."""
    return decode.rank_keys(deck, attribute=attribute)


def _winner(node_id: int, cards: Sequence[int], board: int, ranks: Mapping[int, int]) -> int | None:
    """Return the showdown winner (0, 1) or ``None`` for a push."""
    pair_zero = ranks[cards[0]] == ranks[board]
    pair_one = ranks[cards[1]] == ranks[board]
    if pair_zero and not pair_one:
        return 0
    if pair_one and not pair_zero:
        return 1
    if ranks[cards[0]] > ranks[cards[1]]:
        return 0
    if ranks[cards[1]] > ranks[cards[0]]:
        return 1
    return None


def terminal_payoffs(
    node_id: int, cards: Sequence[int], board: int, ranks: Mapping[int, int]
) -> tuple[float, float]:
    """Return both seats' payoffs at terminal ``node_id``.

    ``cards`` is ``(seat 0 card, seat 1 card)``. The winner takes the loser's
    contribution, so the hand is zero-sum by construction and a tie is a push.
    """
    node = _node(node_id)
    if node.kind == "decision":
        raise ValueError(f"leduc node {node_id} is not terminal")
    if len(cards) != 2:
        raise ValueError(f"leduc deals one card to each seat, got {len(cards)}")
    if node.kind == "fold":
        folder = node.folder
        if folder == 0:
            return (-float(node.contributions[0]), float(node.contributions[0]))
        return (float(node.contributions[1]), -float(node.contributions[1]))
    winner = _winner(node_id, cards, board, ranks)
    if winner is None:
        return (0.0, 0.0)
    if winner == 0:
        return (float(node.contributions[1]), -float(node.contributions[1]))
    return (-float(node.contributions[0]), float(node.contributions[0]))


@dataclass(frozen=True, slots=True)
class Line:
    """One full hand of play and its payoff for seat 0."""

    history: tuple[str, ...]
    node: int
    seat_zero_payoff: float


def play_out(
    cards: Sequence[int],
    board: int,
    policy_zero: Policy,
    policy_one: Policy,
    ranks: Mapping[int, int],
) -> Line:
    """Play one Leduc hand out under two policies and return the line taken.

    ``cards`` is ``(seat 0 card, seat 1 card)``. Each policy is called with the
    node id and the current round's history, so a policy that plays the oracle's
    strategy can read the round-1 path and the round from the node. This is the
    fast path the game's tests compare the engine against.
    """
    if len(cards) != 2:
        raise ValueError(f"leduc deals one card to each seat, got {len(cards)}")
    node_id = 0
    played: list[str] = []
    while not is_terminal(node_id):
        node = _node(node_id)
        seat = node.seat
        assert seat is not None
        policy = policy_zero if seat == 0 else policy_one
        action = policy(node_id, node.history)
        played.append(action)
        node_id = successor(node_id, action)
    return Line(
        history=tuple(played),
        node=node_id,
        seat_zero_payoff=terminal_payoffs(node_id, cards, board, ranks)[0],
    )
