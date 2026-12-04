"""Leduc's engine hooks and its AIF/GNN binding surface.

The engine path deals, asks the acting seat for an action, records events (the
node counter and, when the first betting round ends, the board reveal), and
settles at a fold or a showdown. The rule core in :mod:`gnn_cards.games.leduc.rules`
is the fast path; this module is the correctness path, and the two must agree.

Observation contract for the AIF layer, as the declared document
``gnn_cards/gnn/templates/leduc_aif_p1.gnn.md`` states it: four modalities,
:data:`MODALITY_DIMS` -- own card, opponent action, board, outcome.
``model_observation_indices`` is one entry per modality,
``[own, opponent_action, board, outcome]``, and ``model_observation_index`` is
the joint row-major index over those four axes with the rightmost fastest
(:data:`MODEL_OBSERVATION_SPACE` states), so a caller that reads the integer and
a caller that reads the list cannot disagree. ``observation_encoder`` returns
the list and refuses anything that is not one index per declared modality.

Modality values: own card ``0..2`` in the deck's declared rank order; opponent
action ``0`` none, ``1`` fold, ``2`` check-or-call, ``3`` bet-or-raise, matching
the declared ``o_m1`` labels, which put ``fold`` on the public states where this
seat's opponent folded and ``none`` everywhere else; board ``0`` while the board
is face down and the rank index plus one once it is up; outcome ``0`` while the
hand is live, ``1`` for a split pot, and otherwise the paid-out payoff's slot in
the declared ``C_m3`` order (``3`` is ``-1``, ``4`` is ``+1``, through ``16`` is
``+13``).

``action_map`` translates the model's control axis :data:`MODEL_ACTION_LABELS`
-- fold, check-or-call, bet-or-raise -- by *meaning* rather than by position,
because the engine's tables are ``(check, bet)`` when there is nothing to call
and ``(fold, call, raise)`` facing a bet. The index a caller passes is always a
position in the model's axis and never a position in the engine's table, so the
two conventions cannot be conflated; an action the current table does not offer
is returned as the engine's name for it and left to the caller's mask.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Any, Final

import numpy as np

from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core import ops
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import Event
from gnn_cards.core.zones import State, Zone
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.phases import Phase
from gnn_cards.games import decode
from gnn_cards.games.leduc import rules as leduc_rules

__all__ = [
    "ACTION_AXIS",
    "BOARD_VALUES",
    "MODALITY_DIMS",
    "MODEL_ACTION_LABELS",
    "MODEL_OBSERVATION_SPACE",
    "NODE",
    "OPPONENT_ACTION_VALUES",
    "OUTCOME_PAYOFFS",
    "OUTCOME_VALUES",
    "UNSEEN_BOARD",
    "LeducHooks",
    "action_map",
    "build_hooks",
    "model_observation_index",
    "observation_encoder",
    "phases",
    "zones",
]

NODE: Final[str] = "node"
ACTION_AXIS: Final[int] = -1

#: The declared observation modalities of the Leduc agent file, in order: own
#: card, opponent action, board, outcome. ``tests/games/test_leduc.py`` asserts
#: they equal the AIF lane's ``derive_leduc.LEDUC_DIMS.modality_dims``, so the
#: two lanes cannot drift apart quietly.
MODALITY_DIMS: Final[tuple[int, int, int, int]] = (3, 4, 4, 17)
OPPONENT_ACTION_VALUES: Final[int] = MODALITY_DIMS[1]
#: Board values: ``0`` while the card is face down, then the rank index plus one.
UNSEEN_BOARD: Final[int] = 0
BOARD_VALUES: Final[int] = MODALITY_DIMS[2]
OUTCOME_VALUES: Final[int] = MODALITY_DIMS[3]

#: The declared ``o_m1`` values, in the document's order.
OPPONENT_NONE: Final[int] = 0
OPPONENT_FOLD: Final[int] = 1
OPPONENT_CALL: Final[int] = 2
OPPONENT_RAISE: Final[int] = 3

#: The declared ``o_m3`` values: ongoing while the hand is live, a split pot, a
#: neutral absorbing state after payment, and the paid-out payoffs in the order
#: the document's ``C_m3`` lists them.
OUTCOME_ONGOING: Final[int] = 0
OUTCOME_SPLIT: Final[int] = 1
OUTCOME_NEUTRAL: Final[int] = 2
OUTCOME_PAYOFFS: Final[tuple[int, ...]] = (-1, 1, -3, 3, -5, 5, -7, 7, -9, 9, -11, 11, -13, 13)
_FIRST_PAYOFF_OUTCOME: Final[int] = OUTCOME_NEUTRAL + 1

#: The declared control axis of the agent file, in the document's order.
MODEL_ACTION_LABELS: Final[tuple[str, ...]] = ("fold", "call", "raise")

MODEL_OBSERVATION_SPACE: Final[int] = (
    MODALITY_DIMS[0] * OPPONENT_ACTION_VALUES * BOARD_VALUES * OUTCOME_VALUES
)

_DECISION: ContextVar[tuple[str, ...] | None] = ContextVar("leduc_decision_actions", default=None)


def model_observation_index(
    own_rank: int, opponent_action: int, board_index: int, outcome: int
) -> int:
    """Return the joint observation index over the four declared modalities."""
    dims = (own_rank, opponent_action, board_index, outcome)
    for index, (value, bound) in enumerate(zip(dims, MODALITY_DIMS, strict=True)):
        if not 0 <= value < bound:
            raise ValueError(
                f"leduc observation modality {index} is {value}, outside [0, {bound})"
            )
    return (
        ((own_rank * OPPONENT_ACTION_VALUES + opponent_action) * BOARD_VALUES + board_index)
        * OUTCOME_VALUES
        + outcome
    )


def _payoff_outcome(value: int) -> int:
    """Return the declared outcome slot of a paid-out payoff, or refuse."""
    try:
        return _FIRST_PAYOFF_OUTCOME + OUTCOME_PAYOFFS.index(value)
    except ValueError as exc:
        raise HookContractError(
            f"leduc paid out {value}, which is outside the declared outcome values "
            f"{OUTCOME_PAYOFFS}"
        ) from exc


def _engine_action(model_action: str, names: tuple[str, ...]) -> Action:
    """Return the engine action that means ``model_action`` at this table."""
    if model_action == leduc_rules.FOLD:
        return leduc_rules.FOLD
    if model_action == "call":
        return leduc_rules.CHECK if leduc_rules.CHECK in names else leduc_rules.CALL
    return leduc_rules.BET if leduc_rules.BET in names else leduc_rules.RAISE


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare Leduc's zones: the deck, one hand per seat, and the board."""
    del params
    instances = tuple(int(instance) for instance in deck.instances())
    return (
        Zone(
            id="deck",
            ordering="stack",
            visibility="none",
            cards=instances,
            capacity=len(instances),
        ),
        Zone(id="hand[0]", owner=0, visibility="owner"),
        Zone(id="hand[1]", owner=1, visibility="owner"),
        Zone(id="board", visibility="none", capacity=leduc_rules.BOARD_CARDS),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare Leduc's phases: deal, the two betting rounds, then settlement."""
    del params
    return (
        Phase(name="deal", ops=("shuffle", "deal")),
        Phase(name="play", actor="each_seat", loop_until="terminal"),
        Phase(name="settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> LeducHooks:
    """Build Leduc's hooks (the rule core declares the bet sizes)."""
    del params
    return LeducHooks()


def observation_encoder(obs: Observation, legal: LegalActions) -> list[int]:
    """Return one observation index per declared modality, and refuse anything else.

    The declared model has the four modalities :data:`MODALITY_DIMS`. A list of
    the wrong length would be accepted by a renderer that zips it against the
    modalities, silently truncating the observation: a wrong number rather than
    an error, which is the failure this check exists to turn into an exception.
    """
    del legal
    value = obs.private.get("model_observation_indices")
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise HookContractError(
            "leduc observations carry no integer list 'model_observation_indices'"
        )
    if len(value) != len(MODALITY_DIMS):
        raise HookContractError(
            f"leduc observations carry one index per declared modality {MODALITY_DIMS}, "
            f"got {len(value)}"
        )
    for index, (item, bound) in enumerate(zip(value, MODALITY_DIMS, strict=True)):
        if not 0 <= item < bound:
            raise HookContractError(
                f"leduc observation modality {index} is {item}, outside [0, {bound})"
            )
    return list(value)


def action_map(action_indices: tuple[int, ...]) -> Action:
    """Translate the model's action axis into the current decision's action.

    The model's control axis is :data:`MODEL_ACTION_LABELS` -- fold,
    check-or-call, bet-or-raise -- while the engine's tables are ``(check, bet)``
    with nothing to call and ``(fold, call, raise)`` facing a bet. The
    translation is therefore by meaning: ``call`` is ``check`` at the first table
    and ``call`` at the second, ``raise`` is ``bet`` at the first and ``raise``
    at the second. The index the caller passes is always a position in the
    model's axis, never a position in the engine's table, so the two conventions
    cannot be conflated. The returned action may be one the current table does
    not offer; masking it is the caller's job.
    """
    names = _DECISION.get()
    if not names:
        raise HookContractError(
            "action_map has no decision context: ask for legal_actions (or an "
            "observation) at the current node first"
        )
    if not action_indices:
        raise HookContractError("action_map needs the policy's action indices")
    index = int(action_indices[ACTION_AXIS])
    if not 0 <= index < len(MODEL_ACTION_LABELS):
        raise HookContractError(
            f"action index {index} is outside the model's declared control axis "
            f"{MODEL_ACTION_LABELS}"
        )
    return _engine_action(MODEL_ACTION_LABELS[index], names)


class LeducHooks:
    """Leduc's rule module for the L3 engine."""

    name = "leduc"
    n_players = 2
    rules: Mapping[str, Any] = leduc_rules.LEDUC_RULES

    def __init__(self) -> None:
        self._rank_cache: dict[tuple[str, int, int], Mapping[int, int]] = {}

    # -- setup --------------------------------------------------------------

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        """Shuffle the six-card deck and deal two hands and the board face down."""
        events: list[Event] = []
        state, shuffled = ops.shuffle(state, "deck", "uniform", rng)
        events.extend(shuffled)
        for seat in (0, 1):
            state, dealt = ops.move(state, "deck", f"hand[{seat}]", 1, where="top", face="down")
            events.extend(dealt)
        state, board = ops.move(state, "deck", "board", 1, where="top", face="down")
        events.extend(board)
        return state, events

    # -- the decision loop --------------------------------------------------

    def is_terminal(self, state: State) -> bool:
        """The hand is over once the betting tree reaches a terminal node."""
        return leduc_rules.is_terminal(self._node(state))

    def actor(self, state: State) -> int | None:
        """Return the seat to act at the current node."""
        return leduc_rules.actor(self._node(state))

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        """Return the seat's canonical action table for the current node."""
        node = self._node(state)
        expected = leduc_rules.actor(node)
        if expected is None:
            raise HookContractError(f"leduc node {node} is terminal, so no seat acts")
        if seat != expected:
            raise HookContractError(
                f"leduc node {node} (round {leduc_rules.round_of(node)}, "
                f"{leduc_rules.history(node)}) is seat {expected}'s decision, not seat {seat}'s"
            )
        names = leduc_rules.actions(node)
        _DECISION.set(names)
        return LegalActions(actions=names)

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        """Apply one betting action, moving the node and revealing the board.

        The board card goes face up when the first betting round ends, which is
        the only state change in Leduc that is not a betting action; it is
        recorded as its own event, so replay shows the reveal where it happened.
        """
        node = self._node(state)
        expected = leduc_rules.actor(node)
        if expected is None or seat != expected:
            raise HookContractError(f"seat {seat} cannot act at leduc node {node}")
        name = str(action)
        try:
            following = leduc_rules.successor(node, name)
        except ValueError as exc:
            raise HookContractError(str(exc)) from exc
        state, moved = ops.counter_add(state, NODE, following - node)
        events = list(moved)
        if leduc_rules.round_of(node) == 1 and leduc_rules.round_of(following) == 2:
            state, revealed = ops.reveal(
                state, self._board(state), frozenset(range(self.n_players))
            )
            events.extend(revealed)
        return state, events

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        """Leduc has no engine-driven steps after the deal."""
        return state, []

    # -- settlement and observations ---------------------------------------

    def payoffs(self, state: State) -> Mapping[int, float]:
        """Return both seats' payoffs at the settled node."""
        node = self._node(state)
        if not leduc_rules.is_terminal(node):
            raise HookContractError(f"leduc is not settled at node {node}")
        ranks = self._ranks_for(state.deck)
        cards = (self._card(state, 0), self._card(state, 1))
        payoffs = leduc_rules.terminal_payoffs(node, cards, self._board(state), ranks)
        return {0: payoffs[0], 1: payoffs[1]}

    def observation(self, state: State, player: int) -> Observation:
        """Return one seat's information set: its card and the public state."""
        if player not in (0, 1):
            raise HookContractError(f"leduc has seats (0, 1), got {player}")
        node = self._node(state)
        _DECISION.set(leduc_rules.actions(node))
        ranks = self._ranks_for(state.deck)
        card = self._card(state, player)
        own = ranks[card]
        board_card = self._board(state)
        revealed = board_card in state.face_up
        board_rank = ranks[board_card]
        board_index = board_rank + 1 if revealed else UNSEEN_BOARD
        round_ = leduc_rules.round_of(node)
        settled = leduc_rules.is_terminal(node)
        chips = leduc_rules.contributions(node)
        opponent_action = self._opponent_action(node, player)
        outcome = self._outcome(state, player, node, settled)
        indices = [own, opponent_action, board_index, outcome]
        return Observation(
            player=player,
            visible={
                "round": round_,
                "node": node,
                "history": [*leduc_rules.path(node), *leduc_rules.history(node)],
                "board": self._face(state.deck, board_card) if revealed else None,
                "board_index": board_index,
                "opponent_action": opponent_action,
                "outcome_index": outcome,
                "contributions": [chips[0], chips[1]],
                "to_call": self._to_call(node),
                "actions": list(leduc_rules.actions(node)),
                "actor": leduc_rules.actor(node),
                "settled": settled,
                "phase": self.phase(state),
            },
            private={
                "card": self._face(state.deck, card),
                "card_index": own,
                "pairs_board": bool(revealed and own == board_rank),
                "model_observation_index": model_observation_index(*indices),
                "model_observation_indices": indices,
            },
        )

    def phase(self, state: State) -> str:
        """Return the declared phase the state is in."""
        node = self._node(state)
        if leduc_rules.is_terminal(node):
            return "settle"
        return "deal" if node == 0 else "play"

    def action_map_for(self, state: State) -> Callable[[tuple[int, ...]], Action]:
        """Return a pure decoder for the decision point ``state`` is at."""
        names = leduc_rules.actions(self._node(state))

        def decode(action_indices: tuple[int, ...]) -> Action:
            if not names:
                raise HookContractError("leduc has no actions at a terminal node")
            if not action_indices:
                raise HookContractError("action_map needs the policy's action indices")
            index = int(action_indices[ACTION_AXIS])
            if not 0 <= index < len(MODEL_ACTION_LABELS):
                raise HookContractError(
                    f"action index {index} is outside the model's declared control axis "
                    f"{MODEL_ACTION_LABELS}"
                )
            return _engine_action(MODEL_ACTION_LABELS[index], names)

        return decode

    # -- internals ----------------------------------------------------------

    def _opponent_action(self, node: int, player: int) -> int:
        """Return the declared ``o_m1`` value for this seat at this node.

        The declared likelihood puts ``fold`` on the public states where this
        seat's opponent folded, an action distribution on the opponent's own
        decision states (which the renderer samples) and ``none`` everywhere
        else, so an observation delivered at this seat's own decision carries
        nothing new about the opponent's action.
        """
        folder = leduc_rules.NODES[node].folder
        return OPPONENT_FOLD if folder is not None and folder != player else OPPONENT_NONE

    def _outcome(self, state: State, player: int, node: int, settled: bool) -> int:
        """Return the declared ``o_m3`` value for this seat at this state.

        A live hand is ongoing; at a terminal the payoff is public, and a zero
        payoff at a showdown is the split pot while every other paid value is
        the payoff's own slot in the document's ``C_m3`` order.
        """
        if not settled:
            return OUTCOME_ONGOING
        value = int(self.payoffs(state)[player])
        return OUTCOME_SPLIT if value == 0 else _payoff_outcome(value)

    def _to_call(self, node: int) -> int:
        chips = leduc_rules.contributions(node)
        seat = leduc_rules.actor(node)
        if seat is None:
            return 0
        return max(chips) - chips[seat]

    def _node(self, state: State) -> int:
        node = int(state.counters.get(NODE, 0))
        if not 0 <= node < len(leduc_rules.NODES):
            raise HookContractError(f"leduc node counter {node} is outside the tree")
        return node

    def _card(self, state: State, seat: int) -> int:
        cards = state.zone(f"hand[{seat}]").cards
        if len(cards) != 1:
            raise HookContractError(f"seat {seat} holds {len(cards)} cards, expected 1")
        return int(cards[0])

    def _board(self, state: State) -> int:
        cards = state.zone("board").cards
        if len(cards) != leduc_rules.BOARD_CARDS:
            raise HookContractError(
                f"the board holds {len(cards)} cards, expected {leduc_rules.BOARD_CARDS}"
            )
        return int(cards[0])

    def _face(self, deck: DeckSpec, card: int) -> dict[str, str]:
        return decode.card_attributes(deck, card)

    def _ranks_for(self, deck: DeckSpec) -> Mapping[int, int]:
        key = (deck.name, deck.n_types, deck.n_instances)
        cached = self._rank_cache.get(key)
        if cached is None:
            cached = leduc_rules.rank_keys(deck)
            self._rank_cache[key] = cached
        return cached
