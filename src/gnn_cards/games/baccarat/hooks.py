"""Baccarat's engine hooks and its AIF/GNN binding surface.

One episode is one coup. The shoe is shuffled at setup, every seat places one
bet (the only decision the game offers, and it is placed *before* the cards are
dealt), the hook deals the coup one card per step in Punto Banco order --
player, banker, player, banker, then the third cards the tableau calls for --
and settlement pays each seat's bet. The rule core in
:mod:`gnn_cards.games.baccarat.rules` is the fast path; this module is the
correctness path, and the two must agree: ``tests/games/test_baccarat_game.py``
plays engine episodes and resolves the same shoes through the rule core.

Observation contract for the AIF layer, as the declared document
``gnn_cards/gnn/templates/baccarat_aif_p1.gnn.md`` states it: **one** modality,
:data:`MODALITY_DIMS` -- the settlement of the seat's own bet, ``o_m0[6]``.
``model_observation_indices`` carries the single index, and
``model_observation_index`` is the same value (with one axis the joint index and
the per-axis index coincide). ``observation_encoder`` returns the list and
refuses anything that is not exactly one index inside the declared axis.

Settlement values, in the document's ``C_m0`` order: ``0`` ongoing (the seat's
observation while it places its bet, because the coup is not resolved), ``1``
lose, ``2`` push (the coup tied and the seat bet banker or player), ``3`` the
banker bet pays ``0.95``, ``4`` the player bet pays ``1.00``, ``5`` the tie bet
pays ``8.00``.

``action_map`` translates the model's control axis :data:`MODEL_ACTION_LABELS`
-- banker, player, tie -- by *meaning* rather than by position, against the table
the decision actually offers. The two orders coincide today; writing the
translation by name means a later reordering of either side cannot silently
change which bet a policy index means.

The engine's card source is the shuffled shoe's *bottom*, which is the first
element of the shuffled stack: dealing from there reads the coup in the same
order the rule core reads a shuffled list, so the two paths see the same cards
in the same positions.
"""

from __future__ import annotations

from collections.abc import Mapping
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
from gnn_cards.games.baccarat import rules as baccarat_rules

__all__ = [
    "ACTION_AXIS",
    "BANKER_HAND",
    "BET",
    "BETS_PLACED",
    "COUP",
    "DEALT",
    "DEFAULT_PLAYERS",
    "HAND_ZONES",
    "MAX_HAND_CARDS",
    "MODALITY_DIMS",
    "MODEL_ACTION_LABELS",
    "MODEL_OBSERVATION_SPACE",
    "PLAYER_HAND",
    "SETTLEMENT_BANKER_PAYS",
    "SETTLEMENT_LOSE",
    "SETTLEMENT_ONGOING",
    "SETTLEMENT_PLAYER_PAYS",
    "SETTLEMENT_PUSH",
    "SETTLEMENT_TIE_PAYS",
    "SETTLEMENT_VALUES",
    "SHOE",
    "BaccaratHooks",
    "action_map",
    "build_hooks",
    "model_observation_index",
    "model_observation_indices",
    "observation_encoder",
    "phases",
    "settlement_index",
    "zones",
]

DEFAULT_PLAYERS: Final[int] = 2
ACTION_AXIS: Final[int] = -1

SHOE: Final[str] = "shoe"
PLAYER_HAND: Final[str] = "player"
BANKER_HAND: Final[str] = "banker"
#: Deal order: player, banker, player, banker.
HAND_ZONES: Final[tuple[str, str, str, str]] = (
    PLAYER_HAND,
    BANKER_HAND,
    PLAYER_HAND,
    BANKER_HAND,
)
MAX_HAND_CARDS: Final[int] = 3

#: State keys. ``bet[seat]`` stores the bet's index in :data:`MODEL_ACTION_LABELS`
#: plus one, so an unset bet and the banker bet (index 0) stay distinguishable.
BET: Final[str] = "bet"
BETS_PLACED: Final[str] = "bets_placed"
DEALT: Final[str] = "dealt"
COUP: Final[str] = "coup"

#: The declared observation modalities of the baccarat agent file: settlement.
MODALITY_DIMS: Final[tuple[int, ...]] = (6,)
MODEL_OBSERVATION_SPACE: Final[int] = MODALITY_DIMS[0]

SETTLEMENT_VALUES: Final[int] = MODALITY_DIMS[0]
SETTLEMENT_ONGOING: Final[int] = 0
SETTLEMENT_LOSE: Final[int] = 1
SETTLEMENT_PUSH: Final[int] = 2
SETTLEMENT_BANKER_PAYS: Final[int] = 3
SETTLEMENT_PLAYER_PAYS: Final[int] = 4
SETTLEMENT_TIE_PAYS: Final[int] = 5

#: The declared control axis of the agent file, in the document's order.
MODEL_ACTION_LABELS: Final[tuple[str, ...]] = baccarat_rules.BETS

_DECISION: ContextVar[tuple[str, ...] | None] = ContextVar("baccarat_bet_table", default=None)


def model_observation_index(settlement: int) -> int:
    """Return the observation index over the one declared modality."""
    if not 0 <= settlement < SETTLEMENT_VALUES:
        raise ValueError(
            f"baccarat settlement is {settlement}, outside [0, {SETTLEMENT_VALUES})"
        )
    return settlement


def model_observation_indices(settlement: int) -> list[int]:
    """Return one observation index per declared modality: the settlement."""
    return [model_observation_index(settlement)]


def settlement_index(bet: str, result: str | None) -> int:
    """Return the declared settlement of ``bet``, or ongoing while it is unknown.

    ``result`` is the resolved coup (``banker``, ``player`` or ``tie``), or
    ``None`` while the coup is still unresolved, when every bet's settlement is
    :data:`SETTLEMENT_ONGOING`.
    """
    if bet not in baccarat_rules.BETS:
        raise ValueError(f"bet must be one of {baccarat_rules.BETS}, got {bet!r}")
    if result is None:
        return SETTLEMENT_ONGOING
    if result not in baccarat_rules.BETS:
        raise ValueError(f"result must be one of {baccarat_rules.BETS}, got {result!r}")
    if result == baccarat_rules.TIE:
        return SETTLEMENT_TIE_PAYS if bet == baccarat_rules.TIE else SETTLEMENT_PUSH
    if bet != result:
        return SETTLEMENT_LOSE
    return (
        SETTLEMENT_BANKER_PAYS
        if bet == baccarat_rules.BANKER
        else SETTLEMENT_PLAYER_PAYS
    )


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare baccarat's zones: the shoe and the two face-up coup hands."""
    del params
    instances = tuple(int(instance) for instance in deck.instances())
    return (
        Zone(
            id=SHOE,
            ordering="stack",
            visibility="none",
            cards=instances,
            capacity=len(instances),
        ),
        Zone(
            id=PLAYER_HAND,
            ordering="stack",
            visibility="all",
            capacity=MAX_HAND_CARDS,
        ),
        Zone(
            id=BANKER_HAND,
            ordering="stack",
            visibility="all",
            capacity=MAX_HAND_CARDS,
        ),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare baccarat's phases: the bet, the deal, then settlement."""
    del params
    return (
        Phase(name="bet", actor="each_seat"),
        Phase(name="deal", ops=("deal",)),
        Phase(name="settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> BaccaratHooks:
    """Build baccarat's hooks (the declared rules live in the rule core)."""
    del params
    return BaccaratHooks()


def observation_encoder(obs: Observation, legal: LegalActions) -> list[int]:
    """Return one observation index per declared modality, and refuse anything else.

    The declared model has the single modality :data:`MODALITY_DIMS`. A list of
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
            "baccarat observations carry no integer list 'model_observation_indices'"
        )
    if len(value) != len(MODALITY_DIMS):
        raise HookContractError(
            f"baccarat observations carry one index per declared modality "
            f"{MODALITY_DIMS}, got {len(value)}"
        )
    for index, (item, bound) in enumerate(zip(value, MODALITY_DIMS, strict=True)):
        if not 0 <= item < bound:
            raise HookContractError(
                f"baccarat observation modality {index} is {item}, outside [0, {bound})"
            )
    return list(value)


def action_map(action_indices: tuple[int, ...]) -> Action:
    """Translate the model's bet axis into the bet the current table offers.

    The model's control axis is :data:`MODEL_ACTION_LABELS` -- banker, player,
    tie -- and the engine's bet table is those same three bets, so the
    translation is by name rather than by position: a later reordering of either
    side cannot silently change which bet an index means. Without a decision
    context there is nothing to translate against, and that is an error rather
    than a guess.
    """
    names = _DECISION.get()
    if not names:
        raise HookContractError(
            "action_map has no decision context: ask for legal_actions (or an "
            "observation) at the bet first"
        )
    if not action_indices:
        raise HookContractError("action_map needs the policy's action indices")
    index = int(action_indices[ACTION_AXIS])
    if not 0 <= index < len(MODEL_ACTION_LABELS):
        raise HookContractError(
            f"action index {index} is outside the model's declared control axis "
            f"{MODEL_ACTION_LABELS}"
        )
    bet = MODEL_ACTION_LABELS[index]
    if bet not in names:
        raise HookContractError(
            f"baccarat's table {names} does not offer the {bet} bet this policy index means"
        )
    return bet


class BaccaratHooks:
    """Baccarat's rule module for the L3 engine."""

    name = "baccarat"
    n_players = DEFAULT_PLAYERS
    rules: Mapping[str, Any] = baccarat_rules.BACCARAT_RULES

    # -- setup --------------------------------------------------------------

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        """Shuffle the eight-deck shoe; the coup is dealt once every seat has bet."""
        del deal_id
        state, events = ops.shuffle(state, SHOE, "uniform", rng)
        return state, list(events)

    # -- the decision loop --------------------------------------------------

    def is_terminal(self, state: State) -> bool:
        """The coup is over once it has been resolved."""
        return self._resolved(state)

    def actor(self, state: State) -> int | None:
        """Return the seat whose bet is next, or ``None`` while the coup runs itself."""
        return self._next_seat(state)

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        """Return the bet table for the seat whose bet is next."""
        expected = self._next_seat(state)
        if expected is None:
            raise HookContractError("baccarat's coup resolves by rule, so no seat bets now")
        if seat != expected:
            raise HookContractError(f"baccarat is seat {expected}'s bet, not seat {seat}'s")
        names = baccarat_rules.BETS
        _DECISION.set(names)
        return LegalActions(actions=names)

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        """Record one seat's bet; the deal starts once every seat has bet."""
        del rng
        expected = self._next_seat(state)
        if expected is None or seat != expected:
            raise HookContractError(f"seat {seat} cannot bet in this state")
        name = str(action)
        if name not in baccarat_rules.BETS:
            raise HookContractError(
                f"seat {seat} bet {name!r}, not one of {baccarat_rules.BETS}"
            )
        state, stored = ops.counter_add(
            state, f"{BET}[{seat}]", baccarat_rules.BETS.index(name) + 1
        )
        state, counted = ops.counter_add(state, BETS_PLACED, 1)
        return state, [*stored, *counted]

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        """Deal one card of the coup, or resolve it once the tableau is done."""
        del rng
        if self._resolved(state):
            return state, []
        dealt = self._dealt(state)
        if dealt < 4:
            return self._draw(state, HAND_ZONES[dealt])
        player_total, banker_total = self._totals(state)
        if dealt == 4 and not self._natural(state):
            if baccarat_rules.player_draws(player_total, natural=False):
                return self._draw(state, PLAYER_HAND)
            if banker_total <= baccarat_rules.BANKER_DRAWS_THROUGH:
                return self._draw(state, BANKER_HAND)
        elif (
            dealt == 5
            and len(self._hand(state, PLAYER_HAND)) == 3
            and baccarat_rules.banker_draws(banker_total, self._third_value(state))
        ):
            return self._draw(state, BANKER_HAND)
        return self._resolve(state)

    # -- settlement and observations ---------------------------------------

    def payoffs(self, state: State) -> Mapping[int, float]:
        """Return every seat's payoff at the settled coup."""
        if not self._resolved(state):
            raise HookContractError("baccarat's coup is not resolved yet")
        result = self._outcome(state)
        return {
            seat: baccarat_rules.payoff(self._bet(state, seat), result)
            for seat in range(self.n_players)
        }

    def observation(self, state: State, player: int) -> Observation:
        """Return one seat's information set: the public coup and its settlement.

        While the coup is unresolved the seat's settlement is *ongoing*, which is
        what it sees when it places its bet; once the coup is resolved the
        settlement names the payout of the seat's own bet.
        """
        if not 0 <= player < self.n_players:
            raise HookContractError(
                f"baccarat has seats (0, {self.n_players - 1}), got {player}"
            )
        resolved = self._resolved(state)
        result = self._outcome(state) if resolved else None
        bet = self._bet_value(state, player)
        settlement = (
            settlement_index(self._bet(state, player), result)
            if resolved
            else SETTLEMENT_ONGOING
        )
        next_seat = self._next_seat(state)
        names = baccarat_rules.BETS if next_seat == player else ()
        _DECISION.set(names)
        player_cards = self._hand(state, PLAYER_HAND)
        banker_cards = self._hand(state, BANKER_HAND)
        player_total, banker_total = self._totals(state)
        payout: float | None = None
        if result is not None:
            payout = baccarat_rules.payoff(self._bet(state, player), result)
        return Observation(
            player=player,
            visible={
                "phase": self.phase(state),
                "cards": {
                    PLAYER_HAND: decode.card_faces(state.deck, player_cards),
                    BANKER_HAND: decode.card_faces(state.deck, banker_cards),
                },
                "player_total": player_total if len(player_cards) >= 2 else None,
                "banker_total": banker_total if len(banker_cards) >= 2 else None,
                "natural": self._natural(state),
                "outcome": result,
                "settlement_index": settlement,
                "bet": bet,
                "actor": next_seat,
                "actions": list(names),
                "resolved": resolved,
            },
            private={
                "bet": bet,
                "payout": payout,
                "model_observation_index": model_observation_index(settlement),
                "model_observation_indices": model_observation_indices(settlement),
            },
        )

    def phase(self, state: State) -> str:
        """Return the declared phase the state is in."""
        if self._resolved(state):
            return "settle"
        return "bet" if self._next_seat(state) is not None else "deal"

    # -- internals ----------------------------------------------------------

    def _draw(self, state: State, hand: str) -> tuple[State, list[Event]]:
        """Move the shoe's next card into ``hand`` face up and count it."""
        state, moved = ops.move(state, SHOE, hand, 1, where="bottom", face="up")
        state, counted = ops.counter_add(state, DEALT, 1)
        return state, [*moved, *counted]

    def _resolve(self, state: State) -> tuple[State, list[Event]]:
        """Mark the coup resolved; the orchestrator then asks for the payoffs."""
        state, events = ops.counter_add(state, COUP, 1)
        return state, list(events)

    def _bets_placed(self, state: State) -> int:
        return int(state.counters.get(BETS_PLACED))

    def _next_seat(self, state: State) -> int | None:
        """Return the seat whose bet is next, or ``None`` once every seat has bet."""
        placed = self._bets_placed(state)
        if self._resolved(state) or placed >= self.n_players:
            return None
        return placed

    def _dealt(self, state: State) -> int:
        return int(state.counters.get(DEALT))

    def _resolved(self, state: State) -> bool:
        return int(state.counters.get(COUP)) > 0

    def _bet_value(self, state: State, seat: int) -> str | None:
        stored = int(state.counters.get(f"{BET}[{seat}]"))
        return None if stored == 0 else baccarat_rules.BETS[stored - 1]

    def _bet(self, state: State, seat: int) -> str:
        bet = self._bet_value(state, seat)
        if bet is None:
            raise HookContractError(f"seat {seat} has not bet yet")
        return bet

    def _hand(self, state: State, hand: str) -> tuple[int, ...]:
        return tuple(int(card) for card in state.zones[hand].cards)

    def _totals(self, state: State) -> tuple[int, int]:
        """Return the player's and banker's current totals, summing modulo ten."""
        return (
            baccarat_rules.hand_total(state.deck, self._hand(state, PLAYER_HAND)),
            baccarat_rules.hand_total(state.deck, self._hand(state, BANKER_HAND)),
        )

    def _natural(self, state: State) -> bool:
        """Return whether either two-card hand is a natural (a total of 8 or 9)."""
        return bool(
            baccarat_rules.is_natural(state.deck, self._hand(state, PLAYER_HAND))
            or baccarat_rules.is_natural(state.deck, self._hand(state, BANKER_HAND))
        )

    def _third_value(self, state: State) -> int:
        """Return the player's third-card value, which the banker's tableau reads."""
        third = self._hand(state, PLAYER_HAND)[-1]
        return baccarat_rules.hand_total(state.deck, (third,))

    def _outcome(self, state: State) -> str:
        player_total, banker_total = self._totals(state)
        return baccarat_rules.outcome(player_total, banker_total)
