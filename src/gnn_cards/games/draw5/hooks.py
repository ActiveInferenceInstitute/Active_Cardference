"""Play a replayable heads-up fixed-limit five-card draw hand."""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum
from typing import Any

import numpy as np

from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core import ops
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import Event, state_delta
from gnn_cards.core.visibility import public_instances, visible_instances
from gnn_cards.core.zones import Counters, State, Zone
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.legal import require_legal
from gnn_cards.engine.phases import Phase
from gnn_cards.eval.card_ids import require_french52_layout
from gnn_cards.games.decode import card_faces
from gnn_cards.games.draw5 import rules

STOCK = "deck"
MUCK = "muck"
HANDS = ("hand[0]", "hand[1]")
PAID = ("paid[0]", "paid[1]")
DREW = ("drew[0]", "drew[1]")
SEATS = (0, 1)
STAGE = "stage"
ACTOR = "actor"
CHECKED = "checked"
RAISED = "raised"
FOLDED = "folded"


class Stage(IntEnum):
    FIRST_BET = 0
    DRAW = 1
    FINAL_BET = 2
    SHOWDOWN = 3
    SETTLE = 4


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare a single complete French52 deck, two hands, and the hidden muck."""
    del params
    require_french52_layout(deck)
    if deck.n_instances != deck.n_types:
        raise HookContractError("draw5 requires exactly one copy of each French52 card")
    hands = tuple(
        Zone(hand, owner=seat, visibility="owner", capacity=rules.HAND_SIZE)
        for seat, hand in enumerate(HANDS)
    )
    stock = Zone(STOCK, cards=tuple(map(int, deck.instances())))
    return stock, *hands, Zone(MUCK, visibility="count")


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare the opening deal, three decision rounds, showdown, and settlement."""
    del params
    return (
        Phase("deal", ops=("shuffle", "deal")),
        Phase("first_bet", actor="each_seat"),
        Phase("draw", actor="each_seat", ops=("move", "deal")),
        Phase("final_bet", actor="each_seat"),
        Phase("showdown", ops=("reveal",)),
        Phase("settle", hook="payoffs"),
    )


def _positive_int(params: Mapping[str, Any], name: str, default: int) -> int:
    value = params.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise HookContractError(f"draw5 {name} must be a positive integer")
    return value


def build_hooks(params: Mapping[str, Any]) -> DrawFiveHooks:
    """Build hooks for the stakes declared by the game."""
    return DrawFiveHooks(
        ante=_positive_int(params, "ante", 1),
        first_bet=_positive_int(params, "first_bet", 2),
        final_bet=_positive_int(params, "final_bet", 4),
    )


def _record(
    state: State,
    op: str,
    counters: Mapping[str, int],
    *,
    public: Mapping[str, Any],
    private: Mapping[int, Mapping[str, Any]] | None = None,
) -> tuple[State, list[Event]]:
    after = state.with_counters(Counters({**state.counters.values, **counters}))
    event = Event(
        seq=0,
        op=op,
        zone=None,
        payload={"delta": state_delta(state, after)},
        public=public,
        private=private or {},
    )
    return after, [event]


class DrawFiveHooks:
    """Heads-up draw with an ante, two betting rounds and one draw per seat."""

    name = "draw5"
    n_players = 2

    def __init__(self, *, ante: int, first_bet: int, final_bet: int) -> None:
        self.ante = ante
        self.first_bet = first_bet
        self.final_bet = final_bet
        self.rules = {"ante": ante, "first_bet": first_bet, "final_bet": final_bet}

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        del deal_id
        state, events = ops.shuffle(state, STOCK, rng=rng)
        for _ in range(rules.HAND_SIZE):
            for hand in HANDS:
                state, dealt = ops.deal(state, STOCK, hand)
                events.extend(dealt)
        state, ante = _record(
            state, "ante", dict.fromkeys(PAID, self.ante), public={"ante": self.ante}
        )
        return state, [*events, *ante]

    def phase(self, state: State) -> str:
        return Stage(state.counters.get(STAGE)).name.lower()

    def is_terminal(self, state: State) -> bool:
        return state.counters.get(STAGE) == Stage.SETTLE

    def actor(self, state: State) -> int | None:
        return state.counters.get(ACTOR) if state.counters.get(STAGE) < Stage.SHOWDOWN else None

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        if self.actor(state) != seat:
            raise HookContractError(f"draw5 seat {seat} cannot act in {self.phase(state)}")
        if state.counters.get(STAGE) == Stage.DRAW:
            return LegalActions(actions=rules.DRAW_MASKS)
        raised = bool(state.counters.get(RAISED))
        return LegalActions(actions=rules.betting_actions(self._to_call(state, seat), raised))

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        del rng
        require_legal(action, self.legal_actions(state, seat), seat=seat, phase=self.phase(state))
        stage = Stage(state.counters.get(STAGE))
        if stage == Stage.DRAW:
            if isinstance(action, bool) or not isinstance(action, int):
                raise HookContractError("draw5 draw actions must be integer discard masks")
            return self._draw(state, seat, action)
        return self._bet(state, stage, seat, action)

    def _bet(
        self, state: State, stage: Stage, seat: int, action: Action
    ) -> tuple[State, list[Event]]:
        stake = self.first_bet if stage == Stage.FIRST_BET else self.final_bet
        other = 1 - seat
        counters = {ACTOR: other}
        if action == "fold":
            counters.update({STAGE: int(Stage.SETTLE), FOLDED: seat})
        elif action == "call" or (action == "check" and state.counters.get(CHECKED)):
            counters.update({STAGE: int(stage) + 1, ACTOR: 0, CHECKED: 0, RAISED: 0})
        elif action == "check":
            counters[CHECKED] = 1
        elif action == "raise":
            counters[RAISED] = 1
        if action in ("bet", "call", "raise"):
            amount = self._to_call(state, seat) + (stake if action in ("bet", "raise") else 0)
            counters[PAID[seat]] = state.counters.get(PAID[seat]) + amount
        return _record(state, "betting", counters, public={"seat": seat, "action": action})

    def _draw(self, state: State, seat: int, mask: int) -> tuple[State, list[Event]]:
        hand = HANDS[seat]
        positions = [index for index in range(rules.HAND_SIZE) if mask & (1 << index)]
        cards = tuple(state.zone(hand).cards[index] for index in positions)
        events: list[Event] = []
        for card in cards:
            state, moved = ops.move(state, hand, MUCK, where="card", card=card)
            events.extend(moved)
        if cards:
            state, dealt = ops.deal(state, STOCK, hand, len(cards))
            events.extend(dealt)
        counters = {DREW[seat]: len(cards), ACTOR: 1 - seat}
        if seat == 1:
            counters[STAGE] = int(Stage.FINAL_BET)
        state, draw = _record(
            state,
            "draw",
            counters,
            public={"seat": seat, "draw_count": len(cards)},
            private={seat: {"discard_positions": positions}},
        )
        return state, [*events, *draw]

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        del rng
        if state.counters.get(STAGE) != Stage.SHOWDOWN:
            raise HookContractError(f"draw5 cannot auto-step in {self.phase(state)}")
        state, first = ops.reveal(state, HANDS[0], SEATS)
        state, second = ops.reveal(state, HANDS[1], SEATS)
        state, finished = _record(state, "showdown", {STAGE: int(Stage.SETTLE)}, public={})
        return state, [*first, *second, *finished]

    def payoffs(self, state: State) -> Mapping[int, float]:
        if not self.is_terminal(state):
            raise HookContractError("draw5 hand is still in progress")
        folded = state.counters.get(FOLDED, -1)
        winner: int | None
        if folded >= 0:
            winner = 1 - folded
        else:
            winner = rules.showdown_winner((state.zone(HANDS[0]).cards, state.zone(HANDS[1]).cards))
        return rules.net_payoffs(self._contributions(state), winner)

    def observation(self, state: State, player: int) -> Observation:
        if player not in SEATS:
            raise HookContractError(f"draw5 has seats {SEATS}, got {player}")
        stage = Stage(state.counters.get(STAGE))
        counts = {
            seat: state.counters.values[DREW[seat]]
            for seat in SEATS
            if DREW[seat] in state.counters.values
        }
        to_call = self._to_call(state, player) if stage in (Stage.FIRST_BET, Stage.FINAL_BET) else 0
        return Observation(
            player=player,
            visible={
                "phase": self.phase(state),
                "actor": self.actor(state),
                "contributions": self._contributions(state),
                "to_call": to_call,
                "draw_counts": counts,
                "shown_hands": {
                    seat: card_faces(state.deck, public_instances(state, hand))
                    for seat, hand in enumerate(HANDS)
                },
            },
            private={
                "hand": card_faces(state.deck, visible_instances(state, HANDS[player], player))
            },
        )

    @staticmethod
    def _contributions(state: State) -> tuple[int, int]:
        return state.counters.get(PAID[0]), state.counters.get(PAID[1])

    @staticmethod
    def _to_call(state: State, seat: int) -> int:
        return max(0, state.counters.get(PAID[1 - seat]) - state.counters.get(PAID[seat]))
