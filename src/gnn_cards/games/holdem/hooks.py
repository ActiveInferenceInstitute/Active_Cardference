"""Replayable heads-up fixed-limit Texas Hold'em through the shared engine."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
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
from gnn_cards.games.holdem import rules

STOCK = "deck"
BOARD = "board"
BURN = "burn"
HANDS = ("hand[0]", "hand[1]")
SEATS = (0, 1)
STREET = "street"
ACTOR = "actor"
PAID = ("paid[0]", "paid[1]")
STREET_PAID = ("street_paid[0]", "street_paid[1]")
RAISES = "raises"
ACTIONS = "actions"
FOLDED = "folded"
NO_SEAT = -1
HOLE_CARDS = 2
BOARD_CARDS = 5


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3
    SETTLE = 4


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare the stock, concealed burns, public board, and private hole cards."""
    del params
    require_french52_layout(deck)
    if deck.n_instances != deck.n_types:
        raise HookContractError("holdem requires one copy of each French52 card")
    hands = tuple(
        Zone(hand, owner=seat, visibility="owner", capacity=HOLE_CARDS)
        for seat, hand in enumerate(HANDS)
    )
    return (
        Zone(STOCK, cards=tuple(map(int, deck.instances()))),
        Zone(BURN, visibility="count", capacity=3),
        Zone(BOARD, visibility="all", capacity=BOARD_CARDS),
        *hands,
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare the opening deal, four betting streets, and terminal phases."""
    del params
    betting = tuple(
        Phase(street.name.lower(), actor="each_seat")
        for street in (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER)
    )
    return (
        Phase("deal", ops=("shuffle", "deal")),
        *betting,
        Phase("showdown", ops=("reveal",)),
        Phase("settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> HoldemHooks:
    """Build hooks from the flat rule declaration."""
    settings = rules.LimitRules(
        button=params.get("button", 0),
        small_blind=params.get("small_blind", 1),
        big_blind=params.get("big_blind", 2),
        big_bet=params.get("big_bet", 4),
        max_raises=params.get("max_raises", 3),
    )
    return HoldemHooks(settings)


def _round_counters(round_: rules.BettingRound) -> dict[str, int]:
    return {
        ACTOR: NO_SEAT if round_.actor is None else round_.actor,
        STREET_PAID[0]: round_.paid[0],
        STREET_PAID[1]: round_.paid[1],
        RAISES: round_.raises,
        ACTIONS: round_.actions,
    }


def _record(
    state: State, op: str, counters: Mapping[str, int], public: Mapping[str, Any]
) -> tuple[State, list[Event]]:
    after = state.with_counters(Counters({**state.counters.values, **counters}))
    event = Event(
        seq=0,
        op=op,
        zone=None,
        payload={"delta": state_delta(state, after)},
        public=public,
        private={},
    )
    return after, [event]


class HoldemHooks:
    """Drive blinds, four betting streets and final showdown for two seats."""

    name = "holdem"
    n_players = 2

    def __init__(self, settings: rules.LimitRules) -> None:
        self.settings = settings
        self.rules = asdict(settings)

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        del deal_id
        button = self.settings.button
        small, big = self.settings.small_blind, self.settings.big_blind
        paid = (small, big) if button == 0 else (big, small)
        counters = {
            **_round_counters(rules.BettingRound(actor=button, paid=paid)),
            PAID[0]: paid[0],
            PAID[1]: paid[1],
        }
        state, events = _record(
            state, "blinds", counters, {"button": button, "contributions": list(paid)}
        )
        state, shuffled = ops.shuffle(state, STOCK, rng=rng)
        events.extend(shuffled)
        for _ in range(HOLE_CARDS):
            for seat in (self.settings.big_blind_seat, button):
                state, dealt = ops.deal(state, STOCK, HANDS[seat])
                events.extend(dealt)
        return state, events

    def phase(self, state: State) -> str:
        street = self._street(state)
        if street == Street.RIVER and self.actor(state) is None:
            return "showdown"
        return street.name.lower()

    def is_terminal(self, state: State) -> bool:
        return self._street(state) == Street.SETTLE

    def actor(self, state: State) -> int | None:
        actor = state.counters.get(ACTOR, NO_SEAT)
        return None if actor == NO_SEAT else actor

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        if isinstance(seat, bool) or self.actor(state) != seat:
            raise HookContractError(f"holdem seat {seat} cannot act in {self.phase(state)}")
        return LegalActions(self._round(state).legal_actions(self.settings.max_raises))

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        del rng
        phase = self.phase(state)
        require_legal(action, self.legal_actions(state, seat), seat=seat, phase=phase)
        street = self._street(state)
        round_ = self._round(state)
        updated = round_.play(
            action,
            bet_size=self._bet_size(street),
            max_raises=self.settings.max_raises,
            preflop=street == Street.PREFLOP,
        )
        wager = updated.paid[seat] - round_.paid[seat]
        counters = _round_counters(updated)
        counters[PAID[seat]] = state.counters.get(PAID[seat]) + wager
        if action == "fold":
            counters.update({STREET: int(Street.SETTLE), FOLDED: seat})
        return _record(
            state,
            "betting",
            counters,
            {"seat": seat, "phase": phase, "action": action, "amount": wager},
        )

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        del rng
        if self.actor(state) is not None or self.is_terminal(state):
            raise HookContractError(f"holdem cannot auto-step in {self.phase(state)}")
        street = self._street(state)
        if street == Street.RIVER:
            state, first = ops.reveal(state, HANDS[0], SEATS)
            state, second = ops.reveal(state, HANDS[1], SEATS)
            state, finished = _record(
                state, "showdown", {STREET: int(Street.SETTLE)}, {"phase": "showdown"}
            )
            return state, [*first, *second, *finished]

        following = Street(street + 1)
        state, events = ops.burn(state, STOCK, BURN)
        for _ in range(3 if following == Street.FLOP else 1):
            state, dealt = ops.deal(state, STOCK, BOARD, face="up")
            events.extend(dealt)
        counters = {
            **_round_counters(rules.BettingRound(actor=self.settings.big_blind_seat)),
            STREET: int(following),
        }
        state, opened = _record(state, "street", counters, {"phase": following.name.lower()})
        return state, [*events, *opened]

    def payoffs(self, state: State) -> Mapping[int, float]:
        if not self.is_terminal(state):
            raise HookContractError("holdem hand is still in progress")
        folded = state.counters.get(FOLDED, NO_SEAT)
        winner: int | None
        if folded == NO_SEAT:
            winner = rules.showdown_winner(
                state.zone(HANDS[0]).cards, state.zone(HANDS[1]).cards, state.zone(BOARD).cards
            )
        else:
            winner = 1 - folded
        return rules.net_payoffs(self._contributions(state), winner)

    def observation(self, state: State, player: int) -> Observation:
        if isinstance(player, bool) or player not in SEATS:
            raise HookContractError(f"holdem has seats {SEATS}, got {player}")
        deck = state.deck
        round_ = self._round(state)
        return Observation(
            player=player,
            visible={
                "phase": self.phase(state),
                "actor": self.actor(state),
                "button": self.settings.button,
                "board": card_faces(deck, public_instances(state, BOARD)),
                "contributions": self._contributions(state),
                "to_call": 0 if round_.actor is None else round_.to_call(player),
                "settled": self.is_terminal(state),
                "shown_hands": {
                    seat: card_faces(deck, public_instances(state, hand))
                    for seat, hand in enumerate(HANDS)
                },
            },
            private={"hand": card_faces(deck, visible_instances(state, HANDS[player], player))},
        )

    @staticmethod
    def _street(state: State) -> Street:
        return Street(state.counters.get(STREET))

    @staticmethod
    def _contributions(state: State) -> tuple[int, int]:
        return state.counters.get(PAID[0]), state.counters.get(PAID[1])

    def _round(self, state: State) -> rules.BettingRound:
        return rules.BettingRound(
            actor=self.actor(state),
            paid=(state.counters.get(STREET_PAID[0]), state.counters.get(STREET_PAID[1])),
            raises=state.counters.get(RAISES),
            actions=state.counters.get(ACTIONS),
        )

    def _bet_size(self, street: Street) -> int:
        if street in (Street.TURN, Street.RIVER):
            return self.settings.big_bet
        return self.settings.big_blind
