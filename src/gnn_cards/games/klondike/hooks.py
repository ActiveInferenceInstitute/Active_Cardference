"""Single-seat draw-one Klondike with a bounded stock and move horizon."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from enum import IntEnum
from typing import Any

import numpy as np

from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core import ops
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import Event, state_delta
from gnn_cards.core.visibility import visible_instances
from gnn_cards.core.zones import Counters, State, Zone
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.legal import require_legal
from gnn_cards.engine.phases import Phase
from gnn_cards.eval.card_ids import require_french52_layout
from gnn_cards.games.decode import card_faces
from gnn_cards.games.klondike import rules

STOCK = "deck"
WASTE = "waste"
TABLEAU = tuple(f"tableau_{index}" for index in range(1, 8))
COVERED = {column: f"covered_{column}" for column in TABLEAU}
SUIT_NAMES = {"c": "clubs", "d": "diamonds", "h": "hearts", "s": "spades"}
FOUNDATIONS = {suit: f"foundation_{suit}" for suit in SUIT_NAMES}
MOVES = "moves"
REDEALS = "redeals"
STATUS = "status"


class Status(IntEnum):
    PLAYING = 0
    WON = 1
    STALLED = 2
    MOVE_LIMIT = 3


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    require_french52_layout(deck)
    if deck.n_instances != deck.n_types:
        raise HookContractError("klondike requires exactly one copy of each French52 card")
    return (
        Zone(STOCK, visibility="count", cards=tuple(map(int, deck.instances()))),
        Zone(WASTE, visibility="top"),
        *(Zone(zone, visibility="count") for zone in COVERED.values()),
        *(Zone(column, visibility="all") for column in TABLEAU),
        *(Zone(zone, visibility="top") for zone in FOUNDATIONS.values()),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    return (Phase("play", actor="current"), Phase("settle"))


def build_hooks(params: Mapping[str, Any]) -> KlondikeHooks:
    max_redeals = params.get("max_redeals", 2)
    move_limit = params.get("move_limit", 400)
    if isinstance(max_redeals, bool) or not isinstance(max_redeals, int) or max_redeals < 0:
        raise HookContractError("klondike max_redeals must be a non-negative integer")
    if isinstance(move_limit, bool) or not isinstance(move_limit, int) or move_limit < 1:
        raise HookContractError("klondike move_limit must be a positive integer")
    return KlondikeHooks(max_redeals=max_redeals, move_limit=move_limit)


def _foundation_count(state: State) -> int:
    return sum(state.zone(zone).count for zone in FOUNDATIONS.values())


def _stock_action(state: State, max_redeals: int) -> str | None:
    if state.zone(STOCK).count:
        return "draw"
    if state.zone(WASTE).count and state.counters.get(REDEALS) < max_redeals:
        return "redeal"
    return None


def _pile_moves(state: State) -> Iterator[str]:
    deck = state.deck
    tableau = [state.zone(column) for column in TABLEAU]
    foundations = {suit: state.zone(zone) for suit, zone in FOUNDATIONS.items()}
    for source in [*tableau, state.zone(WASTE), *foundations.values()]:
        # Every exposed tableau suffix is already a valid run. The waste and
        # foundations can supply their top card only.
        cards = source.cards if source.id in TABLEAU else source.cards[-1:]
        for count, card in enumerate(reversed(cards), start=1):
            for target in tableau:
                if target.id != source.id and rules.tableau_accepts(deck, card, target.top):
                    yield f"move:{source.id}:{count}:{target.id}"
        if source.top is not None and source.id not in FOUNDATIONS.values():
            for suit, target in foundations.items():
                if rules.foundation_accepts(deck, suit, source.top, target.count):
                    yield f"move:{source.id}:1:{target.id}"


def _zone_label(zone: str) -> str:
    if zone in TABLEAU:
        return f"column {zone.rsplit('_', 1)[1]}"
    if zone == WASTE:
        return "waste"
    return f"{SUIT_NAMES[zone.rsplit('_', 1)[1]]} foundation"


def _action_label(action: str) -> str:
    if action == "draw":
        return "Draw one card"
    if action == "redeal":
        return "Turn waste over to redeal"
    _, source, count, target = action.split(":")
    cards = "one card" if count == "1" else f"{count} cards"
    return f"Move {cards} from {_zone_label(source)} to {_zone_label(target)}"


class KlondikeHooks:
    """Keep face-down cards separate from exposed runs and enforce a finite horizon."""

    name = "klondike"
    n_players = 1

    def __init__(self, *, max_redeals: int, move_limit: int) -> None:
        self.max_redeals = max_redeals
        self.move_limit = move_limit
        self.rules = {"max_redeals": max_redeals, "move_limit": move_limit}

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        state, events = ops.shuffle(state, STOCK, rng=rng)
        for row, exposed in enumerate(TABLEAU):
            state, dealt = ops.deal(state, STOCK, exposed, face="up")
            events.extend(dealt)
            for column in TABLEAU[row + 1:]:
                state, dealt = ops.deal(state, STOCK, COVERED[column])
                events.extend(dealt)
        return state, events

    def phase(self, state: State) -> str:
        return "settle" if self.is_terminal(state) else "play"

    def is_terminal(self, state: State) -> bool:
        return state.counters.get(STATUS) != Status.PLAYING

    def actor(self, state: State) -> int | None:
        return None if self.is_terminal(state) else 0

    def _actions(self, state: State) -> Iterator[str]:
        stock = _stock_action(state, self.max_redeals)
        if stock is not None:
            yield stock
        yield from _pile_moves(state)

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        if self.actor(state) != seat:
            raise HookContractError(f"klondike seat {seat} cannot act in {self.phase(state)}")
        return LegalActions(actions=tuple(self._actions(state)))

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        require_legal(action, self.legal_actions(state, seat), seat=seat, phase=self.phase(state))
        if not isinstance(action, str):
            raise HookContractError("klondike actions must name a legal move")
        redeals = state.counters.get(REDEALS)
        if action == "draw":
            state, events = ops.draw(state, STOCK, WASTE)
        elif action == "redeal":
            state, events = self._redeal(state)
            redeals += 1
        else:
            state, events = self._move(state, action)
        moves = state.counters.get(MOVES) + 1
        return self._record_move(state, events, action, moves, redeals)

    @staticmethod
    def _move(state: State, action: str) -> tuple[State, list[Event]]:
        _, source, count, target = action.split(":")
        face = "up" if target in TABLEAU else "down"
        state, events = ops.move(state, source, target, int(count), face=face)
        if source in TABLEAU and not state.zone(source).count:
            hidden = COVERED[source]
            if state.zone(hidden).count:
                state, flipped = ops.move(state, hidden, source, face="up")
                events.extend(flipped)
        return state, events

    @staticmethod
    def _redeal(state: State) -> tuple[State, list[Event]]:
        # Turn the pile over: its oldest remaining card becomes the next draw.
        events: list[Event] = []
        while state.zone(WASTE).count:
            state, moved = ops.move(state, WASTE, STOCK)
            events.extend(moved)
        return state, events

    def _record_move(
        self, state: State, events: list[Event], action: str, moves: int, redeals: int
    ) -> tuple[State, list[Event]]:
        counters = {**state.counters.values, MOVES: moves, REDEALS: redeals}
        after = state.with_counters(Counters(counters))
        status = Status.PLAYING
        if _foundation_count(after) == after.deck.n_instances:
            status = Status.WON
        elif moves >= self.move_limit:
            status = Status.MOVE_LIMIT
        elif next(self._actions(after), None) is None:
            status = Status.STALLED
        after = after.with_counters(Counters({**counters, STATUS: int(status)}))
        events.append(Event(
            seq=0, op="klondike_move", zone=None, payload={"delta": state_delta(state, after)},
            public={
                "action": action, "label": _action_label(action), "status": status.name.lower(),
            },
            private={},
        ))
        return after, events

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        raise HookContractError("klondike has no automatic decision phase")

    def payoffs(self, state: State) -> Mapping[int, float]:
        if not self.is_terminal(state):
            raise HookContractError("klondike payoffs require a completed deal")
        return {0: float(state.counters.get(STATUS) == Status.WON)}

    def observation(self, state: State, player: int) -> Observation:
        def faces(zone: str) -> list[dict[str, str]]:
            return card_faces(state.deck, visible_instances(state, zone, player))

        tableau = [
            {"face_up": faces(column), "face_down_count": state.zone(COVERED[column]).count}
            for column in TABLEAU
        ]
        foundations: dict[str, dict[str, Any]] = {}
        for suit, zone in FOUNDATIONS.items():
            exposed = faces(zone)
            foundations[suit] = {"top": exposed[0] if exposed else None,
                                 "count": state.zone(zone).count}
        actions = () if self.is_terminal(state) else self._actions(state)
        return Observation(
            player,
            visible={
                "phase": self.phase(state),
                "actor": self.actor(state),
                "tableau": tableau,
                "foundations": foundations,
                "stock_count": state.zone(STOCK).count,
                "waste": faces(WASTE),
                "waste_count": state.zone(WASTE).count,
                "redeals_remaining": self.max_redeals - state.counters.get(REDEALS),
                "moves": state.counters.get(MOVES),
                "move_limit": self.move_limit,
                "foundation_count": _foundation_count(state),
                "status": Status(state.counters.get(STATUS)).name.lower(),
                "action_labels": {action: _action_label(action) for action in actions},
            },
            private={"hand": []},
        )
