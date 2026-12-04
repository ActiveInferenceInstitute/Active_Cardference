"""Replayable 108-card UNO with explicit wild colors and private draws."""

from __future__ import annotations

from collections.abc import Mapping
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
from gnn_cards.games.decode import card_attributes, card_faces
from gnn_cards.games.uno import rules

STOCK = "deck"
DISCARD = "discard"
ACTOR = "actor"
COLOR = "color"
DIRECTION = "direction"
AFTER_DRAW = "after_draw"
TURNS = "turns"
BLOCKED = "blocked"
SETTLED = "settled"
WINNER = "winner"
NO_SEAT = -1


def _hand(seat: int) -> str:
    return f"hand[{seat}]"


def _colors(deck: DeckSpec) -> tuple[str, ...]:
    return tuple(str(color) for color in deck.attributes["color"] if color != "wild")


def _record(
    state: State, op: str, updates: Mapping[str, int], public: Mapping[str, Any]
) -> tuple[State, list[Event]]:
    after = state.with_counters(Counters({**state.counters.values, **updates}))
    return after, [Event(0, op, None, {"delta": state_delta(state, after)}, public, {})]


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare private hands, a count-only stock, and the public discard top."""
    players = params.get("n_players", rules.DEFAULT_PLAYERS)
    rules.validate_players(players)
    if set(deck.attributes) != {"color", "value"} or deck.n_instances != 108:
        raise HookContractError("uno requires its 108-card color and value deck")
    return (
        Zone(STOCK, visibility="count", cards=tuple(map(int, deck.instances()))),
        Zone(DISCARD, visibility="top"),
        *(
            Zone(_hand(seat), owner=seat, ordering="sequence", visibility="owner")
            for seat in range(players)
        ),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    del params
    return (
        Phase("deal", ops=("shuffle", "deal")),
        Phase("play", actor="each_seat"),
        Phase("after_draw", actor="each_seat"),
        Phase("settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> UnoHooks:
    return UnoHooks(
        params.get("n_players", rules.DEFAULT_PLAYERS),
        turn_limit=params.get("turn_limit", rules.DEFAULT_TURN_LIMIT),
    )


class UnoHooks:
    """Drive a bounded single round and settle its winner or a draw."""

    name = "uno"

    def __init__(
        self, n_players: int = rules.DEFAULT_PLAYERS, *, turn_limit: int = rules.DEFAULT_TURN_LIMIT
    ) -> None:
        rules.validate_players(n_players)
        if type(turn_limit) is not int or turn_limit < 1:
            raise ValueError("UNO turn_limit must be a positive integer")
        self.n_players = n_players
        self.turn_limit = turn_limit
        self.rules = {
            "opening_hand": rules.OPENING_HAND,
            "turn_limit": turn_limit,
            "opening_discard": "first number card from the top",
            "wild_draw_four": "allowed only without a card of the active color",
            "scoring": "single-round win/loss; draw at stalemate or turn limit",
        }

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        del deal_id
        state, events = ops.shuffle(state, STOCK, rng=rng)
        for _ in range(rules.OPENING_HAND):
            for seat in range(self.n_players):
                state, dealt = ops.deal(state, STOCK, _hand(seat))
                events.extend(dealt)
        opening = next(
            card for card in reversed(state.zone(STOCK).cards)
            if card_attributes(state.deck, card)["value"].isdecimal()
        )
        face = card_attributes(state.deck, opening)
        state, discarded = ops.move(state, STOCK, DISCARD, where="card", card=opening)
        events.extend(discarded)
        state, opened = _record(
            state,
            "uno_open",
            {
                ACTOR: 0,
                DIRECTION: 1,
                COLOR: _colors(state.deck).index(face["color"]),
                WINNER: NO_SEAT,
            },
            {"phase": "play", "seat": 0, "card": face},
        )
        return state, events + opened

    def is_terminal(self, state: State) -> bool:
        return bool(state.counters.get(SETTLED))

    def phase(self, state: State) -> str:
        if self.is_terminal(state):
            return "settle"
        return "after_draw" if state.counters.get(AFTER_DRAW) else "play"

    def actor(self, state: State) -> int | None:
        return None if self.is_terminal(state) else state.counters.get(ACTOR)

    @staticmethod
    def _active_color(state: State) -> str:
        return _colors(state.deck)[state.counters.get(COLOR)]

    @staticmethod
    def _discard_top(state: State) -> dict[str, str]:
        top = state.zone(DISCARD).top
        if top is None:
            raise HookContractError("uno requires an opening discard")
        return card_attributes(state.deck, top)

    @staticmethod
    def _can_draw(state: State) -> bool:
        return bool(state.zone(STOCK).count or state.zone(DISCARD).count > 1)

    def _plays(self, state: State, seat: int, *, drawn_only: bool) -> dict[str, str]:
        hand = card_faces(state.deck, visible_instances(state, _hand(seat), seat))
        active_color = self._active_color(state)
        has_color = any(face["color"] == active_color for face in hand)
        top_value = self._discard_top(state)["value"]
        slots = range(len(hand) - 1, len(hand)) if drawn_only else range(len(hand))
        labels: dict[str, str] = {}
        for slot in slots:
            face = hand[slot]
            if not rules.matches(
                face, top_value=top_value, active_color=active_color, has_active_color=has_color
            ):
                continue
            value = face["value"]
            if value in rules.WILD_VALUES:
                label = "Wild Draw Four" if value == "wild4" else "Wild"
                for color in _colors(state.deck):
                    labels[f"play:{slot}:{color}"] = f"Play {label}, choose {color}"
            else:
                labels[f"play:{slot}"] = f"Play {face['color']} {value}"
        return labels

    def _action_labels(self, state: State, seat: int) -> dict[str, str]:
        after_draw = bool(state.counters.get(AFTER_DRAW))
        labels = self._plays(state, seat, drawn_only=after_draw)
        if after_draw:
            labels["pass"] = "Keep drawn card and pass"
        elif self._can_draw(state):
            labels["draw"] = "Draw a card"
        elif not labels:
            labels["pass"] = "Pass with an empty stock"
        return labels

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        if type(seat) is not int or self.actor(state) != seat:
            raise HookContractError(f"uno seat {seat} cannot act")
        return LegalActions(tuple(self._action_labels(state, seat)))

    def _draw(
        self, state: State, seat: int, count: int, rng: np.random.Generator
    ) -> tuple[State, list[Event], int]:
        events: list[Event] = []
        drawn = 0
        while drawn < count:
            if not state.zone(STOCK).count:
                recyclable = state.zone(DISCARD).count - 1
                if recyclable <= 0:
                    break
                state, returned = ops.move(state, DISCARD, STOCK, recyclable, where="bottom")
                state, shuffled = ops.shuffle(state, STOCK, rng=rng)
                events.extend(returned)
                events.extend(shuffled)
            state, dealt = ops.draw(state, STOCK, _hand(seat))
            events.extend(dealt)
            drawn += 1
        return state, events, drawn

    def _end_turn(
        self, state: State, actor: int, *, winner: int = NO_SEAT, blocked: int = 0
    ) -> dict[str, int]:
        turns = state.counters.get(TURNS) + 1
        settled = winner != NO_SEAT or blocked == self.n_players or turns >= self.turn_limit
        return {
            ACTOR: actor,
            AFTER_DRAW: 0,
            TURNS: turns,
            WINNER: winner,
            BLOCKED: blocked,
            SETTLED: int(settled),
        }

    def _play(
        self, state: State, seat: int, action: str, rng: np.random.Generator
    ) -> tuple[State, list[Event], dict[str, int], dict[str, Any]]:
        _, slot_text, *wild_color = action.split(":")
        slot = int(slot_text)
        hand = _hand(seat)
        face = card_attributes(state.deck, state.zone(hand).cards[slot])
        value = face["value"]
        color = wild_color[0] if wild_color else face["color"]
        next_seat, direction, penalty_target = rules.turn_after_play(
            seat, self.n_players, state.counters.get(DIRECTION), value
        )
        state, events = ops.move(state, hand, DISCARD, where="index", index=slot)
        winner = NO_SEAT if state.zone(hand).count else seat
        details: dict[str, Any] = {"card": face, "active_color": color}
        if value in rules.DRAW_PENALTIES:
            state, penalty_events, drawn = self._draw(
                state, penalty_target, rules.DRAW_PENALTIES[value], rng
            )
            events.extend(penalty_events)
            details.update({"penalty_seat": penalty_target, "penalty_cards": drawn})
        updates = self._end_turn(state, next_seat, winner=winner)
        updates.update({COLOR: _colors(state.deck).index(color), DIRECTION: direction})
        return state, events, updates, details

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        phase = self.phase(state)
        require_legal(action, self.legal_actions(state, seat), seat=seat, phase=phase)
        encoded = str(action)
        next_seat = (seat + state.counters.get(DIRECTION)) % self.n_players
        events: list[Event] = []
        details: dict[str, Any] = {}
        if encoded == "draw":
            state, events, _ = self._draw(state, seat, 1, rng)
            updates = {AFTER_DRAW: 1, BLOCKED: 0}
        elif encoded == "pass":
            blocked = 0 if phase == "after_draw" else state.counters.get(BLOCKED) + 1
            updates = self._end_turn(state, next_seat, blocked=blocked)
        else:
            state, events, updates, details = self._play(state, seat, encoded, rng)
        state, recorded = _record(
            state,
            "uno_action",
            updates,
            {"seat": seat, "phase": phase, "action": encoded, **details},
        )
        return state, events + recorded

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        raise HookContractError("uno has no automatic phase after the opening deal")

    def payoffs(self, state: State) -> dict[int, float]:
        if not self.is_terminal(state):
            raise HookContractError("uno payoffs require a settled round")
        winner = state.counters.get(WINNER, NO_SEAT)
        if winner == NO_SEAT:
            return dict.fromkeys(range(self.n_players), 0.0)
        loss = -1.0 / (self.n_players - 1)
        return {seat: 1.0 if seat == winner else loss for seat in range(self.n_players)}

    def observation(self, state: State, player: int) -> Observation:
        if type(player) is not int or not 0 <= player < self.n_players:
            raise HookContractError(f"invalid uno seat {player}")
        actor = self.actor(state)
        hand = card_faces(state.deck, visible_instances(state, _hand(player), player))
        winner = state.counters.get(WINNER, NO_SEAT)
        return Observation(
            player=player,
            visible={
                "phase": self.phase(state),
                "actor": actor,
                "direction": state.counters.get(DIRECTION),
                "deck_count": state.zone(STOCK).count,
                "hand_counts": {
                    seat: state.zone(_hand(seat)).count for seat in range(self.n_players)
                },
                "discard_top": self._discard_top(state),
                "active_color": self._active_color(state),
                "winner": None if winner == NO_SEAT else winner,
                "turns": state.counters.get(TURNS),
                "turn_limit": self.turn_limit,
                "settled": self.is_terminal(state),
                "action_labels": self._action_labels(state, player) if actor == player else {},
            },
            private={
                "hand": hand,
                "drawn_slot": (
                    len(hand) - 1 if actor == player and self.phase(state) == "after_draw" else None
                ),
            },
        )
