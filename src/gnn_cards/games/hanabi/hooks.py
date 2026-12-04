"""Base Hanabi with partner-visible hands and replayable clues."""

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
from gnn_cards.games.decode import card_attributes, card_faces, rank_index
from gnn_cards.games.hanabi import rules

STOCK = "deck"
DISCARD = "discard"
ACTOR = "actor"
HINTS = "hints"
LIVES = "lives"
FINAL_TURNS = "final_turns"
SETTLED = "settled"


def _hand(seat: int) -> str:
    return f"hand[{seat}]"


def _firework(color: str) -> str:
    return f"firework[{color}]"


def _domain(deck: DeckSpec, attribute: str) -> tuple[str, ...]:
    return tuple(map(str, deck.attributes[attribute]))


def _clue_key(card: int, attribute: str) -> str:
    return f"clue[{card},{attribute}]"


def _clue_mask(state: State, card: int, attribute: str) -> int:
    full = (1 << len(state.deck.attributes[attribute])) - 1
    return state.counters.get(_clue_key(card, attribute), full)


def _record(
    state: State, op: str, updates: Mapping[str, int], public: Mapping[str, Any]
) -> tuple[State, list[Event]]:
    after = state.with_counters(Counters({**state.counters.values, **updates}))
    return after, [
        Event(0, op, None, {"delta": state_delta(state, after)}, public, {})
    ]


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare each hand visible to its partners and count-only to its owner."""
    players = params.get("n_players", rules.DEFAULT_PLAYERS)
    capacity = rules.hand_size(players)
    if set(deck.attributes) != {"color", "rank"} or deck.n_instances != 50:
        raise HookContractError("hanabi requires its base color and rank deck")
    return (
        Zone(STOCK, visibility="count", cards=tuple(map(int, deck.instances()))),
        Zone(DISCARD, visibility="all"),
        *(Zone(_firework(color), visibility="all") for color in _domain(deck, "color")),
        *(
            Zone(
                _hand(seat),
                owner=seat,
                ordering="sequence",
                visibility={
                    player: "count" if player == seat else "all" for player in range(players)
                },
                capacity=capacity,
            )
            for seat in range(players)
        ),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    del params
    return (
        Phase("deal", ops=("shuffle", "deal")),
        Phase("play", actor="each_seat"),
        Phase("settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> HanabiHooks:
    return HanabiHooks(params.get("n_players", rules.DEFAULT_PLAYERS))


class HanabiHooks:
    """Advance team turns using public clue budgets and private card projections."""

    name = "hanabi"

    def __init__(self, n_players: int = rules.DEFAULT_PLAYERS) -> None:
        self.hand_size = rules.hand_size(n_players)
        self.n_players = n_players
        self.rules = {
            "hand_size": self.hand_size,
            "max_hints": rules.MAX_HINTS,
            "starting_lives": rules.STARTING_LIVES,
            "score": "shared fireworks total; zero on fuse loss",
        }

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        del deal_id
        state, events = ops.shuffle(state, STOCK, rng=rng)
        for _ in range(self.hand_size):
            for seat in range(self.n_players):
                state, dealt = ops.deal(state, STOCK, _hand(seat))
                events.extend(dealt)
        state, opened = _record(
            state,
            "hanabi_open",
            {ACTOR: 0, HINTS: rules.MAX_HINTS, LIVES: rules.STARTING_LIVES, FINAL_TURNS: -1},
            {"phase": "play", "seat": 0, "hints": rules.MAX_HINTS, "lives": rules.STARTING_LIVES},
        )
        return state, events + opened

    def is_terminal(self, state: State) -> bool:
        return bool(state.counters.get(SETTLED))

    def phase(self, state: State) -> str:
        return "settle" if self.is_terminal(state) else "play"

    def actor(self, state: State) -> int | None:
        return None if self.is_terminal(state) else state.counters.get(ACTOR)

    def _action_labels(self, state: State, seat: int) -> dict[str, str]:
        labels: dict[str, str] = {}
        hints = state.counters.get(HINTS)
        if hints:
            for target in range(self.n_players):
                if target == seat:
                    continue
                hand = card_faces(state.deck, visible_instances(state, _hand(target), seat))
                for attribute in ("color", "rank"):
                    present = {face[attribute] for face in hand}
                    for value in _domain(state.deck, attribute):
                        if value in present:
                            labels[f"hint:{target}:{attribute}:{value}"] = (
                                f"Tell seat {target + 1}: {attribute} {value}"
                            )
        for slot in range(state.zone(_hand(seat)).count):
            labels[f"play:{slot}"] = f"Play card {slot + 1}"
        if hints < rules.MAX_HINTS:
            for slot in range(state.zone(_hand(seat)).count):
                labels[f"discard:{slot}"] = f"Discard card {slot + 1}"
        return labels

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        if type(seat) is not int or self.actor(state) != seat:
            raise HookContractError(f"hanabi seat {seat} cannot act")
        return LegalActions(tuple(self._action_labels(state, seat)))

    def _score(self, state: State) -> int:
        return sum(
            state.zone(_firework(color)).count for color in _domain(state.deck, "color")
        )

    def _perfect(self, state: State) -> bool:
        return self._score(state) == (
            len(state.deck.attributes["rank"]) * len(state.deck.attributes["color"])
        )

    def _hint(
        self, state: State, action: list[str]
    ) -> tuple[dict[str, int], dict[str, Any]]:
        _, target_text, attribute, value = action
        target = int(target_text)
        bit = 1 << _domain(state.deck, attribute).index(value)
        updates = {HINTS: state.counters.get(HINTS) - 1}
        matched: list[int] = []
        for slot, card in enumerate(state.zone(_hand(target)).cards):
            matches = card_attributes(state.deck, card)[attribute] == value
            updates[_clue_key(card, attribute)] = rules.updated_clue(
                _clue_mask(state, card, attribute), bit, matches=matches
            )
            if matches:
                matched.append(slot)
        return updates, {"target": target, "attribute": attribute, "value": value, "slots": matched}

    def _move_card(
        self, state: State, seat: int, mode: str, slot: int
    ) -> tuple[State, list[Event], dict[str, int], dict[str, Any]]:
        hand = _hand(seat)
        card = state.zone(hand).cards[slot]
        face = card_attributes(state.deck, card)
        hints = state.counters.get(HINTS)
        lives = state.counters.get(LIVES)
        firework = _firework(face["color"])
        rank = rank_index(state.deck, card)
        played = mode == "play" and rank == state.zone(firework).count
        if played:
            if rank == len(state.deck.attributes["rank"]) - 1:
                hints = min(rules.MAX_HINTS, hints + 1)
        elif mode == "play":
            lives -= 1
        else:
            hints += 1
        state, events = ops.move(
            state, hand, firework if played else DISCARD, where="index", index=slot, face="up"
        )
        return state, events, {HINTS: hints, LIVES: lives}, {"card": face, "successful": played}

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        del rng
        require_legal(action, self.legal_actions(state, seat), seat=seat, phase="play")
        encoded = str(action)
        parts = encoded.split(":")
        events: list[Event] = []
        countdown = state.counters.get(FINAL_TURNS, -1)
        if parts[0] == "hint":
            updates, details = self._hint(state, parts)
        else:
            state, events, updates, details = self._move_card(state, seat, parts[0], int(parts[1]))
        lost = updates.get(LIVES, state.counters.get(LIVES)) == 0
        settled = lost or self._perfect(state)
        if countdown >= 0:
            countdown -= 1
            settled |= countdown == 0
        elif parts[0] != "hint" and not settled and state.zone(STOCK).count:
            state, drawn = ops.draw(state, STOCK, _hand(seat))
            events.extend(drawn)
            if not state.zone(STOCK).count:
                countdown = self.n_players

        updates.update({
            ACTOR: (seat + 1) % self.n_players,
            FINAL_TURNS: countdown,
            SETTLED: int(settled),
        })
        state, recorded = _record(
            state,
            "hanabi_action",
            updates,
            {"seat": seat, "phase": "play", "action": encoded, **details},
        )
        return state, events + recorded

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        raise HookContractError("hanabi has no automatic phase after the opening deal")

    def payoffs(self, state: State) -> dict[int, float]:
        if not self.is_terminal(state):
            raise HookContractError("hanabi payoffs require a settled game")
        score = float(self._score(state)) if state.counters.get(LIVES) else 0.0
        return dict.fromkeys(range(self.n_players), score)

    def observation(self, state: State, player: int) -> Observation:
        if type(player) is not int or not 0 <= player < self.n_players:
            raise HookContractError(f"invalid hanabi seat {player}")
        own = state.zone(_hand(player)).cards
        clues: list[dict[str, list[str]]] = []
        for card in own:
            row = {}
            for attribute in ("color", "rank"):
                mask = _clue_mask(state, card, attribute)
                row[f"{attribute}s"] = [
                    value for index, value in enumerate(_domain(state.deck, attribute))
                    if mask & (1 << index)
                ]
            clues.append(row)
        actor = self.actor(state)
        countdown = state.counters.get(FINAL_TURNS, -1)
        return Observation(
            player=player,
            visible={
                "phase": self.phase(state),
                "actor": actor,
                "deck_count": state.zone(STOCK).count,
                "hand_counts": {
                    seat: state.zone(_hand(seat)).count for seat in range(self.n_players)
                },
                "partner_hands": {
                    seat: card_faces(state.deck, visible_instances(state, _hand(seat), player))
                    for seat in range(self.n_players) if seat != player
                },
                "fireworks": {
                    color: state.zone(_firework(color)).count
                    for color in _domain(state.deck, "color")
                },
                "discard": card_faces(state.deck, visible_instances(state, DISCARD, player)),
                "hints": state.counters.get(HINTS),
                "lives": state.counters.get(LIVES),
                "score": self._score(state),
                "final_turns": countdown if countdown >= 0 else None,
                "settled": self.is_terminal(state),
                "action_labels": self._action_labels(state, player) if actor == player else {},
            },
            private={"hand": [{"hidden": True} for _ in own], "clues": clues},
        )
