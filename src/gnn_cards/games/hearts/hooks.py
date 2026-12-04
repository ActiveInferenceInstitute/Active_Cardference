"""Four-seat Hearts played as a single scored hand."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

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
from gnn_cards.games.decode import card_attributes, card_faces
from gnn_cards.games.hearts import rules as heart_rules

STOCK = "deck"
TRICK = "trick"
LAST_TRICK = "last_trick"
SEATS = tuple(range(heart_rules.N_PLAYERS))
HANDS = tuple(f"hand[{seat}]" for seat in SEATS)
PASSES = tuple(f"pass[{seat}]" for seat in SEATS)
TAKEN = tuple(f"taken[{seat}]" for seat in SEATS)
POINTS = tuple(f"points[{seat}]" for seat in SEATS)
TRICKS = tuple(f"tricks[{seat}]" for seat in SEATS)
ACTOR = "actor"
PASSING = "passing"
DIRECTION = "pass_direction"
PLAYED = "tricks_completed"
BROKEN = "hearts_broken"
WINNER = "last_trick_winner"


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    require_french52_layout(deck)
    if deck.n_instances != deck.n_types:
        raise HookContractError("hearts requires exactly one copy of each French52 card")
    return (
        Zone(STOCK, ordering="stack", visibility="count", cards=tuple(map(int, deck.instances()))),
        *(Zone(HANDS[seat], owner=seat, visibility="owner") for seat in SEATS),
        *(Zone(PASSES[seat], owner=seat, visibility="owner") for seat in SEATS),
        *(Zone(TAKEN[seat], visibility="count") for seat in SEATS),
        Zone(TRICK, ordering="stack", visibility="all"),
        Zone(LAST_TRICK, ordering="stack", visibility="all"),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    return (Phase("pass", actor="current"), Phase("play", actor="current"), Phase("settle"))


def build_hooks(params: Mapping[str, Any]) -> HeartsHooks:
    return HeartsHooks()


def _record(
    state: State, name: str, updates: Mapping[str, int], public: Mapping[str, Any]
) -> tuple[State, list[Event]]:
    after = state.with_counters(Counters({**state.counters.values, **updates}))
    event = Event(seq=0, op=name, zone=None, payload={"delta": state_delta(state, after)},
                  public=public, private={})
    return after, [event]


def _first_leader(state: State) -> int:
    return next(
        seat
        for seat in SEATS
        for card in state.zone(HANDS[seat]).cards
        if heart_rules.is_opening_card(state.deck, card)
    )


class HeartsHooks:
    """Apply private passes and public trick plays through replayable zone operations."""

    name = "hearts"
    n_players = heart_rules.N_PLAYERS
    rules: ClassVar[dict[str, Any]] = {
        "pass_size": heart_rules.PASS_SIZE,
        "pass_rotation": "/".join(heart_rules.PASS_DIRECTIONS),
    }

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        state, events = ops.shuffle(state, STOCK, rng=rng)
        for _ in range(heart_rules.HAND_SIZE):
            for hand in HANDS:
                state, dealt = ops.deal(state, STOCK, hand)
                events.extend(dealt)
        direction = deal_id % len(heart_rules.PASS_DIRECTIONS)
        passing = heart_rules.PASS_OFFSETS[direction] != 0
        actor = 0 if passing else _first_leader(state)
        state, started = _record(
            state, "hearts_start",
            {DIRECTION: direction, PASSING: int(passing), ACTOR: actor},
            {"pass_direction": heart_rules.PASS_DIRECTIONS[direction]},
        )
        return state, [*events, *started]

    def phase(self, state: State) -> str:
        if self.is_terminal(state):
            return "settle"
        return "pass" if state.counters.get(PASSING) else "play"

    def is_terminal(self, state: State) -> bool:
        return state.counters.get(PLAYED) == heart_rules.HAND_SIZE

    def actor(self, state: State) -> int | None:
        return None if self.is_terminal(state) else state.counters.get(ACTOR)

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        if self.actor(state) != seat:
            raise HookContractError(f"hearts seat {seat} cannot act in {self.phase(state)}")
        hand = visible_instances(state, HANDS[seat], seat)
        if state.counters.get(PASSING):
            return LegalActions(actions=hand)
        return LegalActions(actions=heart_rules.playable(
            state.deck, hand, state.zone(TRICK).cards,
            first_trick=state.counters.get(PLAYED) == 0,
            hearts_broken=bool(state.counters.get(BROKEN)),
        ))

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        require_legal(action, self.legal_actions(state, seat), seat=seat, phase=self.phase(state))
        if isinstance(action, bool) or not isinstance(action, int):
            raise HookContractError("hearts actions must name a card in the acting seat's hand")
        if state.counters.get(PASSING):
            return self._pass_card(state, seat, action)
        return self._play_card(state, seat, action)

    def _pass_card(self, state: State, seat: int, card: int) -> tuple[State, list[Event]]:
        state, events = ops.move(state, HANDS[seat], PASSES[seat], where="card", card=card)
        if state.zone(PASSES[seat]).count < heart_rules.PASS_SIZE:
            return state, events
        if seat < SEATS[-1]:
            state, completed = _record(
                state, "hearts_pass_ready", {ACTOR: seat + 1}, {"seat": seat}
            )
            return state, [*events, *completed]
        offset = heart_rules.PASS_OFFSETS[state.counters.get(DIRECTION)]
        for giver in SEATS:
            recipient = (giver + offset) % self.n_players
            state, moved = ops.move(state, PASSES[giver], HANDS[recipient], heart_rules.PASS_SIZE)
            events.extend(moved)
        leader = _first_leader(state)
        state, passed = _record(
            state, "hearts_pass_complete", {PASSING: 0, ACTOR: leader}, {"leader": leader}
        )
        return state, [*events, *passed]

    def _play_card(self, state: State, seat: int, card: int) -> tuple[State, list[Event]]:
        state, events = ops.move(state, HANDS[seat], TRICK, where="card", card=card, face="up")
        next_seat = (seat + 1) % self.n_players
        updates = {ACTOR: next_seat}
        if heart_rules.is_heart(state.deck, card):
            updates[BROKEN] = 1
        trick = state.zone(TRICK).cards
        public: dict[str, Any] = {"seat": seat, "card": card_attributes(state.deck, card)}
        if len(trick) == self.n_players:
            winner = (next_seat + heart_rules.winning_offset(state.deck, trick)) % self.n_players
            points = sum(heart_rules.penalty(state.deck, played) for played in trick)
            prior_count = state.zone(LAST_TRICK).count
            if prior_count:
                prior_winner = state.counters.get(WINNER)
                state, collected = ops.move(state, LAST_TRICK, TAKEN[prior_winner], prior_count)
                events.extend(collected)
            state, moved = ops.move(state, TRICK, LAST_TRICK, self.n_players, face="up")
            events.extend(moved)
            updates.update({
                ACTOR: winner,
                WINNER: winner,
                PLAYED: state.counters.get(PLAYED) + 1,
                POINTS[winner]: state.counters.get(POINTS[winner]) + points,
                TRICKS[winner]: state.counters.get(TRICKS[winner]) + 1,
            })
            public.update({"winner": winner, "points": points})
        state, recorded = _record(state, "hearts_play", updates, public)
        return state, [*events, *recorded]

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        raise HookContractError("hearts has no automatic decision phase")

    def _points(self, state: State) -> tuple[int, ...]:
        raw = tuple(state.counters.get(name) for name in POINTS)
        return heart_rules.hand_points(raw) if self.is_terminal(state) else raw

    def payoffs(self, state: State) -> Mapping[int, float]:
        if not self.is_terminal(state):
            raise HookContractError("hearts payoffs require a completed hand")
        return {seat: -float(points) for seat, points in enumerate(self._points(state))}

    def observation(self, state: State, player: int) -> Observation:
        hand = visible_instances(state, HANDS[player], player)
        hand_faces = card_faces(state.deck, hand)
        trick = visible_instances(state, TRICK, player)
        actor = self.actor(state)
        first_seat = (actor - len(trick)) % self.n_players if actor is not None else 0
        label = "Pass" if state.counters.get(PASSING) else "Play"
        legal = self.legal_actions(state, player).actions if actor == player else ()
        labels = {
            str(card): f"{label} {face['rank']}{face['suit']}"
            for card, face in zip(hand, hand_faces, strict=True) if card in legal
        }
        return Observation(
            player,
            visible={
                "phase": self.phase(state),
                "actor": actor,
                "trick": card_faces(state.deck, trick),
                "trick_seats": tuple((first_seat + i) % self.n_players for i in range(len(trick))),
                "last_trick": card_faces(state.deck, visible_instances(state, LAST_TRICK, player)),
                "last_trick_winner": state.counters.get(WINNER, -1),
                "hand_counts": tuple(state.zone(zone).count for zone in HANDS),
                "points": self._points(state),
                "tricks_taken": tuple(state.counters.get(name) for name in TRICKS),
                "trick_number": min(state.counters.get(PLAYED) + 1, heart_rules.HAND_SIZE),
                "hearts_broken": bool(state.counters.get(BROKEN)),
                "pass_direction": heart_rules.PASS_DIRECTIONS[state.counters.get(DIRECTION)],
                "action_labels": labels,
            },
            private={
                "hand": hand_faces,
                "passed": card_faces(state.deck, visible_instances(state, PASSES[player], player)),
            },
        )
