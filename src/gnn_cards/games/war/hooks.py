"""War's engine hooks: the rule core, one battle per engine step.

Handoff §7.1-§7.2 and §11.6. War has no decisions: ``actor`` is always ``None``
and ``auto_step`` plays exactly one battle, including any wars it triggers, so an
episode's step count *is* its battle count. All randomness is the opening
shuffle, which the orchestrator supplies from the deal's deck stream, so a deal
id determines the episode completely and the fast simulator in
:mod:`gnn_cards.games.war.rules` can be compared against it deal by deal.

The hooks do not detect cycles: the engine path is capped at ``max_battles``
(after which the episode settles as a draw), while the exact non-termination
proof belongs to the simulator, which can afford to remember positions.

Pile convention: a seat's pile is a FIFO queue. ``ops.move`` appends to the
destination's end and a stack's "top" is its *last* element, so the next card to
play is a pile's first element (taken with ``where="bottom"``) and cards won from
the table are appended at the end by the collect move.

The module also exports the AIF binding surface every game's ``hooks.py``
provides: ``observation_encoder(obs, legal)`` and ``action_map(action_indices)``.
War has no decisions, so no agent ever acts: the encoder reports the seat's
next-card rank as the model observation index (the only quantity a battle turns
on), and the action map has nothing to map and says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core import ops
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import Event
from gnn_cards.core.zones import State, Zone
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.phases import Phase
from gnn_cards.games.war import rules as war_rules

__all__ = [
    "BATTLES",
    "EMPTY_PILE_INDEX",
    "OUTCOME",
    "WARS",
    "WarHooks",
    "action_map",
    "build_hooks",
    "observation_encoder",
    "phases",
    "zones",
]

SEATS = (0, 1)
BATTLES = "battles"
WARS = "wars"
OUTCOME = "outcome"

UNDECIDED = 0
WIN_SEAT_0 = 1
WIN_SEAT_1 = 2
DRAW = 3

EMPTY_PILE_INDEX = 13
"""Model observation index used when the seat's pile is empty (13 = no card)."""

_OUTCOME_BY_SEAT = {0: WIN_SEAT_0, 1: WIN_SEAT_1}
_SEAT_BY_OUTCOME = {WIN_SEAT_0: 0, WIN_SEAT_1: 1}


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare War's zones: the shoe, one pile per seat, and the table."""
    del params
    instances = tuple(int(instance) for instance in deck.instances())
    return (
        Zone(
            id="shoe",
            ordering="stack",
            visibility="none",
            cards=instances,
            capacity=len(instances),
        ),
        Zone(id="p0", owner=0, ordering="stack", visibility="owner"),
        Zone(id="p1", owner=1, ordering="stack", visibility="owner"),
        Zone(id="table", ordering="sequence", visibility="all"),
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare War's phases: deal, then repeated battles, then settlement."""
    del params
    return (
        Phase(name="deal", ops=("shuffle", "deal")),
        Phase(name="battle", ops=("flip", "war", "collect"), loop_until="empty_pile"),
        Phase(name="settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> WarHooks:
    """Build War's hooks from the declared scalars."""
    return WarHooks(
        max_battles=int(params.get("max_battles", war_rules.DEFAULT_MAX_BATTLES)),
        face_down=int(params.get("face_down", war_rules.WAR_FACE_DOWN)),
    )


def observation_encoder(obs: Observation, legal: LegalActions) -> int:
    """Return War's model observation index: the seat's next-card rank.

    ``0 .. n_ranks - 1`` is the rank position of the card the seat will play
    next, and :data:`EMPTY_PILE_INDEX` says the pile is empty. War has no
    decisions, so this encoder never sits on a decision path; it exists because
    every game exports the AIF binding surface, and it keeps
    ``model_observation_index`` the one contract with the AIF layer.
    """
    del legal
    value = obs.private.get("model_observation_index")
    if not isinstance(value, int) or isinstance(value, bool):
        raise HookContractError("war observations carry no integer 'model_observation_index'")
    return value


def action_map(action_indices: tuple[int, ...]) -> Action:
    """War has no decisions, so there is no action for an index to name."""
    raise HookContractError(
        f"war has no decisions, so action indices {action_indices!r} map to nothing"
    )


class WarHooks:
    """War's rule module for the L3 engine."""

    name = "war"
    n_players = 2
    rules: Mapping[str, Any] = war_rules.RULES

    def __init__(
        self,
        *,
        max_battles: int = war_rules.DEFAULT_MAX_BATTLES,
        face_down: int = war_rules.WAR_FACE_DOWN,
    ) -> None:
        if max_battles < 1:
            raise ValueError("max_battles must be positive")
        if face_down < 0:
            raise ValueError("face_down must be non-negative")
        self.max_battles = int(max_battles)
        self.face_down = int(face_down)
        self._rank_cache: dict[tuple[str, int, int], Mapping[int, int]] = {}

    # -- setup --------------------------------------------------------------

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        """Shuffle the shoe and deal the deck alternately to the two seats."""
        events: list[Event] = []
        state, shuffled = ops.shuffle(state, "shoe", "uniform", rng)
        events.extend(shuffled)
        for index in range(state.zone("shoe").count):
            seat = index % 2
            state, moved = ops.move(state, "shoe", f"p{seat}", 1, face="down")
            events.extend(moved)
        return state, events

    # -- the no-decision loop ----------------------------------------------

    def is_terminal(self, state: State) -> bool:
        """A battle boundary ends the game when a pile is empty, or on the cap."""
        if state.counters.get(OUTCOME, UNDECIDED):
            return True
        if not state.zone("p0").count or not state.zone("p1").count:
            return True
        if state.zone("table").count:
            return False
        return state.counters.get(BATTLES, 0) >= self.max_battles

    def actor(self, state: State) -> int | None:
        """War has no decisions; the hook always advances itself."""
        return None

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        """War asks no seat to act, so there is no legal action to return."""
        raise HookContractError(
            f"war has no decisions, but seat {seat} was asked to act; "
            "actor() must stay None for a no-decision game"
        )

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        """War applies no agent action."""
        raise HookContractError(f"war has no decisions, so {action!r} cannot be applied")

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        """Play one battle, resolving every war it triggers, then collect."""
        ranks = self._ranks_for(state.deck)
        events: list[Event] = []
        state, flipped = self._flip(state)
        events.extend(flipped)
        state, counted = ops.counter_add(state, BATTLES, 1)
        events.extend(counted)
        while True:
            table = state.zone("table").cards
            first, second = int(table[-2]), int(table[-1])
            if ranks[first] != ranks[second]:
                winner = 0 if ranks[first] > ranks[second] else 1
                break
            state, counted = ops.counter_add(state, WARS, 1)
            events.extend(counted)
            short = [seat for seat in SEATS if state.zone(f"p{seat}").count < self.face_down + 1]
            if short:
                state, resolved = self._settle_shortfall(state, short)
                events.extend(resolved)
                return state, events
            for _ in range(self.face_down):
                for seat in SEATS:
                    state, placed = ops.move(
                        state, f"p{seat}", "table", 1, where="bottom", face="down"
                    )
                    events.extend(placed)
            state, flipped = self._flip(state)
            events.extend(flipped)
        count = state.zone("table").count
        state, collected = ops.move(state, "table", f"p{winner}", count, where="top", face="down")
        events.extend(collected)
        return state, events

    # -- settlement and observations ---------------------------------------

    def payoffs(self, state: State) -> Mapping[int, float]:
        """Win pays +1, loss -1; an undecided game (cap or shortfall draw) pays 0."""
        outcome = state.counters.get(OUTCOME, UNDECIDED)
        capped = state.counters.get(BATTLES, 0) >= self.max_battles
        if outcome == DRAW:
            return {0: 0.0, 1: 0.0}
        if outcome:
            winner = _SEAT_BY_OUTCOME[outcome]
        elif not state.zone("p0").count:
            winner = 1
        elif not state.zone("p1").count:
            winner = 0
        elif capped:
            return {0: 0.0, 1: 0.0}
        else:
            raise HookContractError("war is not settled: both piles are non-empty")
        return {winner: 1.0, 1 - winner: -1.0}

    def observation(self, state: State, player: int) -> Observation:
        """Return a seat's information set: its own pile, the counts, the table.

        War has no decisions, so no agent ever acts, but the projections are the
        honest ones (a seat knows its own pile order and only its opponent's
        count) and carry the symbolic faces next to the instance ids, so a
        record can show what was actually visible.
        """
        if player not in SEATS:
            raise HookContractError(f"war has seats {SEATS}, got {player}")
        opponent = 1 - player
        pile = [int(card) for card in state.zone(f"p{player}").cards]
        table = [int(card) for card in state.zone("table").cards]
        ranks = self._ranks_for(state.deck)
        return Observation(
            player=player,
            visible={
                "pile_counts": {f"p{seat}": state.zone(f"p{seat}").count for seat in SEATS},
                "table": table,
                "table_faces": war_rules.card_faces(state.deck, table),
                "battles": state.counters.get(BATTLES, 0),
                "wars": state.counters.get(WARS, 0),
                "phase": self.phase(state),
            },
            private={
                "pile": pile,
                "pile_faces": war_rules.card_faces(state.deck, pile),
                "opponent_count": state.zone(f"p{opponent}").count,
                "model_observation_index": ranks[pile[0]] if pile else EMPTY_PILE_INDEX,
            },
        )

    def phase(self, state: State) -> str:
        """Return the declared phase the state is in."""
        if self.is_terminal(state):
            return "settle"
        if state.counters.get(BATTLES, 0):
            return "battle"
        return "deal"

    # -- internals ----------------------------------------------------------

    def _flip(self, state: State) -> tuple[State, list[Event]]:
        events: list[Event] = []
        state, from_first = ops.move(state, "p0", "table", 1, where="bottom", face="up")
        events.extend(from_first)
        state, from_second = ops.move(state, "p1", "table", 1, where="bottom", face="up")
        events.extend(from_second)
        return state, events

    def _settle_shortfall(
        self, state: State, short: Sequence[int]
    ) -> tuple[State, list[Event]]:
        """A seat that cannot complete the war loses; equal piles draw."""
        if len(short) == 2:
            first, second = state.zone("p0").count, state.zone("p1").count
            if first == second:
                return ops.counter_add(state, OUTCOME, DRAW)
            seat = 0 if first > second else 1
        else:
            seat = 1 - short[0]
        return ops.counter_add(state, OUTCOME, _OUTCOME_BY_SEAT[seat])

    def _ranks_for(self, deck: DeckSpec) -> Mapping[int, int]:
        key = (deck.name, deck.n_types, deck.n_instances)
        cached = self._rank_cache.get(key)
        if cached is None:
            cached = war_rules.rank_keys(deck)
            self._rank_cache[key] = cached
        return cached
