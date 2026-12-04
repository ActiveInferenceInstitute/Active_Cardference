"""Kuhn poker's engine hooks: one engine step per decision, plus the AIF surface.

Handoff §7.1-§7.2. The engine path walks the betting tree in
:mod:`gnn_cards.games.kuhn.rules` one ``apply`` at a time; the whole betting
history is a single integer counter (the node index), so the state stays small
and replay is exact.

Information sets: a seat sees its own card and the public history, never the
opponent's card or the undealt third card (which stays in the deck zone with
``visibility="none"``).

The AIF surface matches the derived model's declared dimensions
(``gnn_cards.aif.derive_ab``: modalities ``(3, 3, 5)``, controls ``(1, 1, 2)``):

- ``observation_encoder(obs, legal) -> [own card, opponent card, outcome]``; the
  opponent-card modality is uninformative in that model, so it reports 0 while
  the card is hidden rather than leaking it, and the outcome modality reports the
  seat's own payoff index once the hand is settled.
- ``action_map(action_indices) -> action name`` decodes the model's action axis
  positionally against the decision point the engine last asked about: index 0
  is ``pass`` in the opening and ``fold`` facing a bet, per the bench contract.
  The action axis is the policy's last control factor (the only one with two
  values). A caller that has the state in hand should use
  :meth:`KuhnHooks.action_map_for`, which is pure.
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
from gnn_cards.games.kuhn import rules as kuhn_rules

__all__ = [
    "ACTION_AXIS",
    "MODALITY_DIMS",
    "NODE",
    "KuhnHooks",
    "action_map",
    "build_hooks",
    "observation_encoder",
    "phases",
    "zones",
]

NODE = "node"
ACTION_AXIS = -1
"""The policy control factor carrying the action (controls are ``(1, 1, 2)``)."""

MODALITY_DIMS: Final[tuple[int, ...]] = (3, 3, 5)
"""The declared modality sizes: own card (3), opponent card (3), outcome (5).

Published so ``tests/games/test_observation_contracts.py`` can assert them
against ``specs/kuhn_aif_p1.gnn.md``, which is the document that declares them.
"""

_DECISION: ContextVar[tuple[str, ...] | None] = ContextVar("kuhn_decision_actions", default=None)


def zones(deck: DeckSpec, params: Mapping[str, Any]) -> tuple[Zone, ...]:
    """Declare Kuhn's zones: the three-card deck and one hand per seat."""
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
    )


def phases(params: Mapping[str, Any]) -> tuple[Phase, ...]:
    """Declare Kuhn's phases: deal, the betting decisions, then settlement."""
    del params
    return (
        Phase(name="deal", ops=("shuffle", "deal")),
        Phase(name="play", actor="each_seat", loop_until="terminal"),
        Phase(name="settle", hook="payoffs"),
    )


def build_hooks(params: Mapping[str, Any]) -> KuhnHooks:
    """Build Kuhn's hooks (Kuhn declares no rule parameters yet)."""
    del params
    return KuhnHooks()


def observation_encoder(obs: Observation, legal: LegalActions) -> list[int]:
    """Return one observation index per modality: own card, opponent card, outcome."""
    del legal
    value = obs.private.get("model_observation_indices")
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise HookContractError(
            "kuhn observations carry no integer list 'model_observation_indices'"
        )
    if len(value) != len(MODALITY_DIMS):
        raise HookContractError(
            f"kuhn model_observation_indices has {len(value)} entries, and the declared "
            f"modalities are {MODALITY_DIMS}"
        )
    for position, (item, size) in enumerate(zip(value, MODALITY_DIMS, strict=True)):
        if not 0 <= item < size:
            raise HookContractError(
                f"kuhn model_observation_indices[{position}] is {item}, outside its "
                f"modality of {size}"
            )
    return list(value)


def action_map(action_indices: tuple[int, ...]) -> Action:
    """Decode the model's action axis at the decision the engine last asked about.

    The engine asks for the legal actions (and the observation) before the agent
    acts, so the decision context is exactly the current decision point. Without
    that context there is nothing to decode against, and that is an error rather
    than a guess.
    """
    names = _DECISION.get()
    if not names:
        raise HookContractError(
            "kuhn action_map has no decision context; the engine asks for the legal "
            "actions first, so call legal_actions() (or use action_map_for(state))"
        )
    if not action_indices:
        raise HookContractError("action_map needs the policy's action indices")
    index = int(action_indices[ACTION_AXIS])
    if not 0 <= index < len(names):
        raise HookContractError(
            f"action index {index} is outside the decision's canonical table {names}"
        )
    return names[index]


class KuhnHooks:
    """Kuhn's rule module for the L3 engine."""

    name = "kuhn"
    n_players = 2
    rules: Mapping[str, Any] = kuhn_rules.KUHN_RULES

    def __init__(self) -> None:
        self._rank_cache: dict[tuple[str, int, int], Mapping[int, int]] = {}

    # -- setup --------------------------------------------------------------

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        """Shuffle the three-card deck and deal one card to each seat."""
        events: list[Event] = []
        state, shuffled = ops.shuffle(state, "deck", "uniform", rng)
        events.extend(shuffled)
        for seat in (0, 1):
            state, dealt = ops.move(state, "deck", f"hand[{seat}]", 1, where="top", face="down")
            events.extend(dealt)
        return state, events

    # -- the decision loop --------------------------------------------------

    def is_terminal(self, state: State) -> bool:
        """The hand is over once the betting tree reaches a terminal node."""
        return self._node(state) in kuhn_rules.TERMINAL_NODES

    def actor(self, state: State) -> int | None:
        """Return the seat to act at the current node."""
        return kuhn_rules.actor(self._node(state))

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        """Return the seat's canonical action table for the current node."""
        node = self._node(state)
        expected = kuhn_rules.actor(node)
        if expected is None:
            raise HookContractError(f"kuhn node {node} is terminal, so no seat acts")
        if seat != expected:
            raise HookContractError(
                f"kuhn node {node} ({kuhn_rules.history(node)}) is seat {expected}'s decision, "
                f"not seat {seat}'s"
            )
        names = kuhn_rules.actions(node)
        _DECISION.set(names)
        return LegalActions(actions=names)

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        """Apply one betting action and move the node counter to its successor."""
        node = self._node(state)
        expected = kuhn_rules.actor(node)
        if expected is None or seat != expected:
            raise HookContractError(f"seat {seat} cannot act at kuhn node {node}")
        name = str(action)
        try:
            following = kuhn_rules.successor(node, name)
        except ValueError as exc:
            raise HookContractError(str(exc)) from exc
        state, moved = ops.counter_add(state, NODE, following - node)
        return state, moved

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        """Kuhn has no engine-driven steps after the deal."""
        return state, []

    # -- settlement and observations ---------------------------------------

    def payoffs(self, state: State) -> Mapping[int, float]:
        """Return both seats' payoffs at the settled node."""
        node = self._node(state)
        if node not in kuhn_rules.TERMINAL_NODES:
            raise HookContractError(f"kuhn is not settled at node {node}")
        ranks = self._ranks_for(state.deck)
        cards = (self._card(state, 0), self._card(state, 1))
        payoffs = kuhn_rules.terminal_payoffs(node, (ranks[cards[0]], ranks[cards[1]]))
        return {0: payoffs[0], 1: payoffs[1]}

    def observation(self, state: State, player: int) -> Observation:
        """Return one seat's information set: its card and the public betting."""
        if player not in (0, 1):
            raise HookContractError(f"kuhn has seats (0, 1), got {player}")
        node = self._node(state)
        _DECISION.set(kuhn_rules.actions(node))
        ranks = self._ranks_for(state.deck)
        card = self._card(state, player)
        own = ranks[card]
        payoff = self.payoffs(state)[player] if node in kuhn_rules.TERMINAL_NODES else 0.0
        outcome = kuhn_rules.outcome_index(payoff) if payoff else 0
        return Observation(
            player=player,
            visible={
                "history": list(kuhn_rules.history(node)),
                "node": node,
                "actor": kuhn_rules.actor(node),
                "actions": list(kuhn_rules.actions(node)),
                "settled": node in kuhn_rules.TERMINAL_NODES,
                "phase": self.phase(state),
            },
            private={
                "card": self._face(state.deck, card),
                "card_index": own,
                "model_observation_index": own,
                "model_observation_indices": [own, 0, outcome],
            },
        )

    def phase(self, state: State) -> str:
        """Return the declared phase the state is in."""
        node = self._node(state)
        if node in kuhn_rules.TERMINAL_NODES:
            return "settle"
        return "deal" if node == 0 else "play"

    def action_map_for(self, state: State) -> Callable[[tuple[int, ...]], Action]:
        """Return a pure decoder for the decision point ``state`` is at."""
        names = kuhn_rules.actions(self._node(state))

        def decode(action_indices: tuple[int, ...]) -> Action:
            if not names:
                raise HookContractError("kuhn has no actions at a terminal node")
            if not action_indices:
                raise HookContractError("action_map needs the policy's action indices")
            index = int(action_indices[ACTION_AXIS])
            if not 0 <= index < len(names):
                raise HookContractError(
                    f"action index {index} is outside the decision's canonical table {names}"
                )
            return names[index]

        return decode

    # -- internals ----------------------------------------------------------

    def _node(self, state: State) -> int:
        node = int(state.counters.get(NODE, 0))
        if not 0 <= node < len(kuhn_rules.HISTORIES):
            raise HookContractError(f"kuhn node counter {node} is outside the tree")
        return node

    def _card(self, state: State, seat: int) -> int:
        cards = state.zone(f"hand[{seat}]").cards
        if len(cards) != 1:
            raise HookContractError(f"seat {seat} holds {len(cards)} cards, expected 1")
        return int(cards[0])

    def _face(self, deck: DeckSpec, card: int) -> dict[str, str]:
        return decode.card_attributes(deck, card)

    def _ranks_for(self, deck: DeckSpec) -> Mapping[int, int]:
        key = (deck.name, deck.n_types, deck.n_instances)
        cached = self._rank_cache.get(key)
        if cached is None:
            cached = kuhn_rules.rank_keys(deck)
            self._rank_cache[key] = cached
        return cached
