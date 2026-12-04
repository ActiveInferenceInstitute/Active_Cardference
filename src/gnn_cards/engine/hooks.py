"""L3 game-hook protocol and engine errors.

Handoff §7.2. The engine core knows nothing about any particular game. A game
supplies a *hook module* implementing this protocol; the orchestrator drives it.

The protocol is deliberately small and information-set first:

- ``setup`` produces the episode's opening state and its events;
- ``is_terminal`` / ``actor`` say what the orchestrator does next: ask a seat, or
  let the hook advance itself (``auto_step``) when the game has no decision at
  that point;
- ``legal_actions`` and ``apply`` are the only way state moves on a decision;
- ``observation`` is the information set handed to one seat, computed from
  declared visibility, never a raw state;
- ``payoffs`` settles the episode.

Hooks must be pure: ``apply``/``auto_step`` never mutate the incoming state and
never draw randomness outside the RNG the orchestrator passes in.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core.log import Event
from gnn_cards.core.zones import State

HOOK_METHODS: tuple[str, ...] = (
    "setup",
    "is_terminal",
    "actor",
    "legal_actions",
    "apply",
    "auto_step",
    "payoffs",
    "observation",
)
"""The methods every hook object must implement to satisfy :class:`GameHooks`.

A game's declaration names a hooks module, not an object; both the loader and
the orchestrator check the resolved object against this tuple so a hook that is
missing a method fails with the contract's own words, in the same place.
"""


class EngineError(RuntimeError):
    """Base class for engine failures."""


class HookContractError(EngineError):
    """A game hook violated the engine contract."""


class IllegalActionError(EngineError):
    """An agent returned an action outside the current legal set."""


class EpisodeStepLimitError(EngineError):
    """An episode exceeded the orchestrator's step cap."""


class ComputeBudgetError(EngineError):
    """An agent exceeded its declared compute budget."""


class GameHooks(Protocol):
    """The per-game rule module the orchestrator drives.

    Implementations live in ``gnn_cards.games.<game>.hooks``. Every method is
    pure with respect to ``state``.
    """

    name: str
    n_players: int

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        """Return the opening state and its events.

        ``state`` arrives empty (every declared zone present, no cards). The
        hook shuffles, deals, and returns the post-setup state.
        """
        ...

    def is_terminal(self, state: State) -> bool:
        """Return whether the episode is over."""
        ...

    def actor(self, state: State) -> int | None:
        """Return the seat to act, or ``None`` when the hook advances itself."""
        ...

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        """Return the legal actions for ``seat`` in ``state``."""
        ...

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        """Apply one agent decision and return the next state and events."""
        ...

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        """Advance one engine-driven step (chance or forced resolution)."""
        ...

    def payoffs(self, state: State) -> Mapping[int, float]:
        """Return the final payoff for every seat."""
        ...

    def observation(self, state: State, player: int) -> Observation:
        """Return ``player``'s information set."""
        ...

    def phase(self, state: State) -> str | None:
        """Return the current phase name for phase tracking, or ``None``."""
        ...
