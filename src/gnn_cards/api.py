"""Public protocols and shared types for gnn_cards.

This module is the stable boundary between the engine and the rest of the
framework. It defines the agent protocol from handoff §8.1, the shared value
objects used by operations and orchestration, and the game-spec protocol used by
the thin orchestrator. It deliberately contains no game-specific logic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

Action = str | int
ZoneId = str
CardRef = int | str
Players = frozenset[int] | Sequence[int]
Policy = Callable[["Observation", "LegalActions"], Action]
Abstraction = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class ComputeBudget:
    """A declared compute budget for one agent.

    The harness enforces ``wall_ms`` when provided. ``node_expansions`` is a
    search-cost proxy; ``notes`` records any additional accounting.
    """

    wall_ms: float | None = None
    node_expansions: int | None = None
    notes: str = ""


@dataclass(frozen=True, slots=True)
class GameInfo:
    """Static description of the game an agent is playing."""

    name: str
    n_players: int
    deck: str
    params: Mapping[str, Any] = field(default_factory=dict)
    rules: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Observation:
    """One player's information-set observation.

    ``visible`` is the projection of public state. ``private`` is the projection
    of state visible only to ``player``. ``history`` is the player's observation
    history when the engine provides it.
    """

    player: int
    visible: Mapping[str, Any]
    private: Mapping[str, Any] = field(default_factory=dict)
    history: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class LegalActions:
    """The legal actions at one decision point.

    ``mask`` is an optional boolean array aligned with ``actions``. An empty
    action set is invalid: a terminal state should not ask an agent to act.
    """

    actions: tuple[Action, ...]
    mask: npt.NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        if not self.actions:
            raise ValueError("legal actions must not be empty")
        if self.mask is not None and self.mask.shape != (len(self.actions),):
            raise ValueError("mask must align with actions")

    def enabled_actions(self) -> tuple[Action, ...]:
        """Return the playable actions in their declared order."""
        if self.mask is None:
            return self.actions
        enabled = tuple(
            action for action, valid in zip(self.actions, self.mask, strict=True) if valid
        )
        if not enabled:
            raise ValueError("at least one action must be enabled")
        return enabled


@dataclass(frozen=True, slots=True)
class PublicOrPrivateEvent:
    """An event projected for one player, or for everyone when ``player`` is None."""

    event: Any
    player: int | None = None


class Agent(Protocol):
    """The protocol every agent implements (handoff §8.1)."""

    compute_budget: ComputeBudget

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        """Prepare the agent for a new episode at ``seat``."""
        ...

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Choose one legal action from ``legal``."""
        ...

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Receive a streaming event, if the agent uses streaming."""
        ...

    def end_episode(self, payoff: float) -> None:
        """Receive the final payoff for this seat."""
        ...

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        """Optional batched decision path; implementations may raise."""
        ...


@dataclass(frozen=True, slots=True)
class ObsBatch:
    """A batch of observations for the optional batched agent path."""

    observations: Sequence[Observation]
    legal: Sequence[LegalActions]


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """The result of one episode."""

    deal_id: int
    payoffs: Mapping[int, float]
    events: tuple[Any, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchResult:
    """The result of a batch of episodes."""

    episodes: Sequence[EpisodeResult]
    metadata: Mapping[str, Any] = field(default_factory=dict)


class GameSpec(Protocol):
    """Minimal protocol for a game definition consumed by the orchestrator.

    Games supply their own phase hooks and rule modules; this protocol only
    names the static metadata the orchestrator needs before the first episode.
    """

    name: str
    n_players: int
    deck: str
    params: Mapping[str, Any]
