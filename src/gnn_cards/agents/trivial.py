"""Trivial strategy-zoo baselines (handoff §8.2).

These agents exist to make the ``Agent`` protocol concrete and to give the
benchmark harness known, deterministic reference opponents. None of them uses
game knowledge; each chooses an action purely from the legal set.

The trivial family in the handoff is "uniform random over legal; always-call;
always-fold". ``UniformRandomAgent`` lives in :mod:`gnn_cards.agents.random`
and is re-exported here for convenience. The deterministic members are:

* :class:`FirstLegalAgent` -- always the first legal action.
* :class:`LastLegalAgent` -- always the last legal action.
* :class:`FixedActionAgent` -- a named action when legal, otherwise a fallback.

All agents read the seat RNG supplied by ``reset``. They never call the global
``random`` or ``numpy.random`` module functions.
"""

from __future__ import annotations

from typing import Final

from gnn_cards.agents.random import RandomAgent
from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)

__all__ = [
    "FirstLegalAgent",
    "FixedActionAgent",
    "LastLegalAgent",
    "RandomAgent",
]

_FIRST_WALL_MS: Final[float] = 0.5


class FirstLegalAgent:
    """Choose the first action in the legal set."""

    compute_budget = ComputeBudget(wall_ms=_FIRST_WALL_MS, notes="always first legal action")

    def __init__(self, name: str | None = None) -> None:
        self.name = name or "first-legal"

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        """Store nothing; the deterministic choice needs no randomness."""
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Return the first enabled action."""
        _ = obs
        return legal.enabled_actions()[0]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Deterministic agents ignore streaming events."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """Deterministic agents do not learn from payoffs."""
        _ = payoff


class LastLegalAgent:
    """Choose the last action in the legal set."""

    compute_budget = ComputeBudget(wall_ms=_FIRST_WALL_MS, notes="always last legal action")

    def __init__(self, name: str | None = None) -> None:
        self.name = name or "last-legal"

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        """Store nothing; the deterministic choice needs no randomness."""
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Return the last enabled action."""
        _ = obs
        return legal.enabled_actions()[-1]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Deterministic agents ignore streaming events."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """Deterministic agents do not learn from payoffs."""
        _ = payoff


class FixedActionAgent:
    """Prefer a named action; fall back to a deterministic choice when illegal.

    Args:
        action: The preferred action name (for example ``"call"`` or ``"fold"``).
        fallback: ``"first"`` or ``"last"`` legal action when the preferred
            action is not legal. Defaults to ``"first"``.
        name: Optional display name for receipts.
    """

    compute_budget = ComputeBudget(wall_ms=_FIRST_WALL_MS, notes="fixed named action")

    def __init__(
        self,
        action: Action,
        *,
        fallback: str = "first",
        name: str | None = None,
    ) -> None:
        if fallback not in {"first", "last"}:
            raise ValueError("fallback must be 'first' or 'last'")
        self.action = action
        self.fallback = fallback
        self.name = name or f"fixed:{action}"

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        """Store nothing; the deterministic choice needs no randomness."""
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Return the preferred action when legal, otherwise the fallback."""
        _ = obs
        actions = legal.enabled_actions()
        if self.action in actions:
            return self.action
        return actions[0] if self.fallback == "first" else actions[-1]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Deterministic agents ignore streaming events."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """Deterministic agents do not learn from payoffs."""
        _ = payoff
