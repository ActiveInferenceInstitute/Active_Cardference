"""Baccarat fixed-rule baselines (handoff §8.2, expert rule family).

Baccarat has no player decisions beyond the initial wager. The canonical
baselines are "always banker", "always player", and "always tie"; they exist so
the validation and benchmark lanes have deterministic reference wagers.
"""

from __future__ import annotations

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)

__all__ = ["BACCARAT_SIDES", "BaccaratAgent"]

BACCARAT_SIDES = ("banker", "player", "tie")


class BaccaratAgent:
    """Always wager on one baccarat side."""

    compute_budget = ComputeBudget(wall_ms=0.5, notes="fixed baccarat wager")

    def __init__(self, side: str = "banker", name: str | None = None) -> None:
        normalized = side.strip().lower()
        if normalized not in BACCARAT_SIDES:
            raise ValueError(f"baccarat side must be one of {BACCARAT_SIDES}, got {side!r}")
        self.side = normalized
        self.name = name or f"baccarat-{normalized}"

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        """Store nothing; the wager is fixed."""
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Return the fixed side when legal, otherwise the first legal action."""
        _ = obs
        actions = legal.enabled_actions()
        for action in actions:
            if isinstance(action, str) and action.strip().lower() == self.side:
                return action
        return actions[0]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Fixed wagers ignore streaming events."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """Fixed wagers do not learn."""
        _ = payoff
