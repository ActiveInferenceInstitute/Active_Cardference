"""Defer a shipped model's binding until the runner assigns its game and seat."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from gnn_cards.api import (
    Action,
    Agent,
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)


class RegisteredGNNAgent:
    """Seat-aware adapter for registry consumers and rotated benchmark rosters."""

    name = "gnn"
    compute_budget = ComputeBudget(notes="shipped full GNN runtime")

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        from gnn_cards.aif import build_game_gnn_agent

        self.delegate: Agent = build_game_gnn_agent(
            game_info.name, seat=seat, players=game_info.n_players,
        )
        self.delegate.reset(seat, game_info, rng)
        self.compute_budget = self.delegate.compute_budget

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        return self.delegate.act(obs, legal)

    def observe(self, event: PublicOrPrivateEvent) -> None:
        self.delegate.observe(event)

    def end_episode(self, payoff: float) -> None:
        self.delegate.end_episode(payoff)

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        return self.delegate.batch_act(obs, legal_mask)
