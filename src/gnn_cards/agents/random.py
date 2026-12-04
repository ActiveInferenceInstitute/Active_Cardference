"""L4 uniform-random legal-action agent.

Handoff §8.2. This is a trivial baseline: it samples uniformly from the legal
action set. It exists to make the agent API concrete and to give the harness a
known-random opponent.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)


class RandomAgent:
    """Choose uniformly from the legal actions."""

    compute_budget = ComputeBudget(wall_ms=1.0, notes="uniform random over legal actions")

    def __init__(self) -> None:
        self._rng: np.random.Generator | None = None

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        """Store the seat's RNG; the engine supplies a separate child stream."""
        _ = (seat, game_info)
        self._rng = rng

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Return a uniformly sampled legal action."""
        _ = obs
        if self._rng is None:
            raise RuntimeError("reset() must be called before act()")
        actions = legal.enabled_actions()
        index = int(self._rng.integers(len(actions)))
        return actions[index]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Random agents do not stream events."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """Random agents do not learn from payoffs."""
        _ = payoff

    def batch_act(self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
        """Choose legal positions independently in each row, matching :meth:`act`."""
        if self._rng is None:
            raise RuntimeError("reset() must be called before batch_act()")
        mask = np.asarray(legal_mask, dtype=bool)
        n_rows = len(obs.observations)
        if mask.ndim != 2 or mask.shape[0] != n_rows or len(obs.legal) != n_rows:
            raise ValueError("legal_mask must be a (batch, actions) boolean array")
        choices = np.empty(n_rows, dtype=np.int64)
        for row_index, (legal, row) in enumerate(zip(obs.legal, mask, strict=True)):
            width = len(legal.actions)
            if len(row) < width or row[width:].any():
                raise ValueError("legal_mask must align with each row's action list")
            allowed = row[:width] if legal.mask is None else row[:width] & legal.mask
            indices = np.flatnonzero(allowed)
            if indices.size == 0:
                raise ValueError("every batch row must have at least one legal action")
            choices[row_index] = indices[int(self._rng.integers(indices.size))]
        return choices
