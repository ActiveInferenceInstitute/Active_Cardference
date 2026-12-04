"""Perfect Information Monte Carlo (determinization) baseline."""
from __future__ import annotations

from gnn_cards.api import Action, LegalActions, Observation


class PIMCAgent:
    """Determinize hidden state and search; implementation lands on the agents branch."""

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        raise NotImplementedError("L4 implementation lands on the agents/benchmark branch")
