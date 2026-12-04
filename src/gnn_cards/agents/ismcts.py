"""Information Set Monte Carlo Tree Search baseline."""
from __future__ import annotations

from gnn_cards.api import Action, LegalActions, Observation


class ISMCTSAgent:
    """Search over information sets; implementation lands on the agents branch."""

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        raise NotImplementedError("L4 implementation lands on the agents/benchmark branch")
