"""L4 strategy zoo and adapters (handoff §8).

Submodules:

* :mod:`gnn_cards.agents.random` -- uniform-random legal-action baseline;
* :mod:`gnn_cards.agents.trivial` -- deterministic first/last/fixed baselines;
* :mod:`gnn_cards.agents.aif` -- model-driven active-inference EFE agent;
* :mod:`gnn_cards.agents.registry` -- name-addressed factories for the zoo;
* :mod:`gnn_cards.agents.rules` -- expert rule agents (blackjack, baccarat);
* :mod:`gnn_cards.agents.cfr`, ``mccfr``, ``pimc``, ``ismcts`` -- search and
  equilibrium agents owned by this branch but implemented incrementally.
"""

from gnn_cards.agents.aif import (
    ActiveInferenceAgent,
    DirichletLearner,
    DiscreteModel,
    LadderRung,
    PlanTooLargeError,
    ladder_status,
)
from gnn_cards.agents.random import RandomAgent
from gnn_cards.agents.trivial import FirstLegalAgent, FixedActionAgent, LastLegalAgent

__all__ = [
    "ActiveInferenceAgent",
    "DirichletLearner",
    "DiscreteModel",
    "FirstLegalAgent",
    "FixedActionAgent",
    "LadderRung",
    "LastLegalAgent",
    "PlanTooLargeError",
    "RandomAgent",
    "ladder_status",
]
