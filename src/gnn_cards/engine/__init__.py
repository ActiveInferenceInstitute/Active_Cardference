"""L3 engine: thin orchestrator, phase machine, legal actions, scoring, replay.

The engine layer is game-generic. It loads a game spec and its hook module,
drives the phase machine, asks the hooks for legal actions, applies operations,
projects observations from declared visibility, calls agents, settles payoffs,
and writes a replayable event log. No game-specific rule belongs here.

Typical use::

    from gnn_cards.games import load_game
    from gnn_cards.engine import Orchestrator

    game = load_game("kuhn")
    engine = Orchestrator(game, agents, seeds)
    result = engine.play_episode(deal_id=0)
    final_state = engine.replay(result)
"""

from __future__ import annotations

from gnn_cards.engine.hooks import (
    ComputeBudgetError,
    EngineError,
    EpisodeStepLimitError,
    GameHooks,
    HookContractError,
    IllegalActionError,
)
from gnn_cards.engine.legal import (
    action_names,
    is_legal,
    legal_actions,
    mask_array,
    require_legal,
)
from gnn_cards.engine.orchestrator import (
    DEFAULT_MAX_STEPS,
    EpisodeDecision,
    InteractiveEpisode,
    Orchestrator,
)
from gnn_cards.engine.phases import Phase, PhaseMachine
from gnn_cards.engine.replay import (
    LOG_KEY,
    log_digest,
    log_text,
    replay_log,
    replay_observation_history,
    replay_result,
    state_digest,
)
from gnn_cards.engine.scoring import (
    payoff_digest,
    payoff_vector,
    settle,
    total,
)

__all__ = [
    "DEFAULT_MAX_STEPS",
    "LOG_KEY",
    "ComputeBudgetError",
    "EngineError",
    "EpisodeDecision",
    "EpisodeStepLimitError",
    "GameHooks",
    "HookContractError",
    "IllegalActionError",
    "InteractiveEpisode",
    "Orchestrator",
    "Phase",
    "PhaseMachine",
    "action_names",
    "is_legal",
    "legal_actions",
    "log_digest",
    "log_text",
    "mask_array",
    "payoff_digest",
    "payoff_vector",
    "replay_log",
    "replay_observation_history",
    "replay_result",
    "require_legal",
    "settle",
    "state_digest",
    "total",
]
