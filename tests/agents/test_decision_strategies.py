"""Exercise each shipped strategy on projections from the real engine."""

from typing import cast

import numpy as np
import pytest

from gnn_cards.agents import registry
from gnn_cards.agents.neural import NeuralPolicyAgent, checkpoint_identity, initial_weights
from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Agent, GameInfo, LegalActions, Observation
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import load_game


@pytest.mark.parametrize("game", DECISION_GAMES)
def test_registry_policies_play_the_engine_projection(game: str) -> None:
    spec = load_game(game)
    seats = [cast(Agent, FirstLegalAgent()) for _ in range(spec.n_players)]
    seeds = SeedTree(20261102)
    engine = Orchestrator(spec, seats, seeds)
    for deal in range(8):
        episode = engine.interactive_episode(deal, seat=0)
        try:
            decision = next(episode)
            break
        except StopIteration:
            continue
        finally:
            episode.close()
    else:
        pytest.fail(f"{game} exposed no decision in eight fixed deals")
    actions = decision.legal.enabled_actions()
    for name in ("rule-informed", "rule-stochastic", "neural-rl"):
        agent = registry.build(name)
        agent.reset(0, engine.game_info, seeds.generator("agent"))
        first = [agent.act(decision.observation, decision.legal) for _ in range(4)]
        agent.reset(0, engine.game_info, seeds.generator("agent"))
        second = [agent.act(decision.observation, decision.legal) for _ in range(4)]
        assert first == second and all(action in actions for action in first)
    assert spec.n_players in checkpoint_identity(game)["seat_counts"]


def test_masked_neural_training_updates_only_on_enabled_choices() -> None:
    seed = SeedTree(17)
    initialized = initial_weights(seed.generator("initial"))
    learner = NeuralPolicyAgent(training_weights=initialized)
    info = GameInfo("baccarat", 2, "repeat(french52,8)")
    learner.reset(0, info, seed.generator("actions"))
    legal = LegalActions(("banker", "player", "tie"), np.array([True, False, True]))
    assert learner.act(Observation(0, {}), legal) in {"banker", "tie"}
    learner.end_episode(1)
    assert learner.updates == 1
    assert not np.array_equal(initialized, learner.weights)
