"""Exercise the literal model and legal bindings used by shipped play agents."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.aif import GNNPOMDPAgent, build_game_gnn_agent
from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import load_game, read_game_declaration
from gnn_cards.gnn import PLAY_TEMPLATES, load_document, play_document_hashes


def _check_enabled_actions(agent: GNNPOMDPAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    act = agent.act

    def checked_act(observation: Observation, legal: LegalActions) -> Action:
        chosen = act(observation, legal)
        assert tuple(move for _, move in agent.history[-1].legal) == legal.enabled_actions()
        return chosen

    monkeypatch.setattr(agent, "act", checked_act)


@pytest.mark.parametrize("name", PLAY_TEMPLATES)
def test_play_agent_uses_exact_document_parameters_at_every_seat(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    table_size = read_game_declaration(name).player_bounds[1]
    spec = load_document(PLAY_TEMPLATES[name])
    game = load_game(name, players=table_size)
    agents = [
        build_game_gnn_agent(name, seat=seat, players=table_size)
        for seat in range(table_size)
    ]
    assert all(agent.model is agents[0].model for agent in agents)
    model = agents[0].model
    declared_arrays = (
        ("A_m0", model.A[0]), ("A_m1", model.A[1]), ("B_f0", model.B[0]),
        ("B_f1", model.B[1]), ("C_m0", model.C[0]), ("C_m1", model.C[1]),
        ("D_f0", model.D[0]), ("D_f1", model.D[1]), ("E", model.E),
    )
    for parameter, tensor in declared_arrays:
        np.testing.assert_array_equal(tensor, np.asarray(spec.parameter(parameter)))
        assert not tensor.flags.writeable

    for agent in agents:
        _check_enabled_actions(agent, monkeypatch)
    engine = Orchestrator(game, agents, SeedTree(2026110814))
    results = engine.play_episode(deal_id=0)
    assert len(results.payoffs) == table_size
    assert any(agent.history for agent in agents)
    for agent in agents:
        for decision in agent.history:
            assert decision.action is not None
            assert (decision.policy_index, decision.action) in decision.legal
            assert decision.q_pi[decision.policy_index] == max(
                decision.q_pi[policy] for policy, _ in decision.legal
            )
            assert np.isclose(np.sum(decision.q_pi), 1.0)
        assert agent.receipt["document"]["document_sha256"] == play_document_hashes()[name]


def test_play_factory_rejects_automatic_game_and_impossible_seats() -> None:
    with pytest.raises(ValueError, match="no player-decision play profile"):
        build_game_gnn_agent("war", seat=0)
    with pytest.raises(ValueError, match="outside"):
        build_game_gnn_agent("klondike", seat=1)
    with pytest.raises(ValueError, match="does not support"):
        build_game_gnn_agent("uno", seat=0, players=5)
