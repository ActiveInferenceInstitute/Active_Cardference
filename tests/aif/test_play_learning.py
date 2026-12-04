"""A/B fit statistics, support preservation, and checkpoint isolation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gnn_cards.aif.decision_models import build_game_gnn_agent
from gnn_cards.aif.gnn_binding import GNNBindingError, GNNPOMDPAgent
from gnn_cards.aif.learning import LearningMode, terminal_payoff_index
from gnn_cards.api import GameInfo, LegalActions, Observation

_BETS = LegalActions(("banker", "player", "tie"))
_BACCARAT_OBSERVATION = Observation(0, {})
_BACCARAT_INFO = GameInfo("baccarat", 2, "repeat(french52,8)")


def _checkpoint(agent: GNNPOMDPAgent) -> dict:
    checkpoint = agent.learning_checkpoint()
    assert checkpoint is not None
    return checkpoint


@pytest.mark.parametrize(("mode", "a_cells", "b_cells"), [("a", 9, 0), ("b", 0, 90), ("ab", 9, 90)])
def test_fit_uses_a_real_committed_control_and_terminal_evidence(
    mode: LearningMode, a_cells: int, b_cells: int,
) -> None:
    declared = build_game_gnn_agent("baccarat", seat=0)
    agent = build_game_gnn_agent("baccarat", seat=0, learning=mode)
    initial = _checkpoint(agent)
    advice = agent.advise(_BACCARAT_OBSERVATION, _BETS)
    agent.advise(_BACCARAT_OBSERVATION, _BETS)
    assert _checkpoint(agent) == initial
    committed = agent.commit_advice(advice, "tie")
    with pytest.raises(GNNBindingError, match="already been committed"):
        agent.commit_advice(advice, "tie")
    assert agent.model.A[0] is declared.model.A[0]
    assert agent.model.B[1] is declared.model.B[1]

    agent.end_episode(1)
    learned = _checkpoint(agent)
    assert learned["episodes"] == 1
    assert learned["updates"] == {
        "a": int(bool(a_cells)), "b": int(bool(b_cells)),
        "b_context": 0, "terminal": int(bool(b_cells)),
    }
    agent.end_episode(1)
    assert _checkpoint(agent) == learned
    assert np.array_equal(agent.model.A[1], declared.model.A[1])
    assert np.array_equal(agent.model.B[0], declared.model.B[0])
    if a_cells:
        assert np.all(agent.model.A[0][1] > declared.model.A[0][1])
    else:
        assert np.array_equal(agent.model.A[0], declared.model.A[0])

    control = committed.action_indices[1]
    other_controls = np.arange(agent.model.control_dims[1]) != control
    assert np.array_equal(agent.model.B[1][..., other_controls],
                          declared.model.B[1][..., other_controls])
    if b_cells:
        assert np.all(agent.model.B[1][2, :, control] > declared.model.B[1][2, :, control])
    else:
        assert np.array_equal(agent.model.B[1], declared.model.B[1])

    assert agent.renderer.model is agent.model
    for family in (agent.model.A, agent.model.B):
        for tensor in family:
            np.testing.assert_allclose(tensor.sum(axis=0), 1)
            assert not tensor.flags.writeable

    inventory = agent.parameter_inventory()
    assert inventory["learnable_tensor_cells"] == a_cells + b_cells
    assert inventory["runtime_learnable_cells"] == a_cells + b_cells
    assert inventory["learnable_dof"] == (a_cells + b_cells) * 2 // 3
    assert inventory["fixed_tensor_cells"] + inventory["learnable_tensor_cells"] == (
        declared.parameter_inventory()["fixed_tensor_cells"]
    )
    for family in ("C", "D", "E"):
        assert inventory["families"][family]["learnable_tensor_cells"] == 0


def test_checkpoint_freeze_resume_and_no_cross_episode_transitions() -> None:
    agent = build_game_gnn_agent("baccarat", seat=0, learning="ab")
    agent.act(_BACCARAT_OBSERVATION, _BETS)
    agent.end_episode(1)
    first = json.loads(json.dumps(_checkpoint(agent)))
    frozen = build_game_gnn_agent("baccarat", seat=0, checkpoint=first)
    resumed = build_game_gnn_agent("baccarat", seat=0, checkpoint=first, adapt_checkpoint=True)

    assert frozen.parameter_inventory()["learnable_tensor_cells"] > 0
    assert frozen.parameter_inventory()["runtime_learnable_cells"] == 0
    abandoned = resumed.advise(_BACCARAT_OBSERVATION, _BETS)
    resumed.commit_advice(abandoned, "tie")
    resumed.reset(0, _BACCARAT_INFO, np.random.default_rng(1))
    with pytest.raises(GNNBindingError, match="stale"):
        resumed.commit_advice(abandoned, "tie")

    agent.reset(0, _BACCARAT_INFO, np.random.default_rng(1))
    for player in (agent, frozen, resumed):
        player.act(_BACCARAT_OBSERVATION, _BETS)
        player.end_episode(-1)
    assert _checkpoint(frozen) == first
    assert _checkpoint(resumed) == _checkpoint(agent)
    assert _checkpoint(resumed)["updates"] == {"a": 2, "b": 2, "b_context": 0, "terminal": 2}

    first["A"][0][1][0] = 1
    with pytest.raises(ValueError, match="concentrations disagree"):
        build_game_gnn_agent("baccarat", seat=0, checkpoint=first)
    with pytest.raises(ValueError, match="mismatch"):
        build_game_gnn_agent("kuhn", seat=0, checkpoint=first)


def test_transition_expected_counts_match_local_pair_posterior() -> None:
    agent = build_game_gnn_agent("kuhn", seat=0, learning="b")
    base = agent.model.B[0].copy()
    for rank in (0, 2):
        obs = Observation(0, {}, {"card_index": rank})
        agent.act(obs, LegalActions(("pass", "bet")))
    previous, current = agent.history
    prediction_joint = base[..., 0] * previous.posterior[0]
    expected = prediction_joint * (current.posterior[0] / prediction_joint.sum(axis=1))[:, None]
    agent.end_episode(-1)

    checkpoint = _checkpoint(agent)
    assert checkpoint["updates"] == {"a": 0, "b": 2, "b_context": 1, "terminal": 1}
    alpha = np.asarray(checkpoint["concentrations"]["b"][0])
    np.testing.assert_allclose(alpha[..., 0] - 8 * base[..., 0], expected)


@pytest.mark.parametrize(
    ("game", "payoff", "category"),
    [
        ("hearts", -7, 0), ("hearts", -6, 1), ("hearts", 0, 2),
        ("hanabi", 7, 0), ("hanabi", 16, 1), ("hanabi", 17, 2),
        ("klondike", 0, 0), ("klondike", 1, 2),
        ("holdem", -0.5, 0), ("holdem", 0, 1), ("holdem", 1, 2),
    ],
)
def test_terminal_proxy_bins(game: str, payoff: float, category: int) -> None:
    assert terminal_payoff_index(game, payoff) == category
