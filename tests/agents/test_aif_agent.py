"""Tests for the active-inference agent on finite POMDPs.

The models used here have a closed-form expected-free-energy ordering, so the
tests pin the semantics of the pragmatic and epistemic terms instead of merely
regression-locking the implementation.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.aif import ActiveInferenceAgent, DiscreteModel
from gnn_cards.api import GameInfo, LegalActions, ObsBatch, Observation
from gnn_cards.core.rng import SeedTree

GAME = GameInfo(name="pomdp", n_players=1, deck="virtual")

# Two observations, two actions (stay / flip), symmetric likelihood, and a
# preference for observation 0. Deterministic selection makes the choice an
# exact argmin of the expected free energy.
_A = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
_B = np.array(
    [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
    ],
    dtype=np.float64,
)
_C = np.array([0.0, -2.0], dtype=np.float64)
_D = np.array([0.5, 0.5], dtype=np.float64)
_ACTIONS = ("stay", "flip")
_LEGAL = LegalActions(actions=_ACTIONS)


def _model() -> DiscreteModel:
    return DiscreteModel.build(A=_A, B=_B, C=_C, D=_D, action_names=_ACTIONS)


def _observation(index: int) -> Observation:
    return Observation(player=0, visible={}, private={"model_observation_index": index})


def _agent(model: DiscreteModel, *, epistemic: bool, **kwargs: float) -> ActiveInferenceAgent:
    agent = ActiveInferenceAgent(model, deterministic=True, epistemic=epistemic, **kwargs)
    agent.reset(0, GAME, SeedTree(root_seed=5).generator("pomdp"))
    return agent


def test_build_normalizes_stochastic_axes() -> None:
    transitions = np.array([[[1.0, 0.0], [0.0, 3.0]], [[0.0, 1.0], [4.0, 0.0]]])
    before = transitions.copy()
    model = DiscreteModel.build(
        A=np.array([[2.0, 1.0], [2.0, 3.0]]),
        B=transitions,
        C=np.array([0.0, 0.0]),
        D=np.array([2.0, 2.0]),
        action_names=_ACTIONS,
        E=np.array([1.0, 3.0]),
    )
    assert np.allclose(model.A.sum(axis=0), 1.0)
    for action in range(model.n_actions):
        assert np.allclose(model.B[:, :, action].sum(axis=0), 1.0)
    np.testing.assert_array_equal(transitions, before)
    assert np.isclose(model.D.sum(), 1.0)
    assert model.E is not None
    assert np.isclose(model.E.sum(), 1.0)
    assert (model.n_observations, model.n_states, model.n_actions) == (2, 2, 2)


def test_constructor_rejects_inconsistent_shapes() -> None:
    with pytest.raises(ValueError):
        # B has the wrong state axes for a two-state model.
        DiscreteModel(
            A=_A,
            B=np.array([[[1.0], [0.0]], [[0.0], [1.0]]]),
            C=_C,
            D=_D,
            action_names=_ACTIONS,
        )
    with pytest.raises(ValueError):
        # D is not a distribution.
        DiscreteModel(A=_A, B=_B, C=_C, D=np.array([0.9, 0.9]), action_names=_ACTIONS)
    with pytest.raises(ValueError):
        # B's action axis must match action_names.
        DiscreteModel.build(A=_A, B=_B, C=_C, D=_D, action_names=("stay",))


def test_constructor_rejects_signed_probability_vectors() -> None:
    with pytest.raises(ValueError, match="D must be nonnegative"):
        DiscreteModel(A=_A, B=_B, C=_C, D=np.array([-0.2, 1.2]), action_names=_ACTIONS)
    with pytest.raises(ValueError, match="E contains negative probabilities"):
        DiscreteModel.build(A=_A, B=_B, C=_C, D=_D, action_names=_ACTIONS, E=[-1.0, -1.0])


def test_pragmatic_agent_tracks_the_preferred_observation() -> None:
    # Observation 0 favours state 0, so staying preserves the preferred outcome.
    assert _agent(_model(), epistemic=False).act(_observation(0), _LEGAL) == "stay"
    # Observation 1 rules out state 0, so flipping restores it.
    assert _agent(_model(), epistemic=False).act(_observation(1), _LEGAL) == "flip"


def test_consecutive_decisions_update_the_belief_through_the_chosen_action() -> None:
    agent = _agent(_model(), epistemic=False)
    assert agent.act(_observation(0), _LEGAL) == "stay"
    # The stay transition leaves the belief at [0.9, 0.1], so observation 1
    # leaves the posterior exactly uniform: both actions score the same
    # predictive distribution and the tie resolves to the first legal action.
    assert agent.act(_observation(1), _LEGAL) == "stay"
    assert agent.decision_count == 2


def test_deterministic_subset_uses_the_model_action_index() -> None:
    agent = _agent(_model(), epistemic=False)
    assert agent.act(_observation(0), LegalActions(("flip",))) == "flip"
    assert agent.act(_observation(1), LegalActions(("flip", "stay"))) == "flip"


def test_masked_actions_preserve_positional_control_indices() -> None:
    model = DiscreteModel.build(
        A=_A, B=_B, C=_C, D=_D, action_names=_ACTIONS, positional_actions=True
    )
    agent = _agent(model, epistemic=False)
    only_flip = LegalActions(("stay", "flip"), np.array([False, True]))
    assert agent.act(_observation(0), only_flip) == "flip"
    assert agent.act(_observation(1), _LEGAL) == "flip"


def test_epistemic_term_changes_the_choice() -> None:
    """The ambiguity term can reverse the pragmatic preference.

    The risk term is a KL divergence toward the softmax of ``C``, so it is
    minimised by *matching* the preference distribution, not by maximising the
    probability of the single best observation. ``hold`` lands on state 1, whose
    observation distribution is closer to the preference distribution but has
    entropy 0.435 nats; ``take`` lands on state 0, whose observation is
    deterministic. The pragmatic ablation therefore picks ``hold``, and the
    ambiguity term reverses that to ``take``.
    """
    hold = np.array([[0.0, 0.0], [1.0, 1.0]])  # [destination, source]
    take = np.array([[1.0, 1.0], [0.0, 0.0]])
    model = DiscreteModel.build(
        A=np.array([[1.0, 0.9], [0.0, 1.0 / 30], [0.0, 1.0 / 30], [0.0, 1.0 / 30]]),
        B=np.stack([hold, take], axis=2),
        C=np.array([0.0, -1.5, -1.5, -1.5]),
        D=np.array([0.5, 0.5]),
        action_names=("hold", "take"),
    )
    legal = LegalActions(actions=("hold", "take"))
    pragmatic = _agent(model, epistemic=False)
    full = _agent(model, epistemic=True)
    assert pragmatic.act(_observation(0), legal) == "hold"
    assert full.act(_observation(0), legal) == "take"


def test_softmax_policy_respects_gamma() -> None:
    model = _model()
    agent = ActiveInferenceAgent(model, epistemic=False, gamma=0.0)
    agent.reset(0, GAME, SeedTree(root_seed=6).generator("pomdp"))
    assert agent.act(_observation(0), _LEGAL) == "stay"
    # A very sharp inverse temperature saturates the softmax onto the argmin.
    sharp = ActiveInferenceAgent(model, epistemic=False, gamma=400.0)
    sharp.reset(0, GAME, SeedTree(root_seed=7).generator("pomdp"))
    assert {sharp.act(_observation(0), _LEGAL) for _ in range(50)} == {"stay"}


def test_batch_act_matches_act_for_deterministic_selection() -> None:
    model = _model()
    agent = _agent(model, epistemic=False)
    observations = [_observation(0), _observation(1), _observation(0)]
    mask = np.ones((3, model.n_actions), dtype=bool)
    indices = agent.batch_act(ObsBatch(observations=observations, legal=_LEGAL), mask)
    assert indices.tolist() == [0, 1, 0]
    assert agent.decision_count == 3
    illegal_mask = np.zeros((3, model.n_actions), dtype=bool)
    with pytest.raises(ValueError):
        agent.batch_act(ObsBatch(observations=observations, legal=_LEGAL), illegal_mask)


def test_observation_contract_requires_the_model_index() -> None:
    agent = _agent(_model(), epistemic=False)
    with pytest.raises(KeyError):
        agent.act(Observation(player=0, visible={"player_total": 15}), LegalActions(("stay",)))
    with pytest.raises(IndexError):
        agent.act(_observation(7), _LEGAL)


def test_act_requires_reset() -> None:
    agent = ActiveInferenceAgent(_model(), deterministic=True)
    with pytest.raises(RuntimeError):
        agent.act(_observation(0), _LEGAL)


def test_constructor_validates_hyperparameters() -> None:
    model = _model()
    with pytest.raises(ValueError):
        ActiveInferenceAgent(model, beta=0.0)
    with pytest.raises(ValueError):
        ActiveInferenceAgent(model, gamma=-1.0)
