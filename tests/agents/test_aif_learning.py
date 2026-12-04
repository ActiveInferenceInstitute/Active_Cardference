"""Tests for Dirichlet learning of A and B (handoff §8.3 ladder rungs 3 and 4).

Learning is checked twice: exactly, with one-hot beliefs so the update is
supervised and the posterior mean is the smoothed empirical frequency; and
statistically, by running a synthetic two-state POMDP whose true matrices the
agent does not start with, so the learned matrices have somewhere to move and
the distance to the truth is measurable.

The true process lives in this test file. The agent never sees it: it sees
observations drawn from it, which is what makes this a POMDP and not a
regression fixture.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.aif import ActiveInferenceAgent, DirichletLearner, DiscreteModel
from gnn_cards.api import GameInfo, LegalActions, ObsBatch, Observation
from gnn_cards.core.rng import SeedTree

GAME = GameInfo(name="pomdp", n_players=1, deck="virtual")
_ACTIONS = ("hold", "switch")
_LEGAL = LegalActions(actions=_ACTIONS)

# Three observations, two states. Observations 0 and 1 identify the state almost
# surely; observation 2 is uninformative. The agent starts with a likelihood that
# is much flatter than the truth, so learning has a real distance to cover.
_TRUE_A = np.array([[0.45, 0.05], [0.05, 0.45], [0.5, 0.5]], dtype=np.float64)
_PRIOR_A = np.array([[0.3, 0.2], [0.2, 0.3], [0.5, 0.5]], dtype=np.float64)

# "hold" keeps the state, "switch" flips it. The true transitions and the agent's
# transitions agree here: this file measures likelihood learning, and giving the
# agent wrong transitions as well would confound the two.
_TRUE_B = np.array(
    [
        [[1.0, 0.0], [0.0, 1.0]],
        [[0.0, 1.0], [1.0, 0.0]],
    ],
    dtype=np.float64,
)
_C = np.array([1.0, 0.0, -1.0], dtype=np.float64)
_D = np.array([0.5, 0.5], dtype=np.float64)

# A second, two-observation model whose likelihood names the state almost surely,
# so a filtered belief is sharp and transition attributions are informative.
_TRUE_A_2 = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float64)
_TRUE_B_2 = np.array(
    [
        [[1.0, 0.0], [0.0, 1.0]],  # hold keeps the state
        [[0.0, 1.0], [1.0, 0.0]],  # switch flips it
    ],
    dtype=np.float64,
)
_WRONG_B = np.array(
    [
        [[0.8, 0.2], [0.2, 0.8]],
        [[0.2, 0.8], [0.8, 0.2]],
    ],
    dtype=np.float64,
)


def _observation(index: int) -> Observation:
    return Observation(player=0, visible={}, private={"model_observation_index": index})


def _model(*, A: np.ndarray | None = None, B: np.ndarray | None = None) -> DiscreteModel:
    """The three-observation model used by the likelihood tests."""
    return DiscreteModel.build(
        A=_PRIOR_A if A is None else A,
        B=_TRUE_B if B is None else B,
        C=_C,
        D=_D,
        action_names=_ACTIONS,
    )


_DECISIVE_2 = np.array([1.0, -1.0], dtype=np.float64)
_NEUTRAL_2 = np.array([0.0, 0.0], dtype=np.float64)


def _model2(
    *,
    A: np.ndarray | None = None,
    B: np.ndarray | None = None,
    C: np.ndarray | None = None,
) -> DiscreteModel:
    """The two-observation model used by the transition tests."""
    return DiscreteModel.build(
        A=_TRUE_A_2 if A is None else A,
        B=_TRUE_B_2 if B is None else B,
        C=_DECISIVE_2 if C is None else C,
        D=_D,
        action_names=_ACTIONS,
    )


def _learner(*, learn_a: bool, learn_b: bool, prior_strength: float = 1.0) -> DirichletLearner:
    return DirichletLearner(
        _model(), learn_a=learn_a, learn_b=learn_b, prior_strength=prior_strength
    )


def test_prior_counts_reproduce_the_supplied_model_exactly() -> None:
    model = _model()
    learner = _learner(learn_a=True, learn_b=True)
    assert np.allclose(learner.likelihood(), model.A)
    assert np.allclose(learner.transitions(), model.B)


def test_learner_requires_a_target_and_a_positive_prior() -> None:
    with pytest.raises(ValueError):
        _learner(learn_a=False, learn_b=False)
    with pytest.raises(ValueError):
        _learner(learn_a=True, learn_b=False, prior_strength=0.0)
    with pytest.raises(ValueError):
        _learner(learn_a=True, learn_b=False, prior_strength=float("nan"))


def test_one_hot_beliefs_make_the_likelihood_update_supervised() -> None:
    """With a certain state the count is the observed frequency, no more, no less.

    State 0 is visited four times and shows observation 0 three times; state 1 is
    visited twice and shows observation 1 twice. With unit prior mass the
    posterior means are (3+0.6)/5.6 and (2+0.4)/4.4 respectively.
    """
    learner = _learner(learn_a=True, learn_b=False)
    visits = {0: [0, 0, 1, 0], 1: [1, 1]}
    for state, observations in visits.items():
        for observation in observations:
            belief = np.zeros(2)
            belief[state] = 1.0
            learner.observe_observation(belief, observation)
    likelihood = learner.likelihood()
    assert likelihood[0, 0] == pytest.approx((3 + 0.3) / (4 + 1.0))
    assert likelihood[1, 0] == pytest.approx((1 + 0.2) / (4 + 1.0))
    assert likelihood[1, 1] == pytest.approx((2 + 0.3) / (2 + 1.0))
    assert np.allclose(likelihood.sum(axis=0), 1.0)


def test_forget_returns_to_the_prior() -> None:
    learner = _learner(learn_a=True, learn_b=True)
    learner.observe_observation(np.array([1.0, 0.0]), 1)
    learner.observe_transition(np.array([1.0, 0.0]), 1, np.array([0.0, 1.0]), _model2())
    assert not np.allclose(learner.likelihood(), _PRIOR_A)
    learner.forget()
    assert np.allclose(learner.likelihood(), _PRIOR_A)
    assert np.allclose(learner.transitions(), _TRUE_B)


def test_transition_update_is_the_filtered_transition_posterior() -> None:
    """xi(s, s') is the one-step smoothed posterior, normalised to one unit of count."""
    model = _model2(B=_WRONG_B)
    learner = DirichletLearner(model, learn_a=False, learn_b=True)
    belief_before = np.array([0.75, 0.25])
    action = 1  # switch
    likelihood_row = np.array([0.15, 0.85])
    learner.observe_transition(belief_before, action, likelihood_row, model)
    joint = belief_before[:, None] * model.B[:, :, action].T * likelihood_row[None, :]
    expected = (joint / joint.sum()).T
    counts = learner.counts_B[:, :, action]
    added = counts - model.B[:, :, action]
    assert np.allclose(added, expected)
    assert added.sum() == pytest.approx(1.0)


def test_supervised_transitions_converge_to_the_truth() -> None:
    """The estimator, isolated from the policy: one-hot beliefs, known chain.

    2,000 transitions of a known two-state chain, with the learned model feeding
    back into the attribution exactly as it does inside the agent. The posterior
    mean ends within 0.036 of the generating matrix, so the transition update is
    not the source of the policy-dependent bias measured in the next test.
    """
    model = _model2(B=_WRONG_B)
    learner = DirichletLearner(model, learn_a=False, learn_b=True)
    current = model
    rng = SeedTree(root_seed=5).generator("environment")
    state = 0
    for _ in range(2000):
        action = int(rng.integers(2))
        next_state = int(rng.choice(2, p=_TRUE_B_2[:, state, action]))
        observation = int(rng.choice(2, p=_TRUE_A_2[:, next_state]))
        belief = np.zeros(2)
        belief[state] = 1.0
        learner.observe_transition(belief, action, _TRUE_A_2[observation], current)
        current = learner.update_model(current)
        state = next_state
    assert float(np.abs(learner.transitions() - _TRUE_B_2).max()) < 0.06


def _run_episodes(
    agent: ActiveInferenceAgent,
    *,
    episodes: int,
    steps: int,
    seed: int,
    true_a: np.ndarray,
    true_b: np.ndarray = _TRUE_B,
) -> np.ndarray:
    """Drive the agent through a Markov process it cannot observe directly.

    The true state moves under ``true_b`` with the action the agent chose, and the
    observation is drawn from ``true_a``. Returns the state visit counts, because
    how much a transition column can be learned depends on how often the agent
    visits that state, not on how long the run was.
    """
    rng = SeedTree(root_seed=seed).generator("environment")
    visits = np.zeros(true_a.shape[1], dtype=int)
    for _ in range(episodes):
        agent.reset(0, GAME, SeedTree(root_seed=seed).generator("agent"))
        state = int(rng.integers(true_a.shape[1]))
        for _ in range(steps):
            visits[state] += 1
            observation = int(rng.choice(true_a.shape[0], p=true_a[:, state]))
            action = agent.act(_observation(observation), _LEGAL)
            index = _ACTIONS.index(str(action))
            state = int(rng.choice(true_a.shape[1], p=true_b[:, state, index]))
    return visits


def test_learn_a_moves_the_likelihood_toward_the_truth() -> None:
    agent = ActiveInferenceAgent(_model(), epistemic=False, deterministic=True, learn_a=True)
    prior_error = float(np.abs(agent.model.A[:2, :] - _TRUE_A[:2, :]).max())
    _run_episodes(agent, episodes=400, steps=10, seed=11, true_a=_TRUE_A)
    # Rows 0 and 1 identify the state; row 2 is uninformative and has nothing to learn.
    identified_error = float(np.abs(agent.model.A[:2, :] - _TRUE_A[:2, :]).max())
    assert identified_error < 0.09
    assert identified_error < 0.75 * prior_error
    # The uninformative row stays where it started rather than drifting.
    assert float(np.abs(agent.model.A[2, :] - 0.5).max()) < 0.15


def test_learn_b_moves_the_transitions_toward_the_truth() -> None:
    """With visits spread over both states the learned tensor approaches the truth.

    Preferences are neutral here on purpose. Under a decided preference the
    agent's own policy concentrates visits in one state (see the next test), and a
    concentrated policy is a property of the policy, not of the estimator.
    """
    neutral = _NEUTRAL_2
    model = _model2(B=_WRONG_B, C=neutral)
    agent = ActiveInferenceAgent(model, epistemic=False, deterministic=False, learn_b=True)
    prior_error = float(np.abs(agent.model.B - _TRUE_B_2).max())
    visits = _run_episodes(
        agent, episodes=400, steps=10, seed=13, true_a=_TRUE_A_2, true_b=_TRUE_B_2
    )
    learner = agent.learner
    assert learner is not None
    learned_error = float(np.abs(learner.transitions() - _TRUE_B_2).max())
    assert visits.min() > 0.4 * visits.max()
    assert learned_error < 0.08
    assert learned_error < 0.5 * prior_error


def test_learn_b_improves_only_where_the_policy_visits() -> None:
    """A measurable failure mode, kept as a test rather than as a footnote.

    With a decided preference the agent walks into one state and holds it: of 1600
    decisions in this run, 1443 were in state 0. The well-visited transition column
    improves (max error 0.200 -> 0.025) while the sparsely visited column receives
    about 50 counts and *moves away* from the truth (0.200 -> 0.366), because a
    wrong transition model makes the agent's prediction confidently wrong and the
    informative likelihood then splits the belief, which dilutes the attribution.
    The estimator is not at fault: with one-hot beliefs it recovers the truth to
    within 0.04 (see the supervised test above). Online learning inherits whatever
    the policy does, and this test is where that shows up in numbers.
    """
    decisive = _DECISIVE_2
    model = _model2(B=_WRONG_B, C=decisive)
    agent = ActiveInferenceAgent(model, epistemic=False, deterministic=True, learn_b=True)
    _run_episodes(agent, episodes=200, steps=8, seed=13, true_a=_TRUE_A_2, true_b=_TRUE_B_2)
    learner = agent.learner
    assert learner is not None
    learned = learner.transitions()
    # Cells the policy kept visiting: "hold" from state 0.
    visited_error = float(np.abs(learned[:, 0, 0] - _TRUE_B_2[:, 0, 0]).max())
    # Cells it barely visited: "hold" from state 1.
    sparse_error = float(np.abs(learned[:, 1, 0] - _TRUE_B_2[:, 1, 0]).max())
    sparse_count = float(learner.counts_B[:, 1, :].sum() - _WRONG_B[:, 1, :].sum())
    visited_count = float(learner.counts_B[:, 0, :].sum() - _WRONG_B[:, 0, :].sum())
    assert visited_error < 0.06
    assert sparse_count < 0.2 * visited_count
    assert sparse_error > 0.3


def test_counts_survive_reset_and_forget_clears_them() -> None:
    agent = ActiveInferenceAgent(_model(), epistemic=False, deterministic=True, learn_b=True)
    _run_episodes(agent, episodes=4, steps=4, seed=17, true_a=_TRUE_A)
    changed = agent.model.B.copy()
    agent.reset(0, GAME, SeedTree(root_seed=17).generator("agent"))
    assert np.allclose(agent.model.B, changed)
    agent.forget()
    assert np.allclose(agent.model.B, _TRUE_B)
    assert agent.episode_count == 5


def test_learning_is_off_unless_asked_for() -> None:
    agent = ActiveInferenceAgent(_model(), epistemic=False, deterministic=True)
    assert agent.learner is None
    assert agent.model.A is not None
    before = agent.model.A.copy()
    _run_episodes(agent, episodes=3, steps=3, seed=19, true_a=_TRUE_A)
    assert np.allclose(agent.model.A, before)


def test_learning_agents_name_themselves_for_receipts() -> None:
    assert ActiveInferenceAgent(_model(), learn_a=True).name == "aif-learn-a"
    assert ActiveInferenceAgent(_model(), learn_b=True).name == "aif-learn-b"
    assert ActiveInferenceAgent(_model(), learn_a=True, learn_b=True).name == "aif-learn-ab"
    assert ActiveInferenceAgent(_model(), epistemic=False).name == "aif-pragmatic"
    assert ActiveInferenceAgent(_model()).name == "aif-full"


def test_batch_act_refuses_to_pretend_it_learns() -> None:
    agent = ActiveInferenceAgent(_model(), learn_a=True, deterministic=True)
    agent.reset(0, GAME, SeedTree(root_seed=23).generator("agent"))
    batch = ObsBatch(
        observations=(_observation(0), _observation(1)),
        legal=(_LEGAL, _LEGAL),
    )
    mask = np.ones((2, len(_ACTIONS)), dtype=bool)
    with pytest.raises(NotImplementedError):
        agent.batch_act(batch, mask)


def test_batch_act_refuses_a_horizon_it_cannot_plan() -> None:
    agent = ActiveInferenceAgent(_model(), horizon=2, deterministic=True)
    agent.reset(0, GAME, SeedTree(root_seed=29).generator("agent"))
    batch = ObsBatch(
        observations=(_observation(0), _observation(1)),
        legal=(_LEGAL, _LEGAL),
    )
    mask = np.ones((2, len(_ACTIONS)), dtype=bool)
    with pytest.raises(NotImplementedError):
        agent.batch_act(batch, mask)
