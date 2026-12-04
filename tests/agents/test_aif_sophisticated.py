"""Tests for sophisticated inference: planning through the agent's own future beliefs.

Handoff §8.3 rung 5. The fixture is a six-state POMDP built so the answer is
derivable by hand.

* states: ``u_good``/``u_bad`` (the agent is one of these and cannot tell which),
  ``s_good``/``s_bad`` (the identity is visible), and the absorbing ``win``/``lose``.
* observations: ``flat`` (from either unidentified state), ``good-signal``,
  ``bad-signal``, ``win``, ``lose``.
* actions: ``probe`` moves an unidentified state to the corresponding visible one,
  so the *next* observation names the state; ``commit`` pays out by state, winning
  from good and losing from bad; ``skip`` changes nothing.

Probing is what makes the state observable, which is how information gathering is
written in a POMDP whose observation channel is a property of the state.

Pragmatic EFE scores from the unidentified belief ``(0.5, 0.5, 0, 0, 0, 0)``:

* one step: probe 0.9163, commit 0.8097, skip 6.9078; the agent commits blind,
  because a coin flip over the two outcomes is closer to its preferences than a
  coin flip over the two signals.
* two steps, belief propagation only: probe 1.7260, commit 1.6195, skip 7.7175;
  it still commits blind, because that planner charges every plan the same
  continuation (the best single action under the belief the plan predicts), so
  the ranking is decided by the first step alone.
* two steps, observation-conditioned: probe 2.0676, commit 2.3126, skip 7.7175;
  now probing wins. The branched plan commits on a good signal (paying 0.6931)
  and skips on a bad one (1.6094) instead of running into the 2.313 loss, and that
  asymmetry is what the propagation planner cannot see.

The scores quoted here are recomputed by the tests below.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.aif import ActiveInferenceAgent, DiscreteModel, PlanTooLargeError
from gnn_cards.api import GameInfo, LegalActions, Observation
from gnn_cards.core.rng import SeedTree

GAME = GameInfo(name="pomdp", n_players=1, deck="virtual")
_ACTIONS = ("probe", "commit", "skip")
_LEGAL = LegalActions(actions=_ACTIONS)

_U_GOOD, _U_BAD, _S_GOOD, _S_BAD, _WIN, _LOSE = range(6)
_FLAT, _GOOD_SIGNAL, _BAD_SIGNAL, _WIN_OBS, _LOSE_OBS = range(5)
_N_STATES = 6

# One column per state, one row per observation.
_A = np.zeros((5, 6), dtype=np.float64)
_A[_FLAT, _U_GOOD] = 1.0
_A[_FLAT, _U_BAD] = 1.0
_A[_GOOD_SIGNAL, _S_GOOD] = 1.0
_A[_BAD_SIGNAL, _S_BAD] = 1.0
_A[_WIN_OBS, _WIN] = 1.0
_A[_LOSE_OBS, _LOSE] = 1.0


def _columns(targets: dict[int, int]) -> np.ndarray:
    """Build one ``B[:, :, action]`` from a source state -> successor map."""
    matrix = np.zeros((_N_STATES, _N_STATES), dtype=np.float64)
    for source, successor in targets.items():
        matrix[successor, source] = 1.0
    return matrix


_PROBE = _columns(
    {
        _U_GOOD: _S_GOOD,
        _U_BAD: _S_BAD,
        _S_GOOD: _S_GOOD,
        _S_BAD: _S_BAD,
        _WIN: _WIN,
        _LOSE: _LOSE,
    }
)
_COMMIT = _columns(
    {
        _U_GOOD: _WIN,
        _U_BAD: _LOSE,
        _S_GOOD: _WIN,
        _S_BAD: _LOSE,
        _WIN: _WIN,
        _LOSE: _LOSE,
    }
)
_SKIP = np.eye(_N_STATES, dtype=np.float64)
_B = np.stack([_PROBE, _COMMIT, _SKIP], axis=2)
# Preferences are set as the log of their softmax: 0.001 flat, 0.2 per signal,
# 0.5 win, 0.099 lose. The flat observation is nearly excluded, which is what makes
# skipping unattractive, and the win/lose pair is close enough to the centre that a
# blind coin flip beats a signal coin flip under one-step planning.
_C = np.log(np.array([0.001, 0.2, 0.2, 0.5, 0.099], dtype=np.float64))
_D = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

_IDENTIFIED_GOOD = "identified-good belief"
_UNCERTAIN = np.array([0.5, 0.5, 0.0, 0.0, 0.0, 0.0])


def _model() -> DiscreteModel:
    return DiscreteModel.build(A=_A, B=_B, C=_C, D=_D, action_names=_ACTIONS)


def _observation(index: int) -> Observation:
    return Observation(player=0, visible={}, private={"model_observation_index": index})


def _agent(*, horizon: int, sophisticated: bool, **kwargs: float) -> ActiveInferenceAgent:
    agent = ActiveInferenceAgent(
        _model(),
        deterministic=True,
        epistemic=False,
        horizon=horizon,
        sophisticated=sophisticated,
        **kwargs,
    )
    agent.reset(0, GAME, SeedTree(root_seed=41).generator("pomdp"))
    return agent


def test_structure_is_the_intended_one() -> None:
    """Guard the fixture: probing reveals, committing pays by state, skip is inert."""
    assert np.allclose(_B.sum(axis=0), 1.0)
    assert np.allclose(_A.sum(axis=0), 1.0)
    assert _B[_S_GOOD, _U_GOOD, 0] == pytest.approx(1.0)
    assert _B[_S_BAD, _U_BAD, 0] == pytest.approx(1.0)
    assert _B[_WIN, _S_GOOD, 1] == pytest.approx(1.0)
    assert _B[_LOSE, _S_BAD, 1] == pytest.approx(1.0)
    assert np.allclose(_B[:, :, 2], np.eye(_N_STATES))
    # An unidentified state looks flat; a visible one names itself.
    assert _A[_FLAT, _U_GOOD] == pytest.approx(1.0)
    assert _A[_FLAT, _U_BAD] == pytest.approx(1.0)
    assert _A[_GOOD_SIGNAL, _S_GOOD] == pytest.approx(1.0)


def test_one_step_agent_commits_blind() -> None:
    agent = _agent(horizon=1, sophisticated=False)
    assert str(agent.act(_observation(_FLAT), _LEGAL)) == "commit"


def test_two_step_agent_without_observation_branches_still_commits_blind() -> None:
    """Belief propagation alone cannot see that looking first is worth anything."""
    agent = _agent(horizon=2, sophisticated=False)
    assert str(agent.act(_observation(_FLAT), _LEGAL)) == "commit"


def test_sophisticated_agent_probes_before_committing() -> None:
    agent = _agent(horizon=2, sophisticated=True)
    assert str(agent.act(_observation(_FLAT), _LEGAL)) == "probe"


def test_edge_invariance_of_the_fixture() -> None:
    """A probe is only worth it because the outcomes behave asymmetrically."""
    assert _C[_WIN_OBS] > _C[_GOOD_SIGNAL] > _C[_LOSE_OBS] > _C[_FLAT]
    preference = np.exp(_C - _C.max())
    preference = preference / preference.sum()
    assert preference[_WIN_OBS] == pytest.approx(0.5, abs=1e-12)
    assert preference[_LOSE_OBS] == pytest.approx(0.099, abs=1e-12)
    assert _B[_WIN, _U_GOOD, 1] == pytest.approx(1.0)
    assert _B[_LOSE, _U_BAD, 1] == pytest.approx(1.0)


def test_quoted_scores_are_reproduced() -> None:
    """Recompute the three-way comparison the module docstring quotes."""
    indices = list(range(len(_ACTIONS)))
    one_step = _agent(horizon=1, sophisticated=False)._plan_scores(_UNCERTAIN, indices)
    propagated = _agent(horizon=2, sophisticated=False)._plan_scores(_UNCERTAIN, indices)
    branched = _agent(horizon=2, sophisticated=True)._plan_scores(_UNCERTAIN, indices)
    assert np.allclose(one_step, [0.9163, 0.8097, 6.9078], atol=5e-4)
    assert np.allclose(propagated, [1.7260, 1.6195, 7.7175], atol=5e-4)
    assert np.allclose(branched, [2.0676, 2.3126, 7.7175], atol=5e-4)
    assert _ACTIONS[int(np.argmin(one_step))] == "commit"
    assert _ACTIONS[int(np.argmin(propagated))] == "commit"
    assert _ACTIONS[int(np.argmin(branched))] == "probe"


def test_propagation_charge_the_same_continuation_to_every_plan() -> None:
    """The default planner cannot separate plans whose first steps differ in information."""
    indices = list(range(len(_ACTIONS)))
    agent = _agent(horizon=2, sophisticated=False)
    one_step = agent._expected_free_energy(_UNCERTAIN, indices)
    propagated = agent._plan_scores(_UNCERTAIN, indices)
    assert np.allclose(propagated - one_step, float(np.min(one_step)))


def test_sophisticated_continuations_are_observation_expectations() -> None:
    """Pin the mechanism: each continuation is the branch expectation, not one shared number."""
    indices = list(range(len(_ACTIONS)))
    agent = _agent(horizon=2, sophisticated=True)
    one_step = agent._expected_free_energy(_UNCERTAIN, indices)
    branched = agent._plan_scores(_UNCERTAIN, indices)

    def certain(state: int) -> np.ndarray:
        belief = np.zeros(_N_STATES, dtype=np.float64)
        belief[state] = 1.0
        return belief

    good = agent._branch_value(certain(_S_GOOD), indices, 1, [0])
    bad = agent._branch_value(certain(_S_BAD), indices, 1, [0])
    win = agent._branch_value(certain(_WIN), indices, 1, [0])
    lose = agent._branch_value(certain(_LOSE), indices, 1, [0])
    assert good == pytest.approx(np.log(1.0 / 0.5))  # committing on a good signal
    assert bad == pytest.approx(np.log(1.0 / 0.2))  # skipping on a bad one
    assert win == pytest.approx(np.log(1.0 / 0.5))  # the win observation arrives either way
    assert lose == pytest.approx(np.log(1.0 / 0.099))  # no action escapes the loss

    expected = np.array(
        [
            0.5 * good + 0.5 * bad,  # probed: the signal is good or bad with equal chance
            0.5 * win + 0.5 * lose,  # committed: the outcome is win or lose
            float(np.min(one_step)),  # skipped: the belief is unchanged, so the branch repeats it
        ]
    )
    assert np.allclose(branched - one_step, expected)


def test_sophisticated_planner_acts_on_what_it_will_learn() -> None:
    """A good signal buys the commitment; a bad one only buys an idle action."""
    indices = list(range(len(_ACTIONS)))
    agent = _agent(horizon=2, sophisticated=True)
    assert str(agent.act(_observation(_FLAT), _LEGAL)) == "probe"
    assert str(agent.act(_observation(_GOOD_SIGNAL), _LEGAL)) == "commit"

    other = _agent(horizon=2, sophisticated=True)
    assert str(other.act(_observation(_FLAT), _LEGAL)) == "probe"
    bad_belief = np.zeros(_N_STATES, dtype=np.float64)
    bad_belief[_S_BAD] = 1.0
    scores = other._plan_scores(bad_belief, indices)
    commit = _ACTIONS.index("commit")
    assert scores[commit] > scores[_ACTIONS.index("skip")]
    assert str(other.act(_observation(_BAD_SIGNAL), _LEGAL)) != "commit"


def test_horizon_one_ignores_the_planner_flag() -> None:
    """With no future step there is no branch to take, so both planners agree."""
    indices = list(range(len(_ACTIONS)))
    plain = _agent(horizon=1, sophisticated=False)._plan_scores(_UNCERTAIN, indices)
    sophisticated = _agent(horizon=1, sophisticated=True)._plan_scores(_UNCERTAIN, indices)
    assert np.allclose(plain, sophisticated)


def test_observation_branches_are_counted_against_the_node_cap() -> None:
    """The sophisticated planner must fail loudly rather than quietly truncate a branch."""
    agent = _agent(horizon=3, sophisticated=True, max_plan_nodes=8)
    with pytest.raises(PlanTooLargeError):
        agent.act(_observation(_FLAT), _LEGAL)


def test_sophisticated_agents_name_themselves_and_declare_the_budget() -> None:
    agent = ActiveInferenceAgent(_model(), horizon=2, sophisticated=True)
    assert agent.name == "aif-si2"
    assert "through the agent's own future beliefs" in agent.compute_budget.notes
    learned = ActiveInferenceAgent(_model(), horizon=2, sophisticated=True, learn_b=True)
    assert learned.name == "aif-learn-b-si2"


def _mean_payoff(*, sophisticated: bool, horizon: int, episodes: int, seed: int) -> float:
    """Run realised episodes against the true model and return the mean payoff.

    The environment, not the agent's preferences, decides the payoff: ``commit``
    pays +1 from a good state and -1 from a bad one, and the absorbing outcome ends
    the episode. An agent that never commits earns nothing, so a strategy cannot
    profit by refusing to act.
    """
    rng = SeedTree(root_seed=seed).generator("episode")
    agent = _agent(horizon=horizon, sophisticated=sophisticated)
    total = 0.0
    for _ in range(episodes):
        agent.reset(0, GAME, SeedTree(root_seed=seed).generator("agent"))
        state = _U_GOOD if int(rng.integers(2)) == 0 else _U_BAD
        payoff = 0.0
        observation = int(rng.choice(_A.shape[0], p=_A[:, state]))
        for _ in range(3):
            action = str(agent.act(_observation(observation), _LEGAL))
            state = int(rng.choice(_N_STATES, p=_B[:, state, _ACTIONS.index(action)]))
            if state in (_WIN, _LOSE):
                payoff = 1.0 if state == _WIN else -1.0
                break
            observation = int(rng.choice(_A.shape[0], p=_A[:, state]))
        total += payoff
    return total / episodes


def test_gathering_information_earns_a_positive_mean_payoff() -> None:
    """Two thousand realised episodes, one strategy difference.

    Committing blind is a coin flip and earns nothing on average; probing first and
    committing only on a good signal wins about half the episodes and loses almost
    none, so the mean payoff is near +0.5.
    """
    blind = _mean_payoff(sophisticated=False, horizon=2, episodes=2000, seed=47)
    looking = _mean_payoff(sophisticated=True, horizon=2, episodes=2000, seed=47)
    assert blind == pytest.approx(0.0, abs=0.05)
    assert looking > 0.4
    assert looking - blind > 0.4
