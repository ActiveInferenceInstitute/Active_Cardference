"""Tests for horizon planning and the §8.3 ablation ladder (handoff §8.3 rung 7).

The planning model is built so the answer is derivable by hand. Three states:
``cold``, ``hot`` and ``mirror``. Observations are ``bad`` (cold always) and
``good`` (hot with probability 0.6, mirror with probability 1). The agent starts
certain it is cold, which is what the environment shows it.

* ``warm``    cold -> hot,      hot -> hot,      mirror -> cold
* ``commit``  cold -> cold,     hot -> hot,      mirror -> cold
* ``trapdoor`` cold -> mirror,  hot -> hot,      mirror -> cold

``mirror`` looks better than ``hot`` right now and is worth nothing next turn:
every action from ``mirror`` lands back in ``cold``. A myopic agent therefore
takes the trapdoor; a two-step agent pays a slightly worse first observation to
stay somewhere it can keep being paid. Nothing here needs an observation to be
sampled: the trap is temporal, not informational.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.aif import (
    ActiveInferenceAgent,
    DiscreteModel,
    PlanTooLargeError,
    ladder_status,
)
from gnn_cards.api import GameInfo, LegalActions, ObsBatch, Observation
from gnn_cards.core.rng import SeedTree

GAME = GameInfo(name="pomdp", n_players=1, deck="virtual")
_ACTIONS = ("warm", "commit", "trapdoor")
_LEGAL = LegalActions(actions=_ACTIONS)

# o0 = bad, o1 = good. Cold is always bad; hot is good 60% of the time; mirror is
# always good and always a dead end.
_A = np.array([[1.0, 0.6, 0.0], [0.0, 0.4, 1.0]], dtype=np.float64)
_B = np.array(
    [
        # [s'=cold, s'=hot, s'=mirror] per source state, per action
        [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]],  # warm
        [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],  # commit
        [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],  # trapdoor
    ],
    dtype=np.float64,
).transpose(1, 2, 0)
_C = np.array([0.0, 2.0], dtype=np.float64)
_D = np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _model() -> DiscreteModel:
    return DiscreteModel.build(A=_A, B=_B, C=_C, D=_D, action_names=_ACTIONS)


def _observation(index: int) -> Observation:
    return Observation(player=0, visible={}, private={"model_observation_index": index})


def _agent(*, horizon: int, epistemic: bool = False, **kwargs: float) -> ActiveInferenceAgent:
    agent = ActiveInferenceAgent(
        _model(), deterministic=True, epistemic=epistemic, horizon=horizon, **kwargs
    )
    agent.reset(0, GAME, SeedTree(root_seed=31).generator("pomdp"))
    return agent


def test_transition_tensor_is_the_intended_one() -> None:
    """Guard the fixture: a transposed tensor would silently change the answers."""
    assert np.allclose(_B.sum(axis=0), 1.0)
    warm, commit, trapdoor = (int(np.argmax(_B[:, 0, index])) for index in range(3))
    assert (warm, commit, trapdoor) == (1, 0, 2)
    # From mirror every action lands in cold, so mirror is a dead end.
    assert np.allclose(_B[:, 2, :].sum(axis=0), [1.0, 1.0, 1.0])
    assert np.allclose(_B[0, 2, :], 1.0)


def test_myopic_agent_takes_the_dead_end() -> None:
    """One step of lookahead cannot see past the mirror's good observation.

    Scores from the certain-cold belief, pragmatic EFE: warm 0.6539,
    commit 2.1269, trapdoor 0.1269.
    """
    agent = _agent(horizon=1)
    assert str(agent.act(_observation(0), _LEGAL)) == "trapdoor"


def test_two_step_agent_pays_for_position_instead() -> None:
    """Scores, pragmatic EFE with two steps: warm 1.3078, commit 2.2539, trapdoor 2.2539."""
    agent = _agent(horizon=2)
    assert str(agent.act(_observation(0), _LEGAL)) == "warm"


@pytest.mark.parametrize("horizon", [3, 4])
def test_deeper_pragmatic_planning_keeps_the_position(horizon: int) -> None:
    """Pragmatic EFE scores: horizon 3 -> 1.9617 / 3.4348 / 2.3808,
    horizon 4 -> 2.6157 / 4.0887 / 3.5617 (warm / commit / trapdoor)."""
    agent = _agent(horizon=horizon)
    assert str(agent.act(_observation(0), _LEGAL)) == "warm"


def test_full_efe_horizon_swaps_the_choice_in_this_fixture() -> None:
    """A measured interaction, not a general claim: ambiguity changes the answer.

    The hot state is the ambiguous one (its observation is 60/40), and the mirror
    is certain. Under full EFE the one-step scores are warm 1.3269, commit 2.1269,
    trapdoor 0.1269, so the trap is still taken; at two steps they are 2.6539,
    2.2539, 2.2539, so the ambiguity-averse planner prefers to commit and only
    step into the trap afterwards; at three steps the trap wins again. The lesson
    is about this model: the epistemic term is not a substitute for horizon.
    """
    assert str(_agent(horizon=1, epistemic=True).act(_observation(0), _LEGAL)) == "trapdoor"
    assert str(_agent(horizon=2, epistemic=True).act(_observation(0), _LEGAL)) == "commit"
    assert str(_agent(horizon=3, epistemic=True).act(_observation(0), _LEGAL)) == "trapdoor"


def test_horizon_one_matches_the_myopic_score_exactly() -> None:
    """The planner must not perturb the one-step path it replaced."""
    agent = _agent(horizon=1)
    belief = np.array([1.0, 0.0, 0.0])
    indices = list(range(len(_ACTIONS)))
    planned = agent._plan_scores(belief, indices)
    myopic = agent._expected_free_energy(belief, indices)
    assert np.allclose(planned, myopic)


def test_plan_node_cap_refuses_rather_than_truncating() -> None:
    agent = _agent(horizon=3, max_plan_nodes=4)
    with pytest.raises(PlanTooLargeError):
        agent.act(_observation(0), _LEGAL)


def test_horizon_and_cap_are_validated() -> None:
    model = _model()
    with pytest.raises(ValueError):
        ActiveInferenceAgent(model, horizon=0)
    with pytest.raises(ValueError):
        ActiveInferenceAgent(model, max_plan_nodes=0)


def test_horizon_agents_name_themselves_and_declare_a_budget() -> None:
    planned = ActiveInferenceAgent(_model(), horizon=3)
    assert planned.name == "aif-plan3"
    assert planned.compute_budget.wall_ms == pytest.approx(15.0)
    assert "horizon-3" in planned.compute_budget.notes
    learned_planned = ActiveInferenceAgent(_model(), horizon=2, learn_b=True)
    assert learned_planned.name == "aif-learn-b-plan2"


def test_batch_act_refuses_a_horizon_it_cannot_plan() -> None:
    agent = _agent(horizon=2)
    batch = ObsBatch(
        observations=(_observation(0), _observation(0)),
        legal=(_LEGAL, _LEGAL),
    )
    with pytest.raises(NotImplementedError):
        agent.batch_act(batch, np.ones((2, len(_ACTIONS)), dtype=bool))


def test_ladder_status_names_every_rung_and_admits_the_gaps() -> None:
    rungs = ladder_status()
    assert [rung.rung for rung in rungs] == [1, 2, 3, 4, 5, 6, 7]
    status = {rung.rung: rung.status for rung in rungs}
    assert status[1] == "implemented"
    assert status[2] == "implemented"
    assert status[3] == "implemented"
    assert status[4] == "implemented"
    assert status[5] == "implemented"  # sophisticated inference, tested in test_aif_sophisticated
    assert status[6] == "not-implemented"
    assert status[7] == "partial"  # exhaustive lookahead, not MCTS-style policy evaluation
    for rung in rungs:
        assert rung.key and rung.title and rung.detail
        if rung.status == "not-implemented":
            assert "not implemented" in rung.detail
    fields = {"rung", "key", "title", "status", "detail"}
    assert all(set(rung.to_dict()) == fields for rung in rungs)


def test_rung_names_match_the_registry() -> None:
    from gnn_cards.agents.registry import available, build

    names = available()
    for name in ("aif-pragmatic", "aif-full", "aif-learn-a", "aif-learn-b", "aif-learn-ab"):
        assert name in names
    agent = build("aif-plan2", model=_model())
    assert agent.horizon == 2
    agent = build("aif-learn-ab", model=_model())
    assert agent.learn_a and agent.learn_b
    agent = build("aif-si2", model=_model())
    assert agent.horizon == 2 and agent.sophisticated
    with pytest.raises(KeyError):
        build("aif-hier", model=_model())
