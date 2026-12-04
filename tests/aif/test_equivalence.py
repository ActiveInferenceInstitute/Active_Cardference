"""Cross-renderer equivalence and the GNN-document agent (handoff §9.4, Appendix B).

The equivalence checks compare the NumPy renderer against pymdp 1.0.x on the
same derived model: posteriors, policy posterior and negative expected free
energy must agree to ``1e-6``. Multi-step sequences exercise the empirical
prior path (``update_empirical_prior``), which is where a renderer most easily
diverges. The pymdp cases are skipped when the ``aif`` extra is absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gnn_cards.aif.derive_ab import derive_model
from gnn_cards.aif.equivalence import (
    DEFAULT_TOLERANCE,
    Difference,
    EquivalenceReport,
    assert_equivalent,
    compare_backends,
    compare_sequence,
)
from gnn_cards.aif.gnn_binding import (
    GNNBindingError,
    GNNPOMDPAgent,
    load_gnn_agent,
    load_gnn_model,
)
from gnn_cards.api import GameInfo, LegalActions, ObsBatch, Observation, PublicOrPrivateEvent
from gnn_cards.gnn import BLACKJACK_TEMPLATE

KUHN = {"opponent": "canonical_equilibrium", "policy_len": 3}
BLACKJACK = {"beta": 5.0, "policy_len": 2}
KUHN_SPEC = Path(__file__).resolve().parents[2] / "specs" / "kuhn_aif_p1.gnn.md"


def test_difference_and_report_api() -> None:
    tight = Difference(name="posterior[hand]", max_abs_diff=1e-9, n_compared=30)
    loose = Difference(name="q_pi", max_abs_diff=1e-3, n_compared=64)
    assert tight.within(DEFAULT_TOLERANCE)
    assert not loose.within(DEFAULT_TOLERANCE)
    report = EquivalenceReport(
        model="blackjack_aif_p1",
        backend="pymdp",
        tolerance=DEFAULT_TOLERANCE,
        differences=(tight, loose),
    )
    assert not report.ok
    assert report.worst is loose
    payload = report.to_json()
    assert payload["ok"] is False
    assert payload["worst"] == {"name": "q_pi", "max_abs_diff": pytest.approx(1e-3)}
    assert payload["differences"]["q_pi"]["within"] is False
    with pytest.raises(AssertionError, match="q_pi"):
        assert_equivalent(report)
    assert_equivalent(
        EquivalenceReport(
            model="blackjack_aif_p1",
            backend="pymdp",
            tolerance=DEFAULT_TOLERANCE,
            differences=(tight,),
        )
    )


def test_kuhn_sequence_passes_through_the_empirical_prior() -> None:
    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    model = derive_model("kuhn", 0, KUHN)
    report = compare_sequence(
        model,
        [
            ([2, 0, 0], []),
            ([2, 1, 1], [0, 0, 1]),
            ([2, 2, 0], [0, 0, 0]),
        ],
    )
    assert report.ok, report.summarize()
    assert report.steps == 3
    assert report.worst.max_abs_diff < 1e-6


def test_blackjack_sequence_passes_through_the_empirical_prior() -> None:
    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    model = derive_model("blackjack", 0, BLACKJACK)
    report = compare_sequence(
        model,
        [
            ([12, 2, 0], []),
            ([13, 2, 0], [0, 0, 0, 0]),  # hit: hand grows, dealer still unseen
            ([13, 2, 1], [1, 0, 1, 1]),  # stand: the dealer is played out
        ],
    )
    assert report.ok, report.summarize()
    assert report.steps == 3


def test_sequence_rejects_a_missing_previous_action() -> None:
    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    model = derive_model("kuhn", 0, KUHN)
    with pytest.raises(ValueError, match="previous action"):
        compare_sequence(model, [([0, 0, 0], []), ([0, 0, 0], [])])


def test_tolerance_is_honoured() -> None:
    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    model = derive_model("blackjack", 0, BLACKJACK)
    strict = compare_backends(model, [16, 9, 0], tolerance=1e-12)
    assert strict.ok, strict.summarize()  # agreement is at float64 noise level
    assert strict.to_json()["ok"] is True


def test_agent_loaded_from_the_blackjack_template() -> None:
    agent = load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack", "numpy")
    assert isinstance(agent, GNNPOMDPAgent)
    assert agent.model.name == "blackjack_aif_p1"
    assert agent.compute_budget.node_expansions == agent.model.n_policies() * 2
    assert agent.receipt["document"]["binding"]["game"] == "blackjack"
    assert agent.receipt["document"]["binding"]["deck"] == "french52"
    assert agent.receipt["document"]["structure"]["controls"] == [
        ("u_c0", 2),
        ("u_c1", 1),
        ("u_c2", 2),
        ("u_c3", 2),
    ]
    assert agent.receipt["document"]["conformance_failures"] == []

    decision = agent.decide([12, 2, 0])
    assert decision.policy_index == int(np.argmax(decision.q_pi))
    assert decision.q_pi.sum() == pytest.approx(1.0)
    assert len(decision.neg_efe) == agent.model.n_policies()
    assert len(decision.action_indices) == agent.model.n_factors
    assert agent.history == [decision]

    second = agent.decide([12, 2, 3])
    assert len(agent.history) == 2
    assert second.observations == (12.0, 2.0, 3.0)


def test_agent_reset_clears_beliefs_and_history() -> None:
    agent = load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack", "numpy")
    agent.decide([12, 2, 0])
    agent.observe(PublicOrPrivateEvent(event="deal", player=0))
    agent.end_episode(1.0)
    agent.reset(0, GameInfo("blackjack", 1, "french52", {}, {}), np.random.default_rng(0))
    assert agent.posterior is None
    assert agent.history == []
    assert agent.last_action_indices() == (0, 0, 0, 0)
    # The receipt is an episode-independent audit trail and survives the reset.
    assert agent.receipt["episodes"] == [1.0]
    assert agent.receipt["events"] == [{"player": 0, "event": "'deal'"}]


def test_agent_act_needs_the_game_encoders() -> None:
    agent = load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack", "numpy")
    legal = LegalActions(("hit", "stand"))
    observation = Observation(player=0, visible=(), private=(), history=())
    with pytest.raises(GNNBindingError, match="observation_encoder"):
        agent.act(observation, legal)


def test_agent_plays_through_an_encoder_and_action_map() -> None:
    """The agent's decision reaches the game as a legal action."""

    def encode(obs: Observation, legal: LegalActions) -> list[int]:
        del legal
        hand, upcard, dealer = obs.visible
        return [hand, upcard, dealer]

    def decode(action_indices: tuple[int, ...]) -> str:
        return "hit" if action_indices[0] == 0 else "stand"

    agent = load_gnn_agent(
        BLACKJACK_TEMPLATE,
        "blackjack",
        "numpy",
        observation_encoder=encode,
        action_map=decode,
    )
    legal = LegalActions(("hit", "stand"))
    action = agent.act(Observation(0, (12, 2, 0), (), ()), legal)
    assert action in legal.actions
    assert agent.history[-1].action_indices[0] == (0 if action == "hit" else 1)

    batch = ObsBatch(
        observations=[
            Observation(0, (12, 2, 0), (), ()),
            Observation(0, (16, 9, 0), (), ()),
        ],
        legal=[legal, legal],
    )
    chosen = agent.batch_act(batch, np.ones((2, 2), dtype=bool))
    assert chosen.shape == (2,)
    assert set(chosen.tolist()) <= {0, 1}


def test_agent_falls_back_to_the_next_legal_policy() -> None:
    agent = load_gnn_agent(
        BLACKJACK_TEMPLATE,
        "blackjack",
        "numpy",
        action_map=lambda action_indices: "hit" if action_indices[0] == 0 else "stand",
    )
    agent.decide([12, 2, 0])
    q_pi = agent.history[-1].q_pi
    only_stand = LegalActions(("stand",), np.array([True]))
    assert agent.choose_action(q_pi, only_stand) == "stand"
    assert agent.is_legal("stand", only_stand)
    assert not agent.is_legal("hit", only_stand)
    masked = LegalActions(("hit", "stand"), np.array([False, True]))
    assert agent.choose_action(q_pi, masked) == "stand"


def test_agent_records_and_propagates_the_legal_fallback() -> None:
    encoded = [12, 2, 0]
    agent = load_gnn_agent(
        BLACKJACK_TEMPLATE,
        "blackjack",
        gamma=2.0,
        observation_encoder=lambda obs, legal: encoded,
        action_map=lambda indices: "hit" if indices[0] == 0 else "stand",
    )
    assert agent.renderer.gamma == 2.0
    unrestricted = agent.decide(encoded)
    agent.reset(0, GameInfo("blackjack", 1, "french52"), np.random.default_rng(0))

    actions = ("hit", "stand")
    fallback = 1 - unrestricted.action_indices[0]
    allowed = np.arange(len(actions)) == fallback
    obs = Observation(0, {})
    chosen = agent.batch_act(ObsBatch([obs], [LegalActions(actions)]), allowed[None, :])
    assert chosen.tolist() == [fallback]
    decision = agent.history[-1]
    assert decision.action_indices[0] == fallback
    assert decision.policy_index != unrestricted.policy_index

    prior = agent.renderer.empirical_prior(decision.action_indices, list(decision.posterior))
    expected = agent.renderer.infer_states(encoded, prior)
    actual = agent.infer(encoded)
    for measured, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(measured, reference)


def test_agent_rejects_unplayable_observations_without_advancing_beliefs() -> None:
    agent = load_gnn_agent(
        BLACKJACK_TEMPLATE,
        "blackjack",
        observation_encoder=lambda obs, legal: [12, 2, 0],
        action_map=lambda indices: "hit" if indices[0] == 0 else "stand",
    )
    with pytest.raises(GNNBindingError, match="no policy maps"):
        agent.act(Observation(0, {}), LegalActions(("double",)))
    assert agent.posterior is None
    assert agent.history == []


def test_decision_receipt_preserves_per_modality_distributions() -> None:
    agent = load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack")
    distribution = np.full(5, 0.2)
    decision = agent.decide([12, 2, distribution])
    distribution[:] = 0.0
    assert decision.to_json()["observations"] == [12, 2, [0.2] * 5]


def test_agent_rejects_a_mismatched_game() -> None:
    with pytest.raises(GNNBindingError, match="cards:game"):
        load_gnn_agent(BLACKJACK_TEMPLATE, "kuhn", "numpy")
    with pytest.raises(GNNBindingError, match="unknown backend"):
        load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack", "tensorflow")


def test_agent_runs_on_the_pymdp_backend() -> None:
    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    agent = load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack", "pymdp")
    decision = agent.decide([12, 2, 0])
    numpy_agent = load_gnn_agent(BLACKJACK_TEMPLATE, "blackjack", "numpy")
    reference = numpy_agent.decide([12, 2, 0])
    assert np.allclose(decision.q_pi, reference.q_pi, atol=1e-6)
    assert agent.compute_budget.notes.startswith("pymdp")


def test_committed_kuhn_spec_loads_as_a_model_and_agent() -> None:
    model = load_gnn_model(KUHN_SPEC, opponent_policy="canonical_equilibrium")
    assert model.name == "kuhn_aif_p1"
    assert model.policy_len == 3
    agent = load_gnn_agent(KUHN_SPEC, "kuhn", "numpy", abstraction={"opponent": "always_fold"})
    assert agent.model.metadata["opponent_policy"] == "always_fold"
    assert agent.receipt["document"]["derived"]["name"] == "kuhn_aif_p1"
