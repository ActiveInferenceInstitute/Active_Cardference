"""Renderer tests: NumPy renderer semantics and the cross-renderer check (handoff §9.4).

The NumPy renderer mirrors pymdp 1.0.x exactly: the same factorised inference
algorithm, the same ``H[qo] - E[H(A)]`` information gain, the same
``utility = qo . C`` term, the same policy enumeration. The pymdp cases skip
when the ``aif`` extra is absent; CI installs that extra and checks both cases
explicitly so a skip cannot masquerade as numerical-equivalence evidence.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.aif.derive_ab import derive_model
from gnn_cards.aif.equivalence import (
    assert_equivalent,
    compare_backends,
    compare_sequence,
)
from gnn_cards.aif.model import DerivedModel
from gnn_cards.aif.render_numpy import (
    NumPyRenderer,
    one_hot_observations,
    softmax,
    stable_entropy,
    unobserved,
)
from gnn_cards.aif.render_pymdp import PymdpRenderer
from gnn_cards.gnn.play_documents import PLAY_TEMPLATES

KUHN = {"opponent": "canonical_equilibrium", "policy_len": 3}
BLACKJACK = {"beta": 5.0, "policy_len": 2}


def test_softmax_and_entropy_are_stable() -> None:
    assert np.allclose(softmax(np.array([1000.0, 1000.0])), [0.5, 0.5])
    assert np.allclose(softmax(np.array([-1000.0, -1000.0])), [0.5, 0.5])
    assert stable_entropy(np.array([1.0, 0.0])) == pytest.approx(0.0)
    assert stable_entropy(np.array([0.5, 0.5])) == pytest.approx(np.log(2.0))


def test_observation_encoding_accepts_indices_and_distributions() -> None:
    encoded = one_hot_observations([1, np.array([0.25, 0.75]), 0], [3, 2, 4])
    assert np.array_equal(encoded[0], [0.0, 1.0, 0.0])
    assert np.allclose(encoded[1], [0.25, 0.75])
    assert np.array_equal(encoded[2], [1.0, 0.0, 0.0, 0.0])
    for bad in ([3, 0, 0], [-1, 0, 0]):
        with pytest.raises(ValueError, match="outside"):
            one_hot_observations(bad, [3, 2, 4])


@pytest.mark.parametrize("value", [0.9, -0.1, np.nan, True, np.array(False)])
def test_observation_encoding_rejects_non_discrete_scalars(value: object) -> None:
    with pytest.raises(ValueError, match="finite integer"):
        one_hot_observations([value, 0, 0], [3, 2, 4])


def test_single_modality_posterior_matches_the_closed_form() -> None:
    """A deterministic readout plus a conditioned prior is a one-pass update."""

    model = derive_model("blackjack", 0, BLACKJACK)
    renderer = NumPyRenderer(model)
    posterior = renderer.infer_states([12, 2, 0])
    assert np.asarray(posterior[0])[12] == pytest.approx(1.0)
    assert np.asarray(posterior[1])[2] == pytest.approx(1.0)
    # The dealer has not played and the round is live.
    assert np.asarray(posterior[2])[0] == pytest.approx(1.0)
    assert np.asarray(posterior[3])[0] == pytest.approx(1.0)


def test_kuhn_posterior_keeps_the_without_replacement_conditioning() -> None:
    model = derive_model("kuhn", 0, KUHN)
    renderer = NumPyRenderer(model)
    posterior = renderer.infer_states([2, 0, 0])
    assert np.asarray(posterior[0])[2] == pytest.approx(1.0)
    assert np.asarray(posterior[1])[2] == pytest.approx(0.0)
    assert np.asarray(posterior[1]).sum() == pytest.approx(1.0)


def test_neg_efe_is_information_gain_plus_utility() -> None:
    model = derive_model("kuhn", 0, KUHN)
    renderer = NumPyRenderer(model)
    posterior = renderer.infer_states([1, 0, 0])
    scores = renderer.neg_efe(posterior)
    for index in (0, 5, 7):
        information_gain, utility = renderer.step_terms(posterior, index)
        assert float(scores[index]) == pytest.approx(information_gain + utility)
    assert renderer.model.n_policies() == scores.shape[0]

    # Eq. (aif-policy-posterior) uses unnormalized log preference scores.
    # On this fixed horizon normalization can reverse the sign but preserves
    # every score difference and the posterior over policies.
    log_z = tuple(np.logaddexp.reduce(c) for c in model.C)
    normalized = tuple(c - z for c, z in zip(model.C, log_z, strict=True))
    alternative = NumPyRenderer(replace(model, C=normalized))
    q_pi, _ = renderer.infer_policies(posterior)
    q_normalized, negative_g = alternative.infer_policies(posterior)
    assert np.allclose(scores - negative_g, KUHN["policy_len"] * sum(log_z))
    assert np.any((scores > 0) & (negative_g < 0))
    assert np.allclose(q_pi, q_normalized)


def test_expected_states_is_the_empirical_prior() -> None:
    model = derive_model("blackjack", 0, BLACKJACK)
    renderer = NumPyRenderer(model)
    posterior = renderer.infer_states([12, 2, 0])
    action = [1, 0, 1, 1]
    propagated = renderer.expected_states(posterior, action)
    assert np.allclose(renderer.empirical_prior(action, posterior)[0], propagated[0])
    # Standing keeps the hand and plays the dealer out.
    assert np.asarray(propagated[0])[12] == pytest.approx(1.0)
    assert np.asarray(propagated[2]).sum() == pytest.approx(1.0)
    assert np.asarray(propagated[2])[0] == pytest.approx(0.0)


def test_policy_table_matches_pymdp_enumeration() -> None:
    """Rightmost factor and earliest step vary fastest, as in ``construct_policies``."""

    model = derive_model("blackjack", 0, BLACKJACK)
    table = model.policy_table()
    assert table.shape == (model.n_policies(), 2, 4)
    rows = {index: tuple(int(v) for v in table[index].reshape(-1)) for index in (0, 1, 3, 4, 7)}
    assert rows[0] == (0, 0, 0, 0, 0, 0, 0, 0)  # hit, hit
    assert rows[1] == (0, 0, 0, 0, 0, 0, 0, 1)  # hit, hit; phase flips at t1
    assert rows[3] == (0, 0, 0, 0, 0, 0, 1, 1)  # hit, hit; phase and dealer flip
    assert rows[4] == (0, 0, 0, 0, 1, 0, 0, 0)  # hit, hit; hand flips at t1
    assert rows[7] == (0, 0, 0, 0, 1, 0, 1, 1)  # hit, stand
    assert tuple(int(v) for v in table[63].reshape(-1)) == (1, 0, 1, 1, 1, 0, 1, 1)  # stand, stand


def test_action_marginals_and_selection() -> None:
    model = derive_model("blackjack", 0, BLACKJACK)
    renderer = NumPyRenderer(model)
    posterior = renderer.infer_states([16, 2, 0])
    q_pi, _ = renderer.infer_policies(posterior)
    marginals = renderer.action_marginals(q_pi)
    assert float(marginals[0].sum()) == pytest.approx(1.0)
    assert np.asarray(marginals[1])[0] == pytest.approx(1.0)
    action = renderer.select_action(q_pi)
    assert action[0] == int(np.argmax(marginals[0]))
    assert len(action) == model.n_factors


def test_receipt_records_the_rendered_structure() -> None:
    model = derive_model("kuhn", 0, KUHN)
    renderer = NumPyRenderer(model)
    receipt = renderer.receipt(renderer.infer_states([0, 0, 0]))
    assert receipt["model"] == "kuhn_aif_p1"
    assert receipt["n_policies"] == model.n_policies()
    assert receipt["policy_len"] == model.policy_len
    assert receipt["q_pi_argmax"] is not None
    assert "posterior" not in receipt  # the receipt is compact and JSON-safe
    assert renderer.policies.shape == (model.n_policies(), model.policy_len, model.n_factors)


def test_numpy_and_pymdp_renderers_agree() -> None:
    """Handoff §9.4: posteriors, policy posterior and EFE agree within 1e-6."""

    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    cases = [
        ("kuhn", {**KUHN, "policy_len": 1}, [2, 0, 0]),
        ("kuhn", KUHN, [0, 0, 0]),
        ("blackjack", BLACKJACK, [12, 2, 0]),
        ("blackjack", BLACKJACK, [27, 9, 0]),
        ("blackjack", BLACKJACK, [16, 9, 0]),
    ]
    for game, abstraction, observations in cases:
        model = derive_model(game, 0, abstraction)
        report = compare_backends(model, observations)
        assert report.ok, report.summarize()
        assert report.worst.max_abs_diff < 1e-6
        assert report.to_json()["ok"] is True


def test_numpy_and_pymdp_renderers_agree_over_a_sequence() -> None:
    """The empirical-prior path is compared too, not only one-step updates."""

    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    model = derive_model("kuhn", 0, KUHN)
    report = compare_sequence(
        model,
        [
            ([0, 0, 0], []),
            ([0, 2, 0], [0, 0, 0]),
            ([0, 2, 1], [0, 0, 1]),
        ],
    )
    assert report.ok, report.summarize()
    assert report.steps == 3
    assert_equivalent(report)


@pytest.mark.parametrize("game", sorted(PLAY_TEMPLATES))
def test_pymdp_renders_play_models_without_changing_declared_transitions(game: str) -> None:
    """Play-profile transitions omit the current consequence state."""

    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    numpy_agent = build_game_gnn_agent(game, seat=0, backend="numpy")
    pymdp_agent = build_game_gnn_agent(game, seat=0, backend="pymdp")
    assert numpy_agent.model is pymdp_agent.model
    assert pymdp_agent.model.b_dependencies == ((0,), (0,))

    for cue in (0, 2):
        evidence = (cue, unobserved(3))
        reference = numpy_agent.decide(evidence)
        actual = pymdp_agent.decide(evidence)
        np.testing.assert_allclose(actual.prior, reference.prior, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.posterior, reference.posterior, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.neg_efe, reference.neg_efe, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual.q_pi, reference.q_pi, rtol=0, atol=1e-12)


def test_pymdp_adds_self_axes_in_factor_dependency_order() -> None:
    """Both factors can lack a self axis, and their dimensions can differ."""

    pytest.importorskip("pymdp", reason="the pymdp renderer needs the 'aif' extra")
    model = DerivedModel(
        name="cross-dependent transitions", factor_names=("one", "two"), factor_dims=(2, 3),
        modality_names=("one", "two"), modality_dims=(2, 3),
        control_names=("one", "two"), control_dims=(1, 1),
        a_dependencies=((0,), (1,)), b_dependencies=((1,), (0,)),
        A=(np.eye(2), np.eye(3)),
        B=(np.array([[.3, .4, .5], [.7, .6, .5]])[..., None],
           np.array([[.1, .2], [.35, .4], [.55, .4]])[..., None]),
        C=(np.array([0., 1.]), np.array([-1., 0., 1.])),
        D=(np.array([.7, .3]), np.array([.2, .4, .4])),
        E=np.ones(1),
    )
    numpy_renderer = NumPyRenderer(model)
    pymdp_renderer = PymdpRenderer(model)
    evidence = (0, unobserved(3))
    q_numpy = numpy_renderer.infer_states(evidence)
    q_pymdp = pymdp_renderer.infer_states(evidence)
    for expected, actual in zip(q_numpy, q_pymdp, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    for expected, actual in zip(
        numpy_renderer.empirical_prior((0, 0), q_numpy),
        pymdp_renderer.empirical_prior((0, 0), q_pymdp),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        pymdp_renderer.infer_policies(q_pymdp), numpy_renderer.infer_policies(q_numpy),
        rtol=0, atol=1e-12,
    )
