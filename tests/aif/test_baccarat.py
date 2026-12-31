"""Baccarat tests: the exact eight-deck analyzer and the bet-choice agent.

Handoff §11.5 requires the exact enumeration to reproduce the classical baccarat
edges (banker 1.06%, player 1.24%, tie 14.4% at 8:1), and §10.4 asks for an
observation-only control where the epistemic term carries no decision weight. The
test that matters here is the sequence: the same enumeration that produces the
published probabilities produces the pragmatic expected free energy of each bet,
and the bet the agent prefers is the bet with the best edge.

The cross-check against the games lane's analyzer runs as soon as
``gnn_cards.eval.baccarat_exact.edges`` is implemented; while it raises
``NotImplementedError`` the check is skipped rather than silently passing.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.aif.derive_baccarat import (
    BACCARAT_BETS,
    BACCARAT_DIMS,
    BACCARAT_OUTCOMES,
    BACCARAT_SETTLEMENT_LABELS,
    BACCARAT_SETTLEMENT_PAYOFFS,
    baccarat_edges,
    baccarat_model,
    baccarat_outcome_distribution,
)
from gnn_cards.aif.render_numpy import NumPyRenderer

# Classical values for the standard eight-deck game (handoff §11.5).
PUBLISHED_HOUSE_EDGE = {"banker": 1.06, "player": 1.24, "tie": 14.36}


def _renderer(*, beta: float = 1.0, info_gain: bool = False) -> NumPyRenderer:
    model = baccarat_model(BACCARAT_DIMS, beta=beta, policy_len=1)
    return NumPyRenderer(model, use_states_info_gain=info_gain)


def _policy_index(renderer: NumPyRenderer, bet: int) -> int:
    table = np.asarray(renderer.policies)
    for index in range(table.shape[0]):
        if tuple(int(value) for value in table[index].reshape(-1)) == (0, bet, 0):
            return index
    raise AssertionError(f"bet policy {bet} is missing")


def test_exact_distribution_matches_the_published_edges() -> None:
    """The exact enumeration reproduces the classical baccarat numbers (§11.5)."""

    distribution = baccarat_outcome_distribution("eight_deck")
    banker, player, tie = (float(value) for value in distribution)
    assert banker == pytest.approx(0.458597, abs=1e-6)
    assert player == pytest.approx(0.446247, abs=1e-6)
    assert tie == pytest.approx(0.095156, abs=1e-6)
    assert float(distribution.sum()) == pytest.approx(1.0, abs=1e-12)

    edges = baccarat_edges(distribution)
    for bet, edge in edges.items():
        assert 100 * abs(edge) == pytest.approx(PUBLISHED_HOUSE_EDGE[bet], abs=0.01)


def test_pragmatic_efe_is_the_exact_edge_of_the_bet() -> None:
    """With info gain off, each bet's EFE is exactly its expected profit."""

    renderer = _renderer()
    edges = baccarat_edges()
    posterior = [
        np.asarray(renderer.model.D[0]),
        np.asarray(renderer.model.D[1]),
        np.asarray(renderer.model.D[2]),
    ]
    _, neg_efe = renderer.infer_policies(posterior)
    for bet, label in enumerate(BACCARAT_BETS):
        assert float(neg_efe[_policy_index(renderer, bet)]) == pytest.approx(
            edges[label], abs=1e-12
        )
    # Banker is the least bad bet, so it wins the posterior.
    assert int(np.argmax(neg_efe)) == _policy_index(renderer, BACCARAT_BETS.index("banker"))


def test_banker_and_player_bets_share_an_information_gain_and_the_tie_is_quieter() -> None:
    """Observations are bet-specific: the tie settlement is a lower-entropy variable."""

    renderer = _renderer(info_gain=True)
    posterior = [
        np.asarray(renderer.model.D[0]),
        np.asarray(renderer.model.D[1]),
        np.asarray(renderer.model.D[2]),
    ]
    gains = {
        label: renderer.step_terms(posterior, _policy_index(renderer, bet))[0]
        for bet, label in enumerate(BACCARAT_BETS)
    }
    assert gains["banker"] == pytest.approx(gains["player"], abs=1e-12)
    assert gains["tie"] < gains["banker"]
    # The banker/player ordering is decided by the pragmatic term alone.
    _, neg_efe = renderer.infer_policies(posterior)
    banker, player = _policy_index(renderer, 0), _policy_index(renderer, 1)
    edges = baccarat_edges()
    assert float(neg_efe[banker]) - float(neg_efe[player]) == pytest.approx(
        edges["banker"] - edges["player"], abs=1e-12
    )


def test_full_efe_ranking_agrees_with_the_edge_ranking() -> None:
    renderer = _renderer(info_gain=True)
    posterior = [
        np.asarray(renderer.model.D[0]),
        np.asarray(renderer.model.D[1]),
        np.asarray(renderer.model.D[2]),
    ]
    _, neg_efe = renderer.infer_policies(posterior)
    edges = baccarat_edges()
    scores = {
        label: float(neg_efe[_policy_index(renderer, bet)])
        for bet, label in enumerate(BACCARAT_BETS)
    }
    assert sorted(scores, key=lambda label: scores[label]) == sorted(
        edges, key=lambda label: edges[label]
    )


def test_settlement_likelihood_is_deterministic_and_bet_dependent() -> None:
    """Each (outcome, bet) column is one-hot, and a tie pushes player and banker bets."""

    model = baccarat_model(BACCARAT_DIMS, beta=1.0, policy_len=1)
    likelihood = model.A[0]
    assert likelihood.shape == (len(BACCARAT_SETTLEMENT_LABELS), 3, 3, 2)
    assert np.allclose(likelihood[0, :, :, 0], 1.0)  # "ongoing" while the bet is placed
    assert np.allclose(likelihood[0, :, :, 1], 0.0)  # and never again once resolved
    assert float(model.C[0][0]) == 0.0
    assert tuple(float(value) for value in model.C[0]) == BACCARAT_SETTLEMENT_PAYOFFS
    # Resolved columns: the settlement is a function of the outcome and the bet.
    banker_outcome = BACCARAT_OUTCOMES.index("banker")
    tie_outcome = BACCARAT_OUTCOMES.index("tie")
    banker_bet = BACCARAT_BETS.index("banker")
    player_bet = BACCARAT_BETS.index("player")
    tie_bet = BACCARAT_BETS.index("tie")
    assert likelihood[3, banker_outcome, banker_bet, 1] == 1.0  # banker bet pays 0.95
    assert likelihood[1, banker_outcome, player_bet, 1] == 1.0  # player bet loses
    assert likelihood[1, banker_outcome, tie_bet, 1] == 1.0  # tie bet loses
    assert likelihood[5, tie_outcome, tie_bet, 1] == 1.0  # tie bet pays 8:1
    assert likelihood[2, tie_outcome, banker_bet, 1] == 1.0  # banker bet pushes on a tie
    assert likelihood[2, tie_outcome, player_bet, 1] == 1.0  # player bet pushes on a tie


def test_phase_resolves_once_and_the_bet_is_set_by_the_control() -> None:
    model = baccarat_model(BACCARAT_DIMS, beta=1.0, policy_len=1)
    phase = model.B[2]
    assert phase[1, 0, 0] == 1.0
    assert phase[1, 1, 0] == 1.0
    assert phase[0, 0, 0] == 0.0
    bet = model.B[1]
    for action in range(3):
        assert np.allclose(bet[action, :, action], 1.0)
    # The outcome is not controllable: every action slice is the same.
    assert np.allclose(model.B[0][:, :, 0], np.eye(3))


def test_infinite_shoe_is_a_documented_simplification() -> None:
    """The stationary shoe keeps the rank frequencies and drops only depletion."""

    exact_distribution = baccarat_outcome_distribution("eight_deck")
    stationary_distribution = baccarat_outcome_distribution("infinite")
    # Ten, jack, queen and king all count as zero, so the with-replacement draw
    # is 4/13 for zero and 1/13 for each other value. Removing depletion alone
    # moves no outcome probability by more than a few parts in ten thousand; a
    # draw that is uniform over the ten values moves the tie by over six in a
    # thousand.
    assert np.max(np.abs(stationary_distribution - exact_distribution)) < 5e-4
    assert np.allclose(stationary_distribution, [0.458428, 0.446147, 0.095426], atol=5e-6)
    exact = baccarat_edges(exact_distribution)
    stationary = baccarat_edges(stationary_distribution)
    assert 100 * abs(stationary["banker"] - exact["banker"]) < 0.1
    assert 100 * abs(stationary["player"] - exact["player"]) < 0.1
    # The tie bet is the sensitivity: depletion moves it by about a quarter point.
    assert 0.2 < 100 * abs(stationary["tie"] - exact["tie"]) < 0.3
    for edges in (exact, stationary):
        assert edges["tie"] < edges["player"] < edges["banker"] < 0.0
    model = baccarat_model(BACCARAT_DIMS, beta=1.0, policy_len=1, shoe="infinite")
    assert model.metadata["shoe"] == "infinite"


def test_beta_scales_only_the_pragmatic_term() -> None:
    pragmatic = _renderer(beta=100.0)
    posterior = [
        np.asarray(pragmatic.model.D[0]),
        np.asarray(pragmatic.model.D[1]),
        np.asarray(pragmatic.model.D[2]),
    ]
    _, neg_efe = pragmatic.infer_policies(posterior)
    edges = baccarat_edges()
    for bet, label in enumerate(BACCARAT_BETS):
        assert float(neg_efe[_policy_index(pragmatic, bet)]) == pytest.approx(
            100.0 * edges[label], abs=1e-9
        )


def test_games_lane_analyzer_agrees_when_available() -> None:
    """Cross-check the games lane's exact analyzer once it lands (handoff §11.5).

    The two layers report the same quantity with opposite signs on purpose:
    ``baccarat_edges`` returns the *bettor's* expected profit per unit staked
    (negative when the house has the advantage), while
    ``baccarat_exact.edges`` returns the *house edge*, defined as ``-EV`` so a
    positive value is the house's advantage. Negating the games lane's value
    compares the same quantity in the same convention.
    """

    from gnn_cards.eval import baccarat_exact

    try:
        edges = baccarat_exact.edges()
    except NotImplementedError as exc:  # the games lane owns the implementation
        pytest.skip(f"games-lane baccarat analyzer is not implemented yet: {exc}")
    for bet, edge in baccarat_edges().items():
        assert -float(edges[bet]) == pytest.approx(edge, abs=1e-6)


def test_pymdp_renderer_agrees_on_baccarat() -> None:
    """Cross-renderer equivalence for the baccarat model (handoff §9.4)."""

    pytest.importorskip("pymdp")
    from gnn_cards.aif.equivalence import assert_equivalent, compare_backends

    model = baccarat_model(BACCARAT_DIMS, beta=1.0, policy_len=1)
    report = compare_backends(model, [0])  # the settlement is "ongoing" before the deal
    assert report.ok, report.summarize()
    assert_equivalent(report)
