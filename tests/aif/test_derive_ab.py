"""Derivation tests: structure, stochasticity, and the Kuhn game constants.

The Kuhn model follows the node space the committed specification declares
(``s_f2[6]``: start, p1_check, p1_bet, p2_after_check, terminal_fold,
terminal_showdown). That space is deliberately coarse: it does not separate a
showdown after a check-check from a showdown after a bet-call, and it has no
"fold facing a bet" action for the focal player. The tests below check what the
declared model does; the blackjack model, which is exact, carries the
Bayes-optimality checks in ``test_blackjack_sanity.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.aif.derive_ab import (
    _P1_BET,
    _P1_CHECK,
    _P2_AFTER_CHECK,
    _TERMINAL_FOLD,
    _TERMINAL_SHOWDOWN,
    BLACKJACK_ACTION_NAMES,
    BLACKJACK_DEALER_STATES,
    BLACKJACK_DIMS,
    BLACKJACK_HAND_DIM,
    BLACKJACK_PAYOFFS,
    BLACKJACK_UPCARDS,
    KUHN_ACTION_NAMES,
    KUHN_CARD_LABELS,
    KUHN_DIMS,
    KUHN_ILLEGAL_ACTIONS,
    KUHN_NODE_NAMES,
    KUHN_OUTCOME_VALUES,
    BlackjackShoe,
    KuhnOpponentPolicy,
    ModelDims,
    derive_ab,
    derive_model,
)
from gnn_cards.games.kuhn import CARD_LABELS, OUTCOME_ORDER, TYPE_PRIOR

KUHN = {"opponent": "canonical_equilibrium", "policy_len": 3}
BLACKJACK = {"policy_len": 2, "beta": 1.0}


def _columns_sum_to_one(tensor: np.ndarray) -> bool:
    return bool(np.allclose(tensor.reshape(tensor.shape[0], -1).sum(axis=0), 1.0))


def test_kuhn_structure_matches_the_declared_document() -> None:
    model = derive_model("kuhn", 0, KUHN)
    assert model.factor_dims == KUHN_DIMS.factor_dims
    assert model.modality_dims == KUHN_DIMS.modality_dims
    assert model.control_dims == KUHN_DIMS.control_dims
    assert model.policy_len == 3
    assert model.metadata["node_names"] == KUHN_NODE_NAMES


def test_kuhn_card_labels_and_outcome_values_match_the_game_module() -> None:
    assert KUHN_CARD_LABELS == CARD_LABELS
    assert tuple(KUHN_OUTCOME_VALUES) == tuple(
        value if isinstance(value, int) else 0 for value in OUTCOME_ORDER
    )
    model = derive_model("kuhn", 0, KUHN)
    assert tuple(np.asarray(model.D[0])) == pytest.approx(TYPE_PRIOR)


def test_kuhn_likelihoods_and_transitions_are_column_stochastic() -> None:
    model = derive_model("kuhn", 0, KUHN)
    for tensor in (*model.A, *model.B):
        assert _columns_sum_to_one(tensor)


def test_kuhn_own_card_readout_is_exact() -> None:
    model = derive_model("kuhn", 0, KUHN)
    readout = model.A[0]
    for own in range(3):
        for opponent in range(3):
            for node in range(6):
                assert np.array_equal(readout[:, own, opponent, node], np.eye(3)[own])


def test_kuhn_prior_conditions_on_the_observed_card_without_replacement() -> None:
    model = derive_model("kuhn", 0, KUHN)
    for card in range(3):
        own, opponent, node = model.prior_for([card, 0, 0])
        assert np.asarray(own)[card] == 1.0
        assert np.asarray(opponent)[card] == 0.0
        assert np.asarray(opponent).sum() == pytest.approx(1.0)
        assert np.asarray(node)[0] == 1.0


def test_kuhn_opponent_policy_transitions_follow_the_declared_table() -> None:
    model = derive_model("kuhn", 0, KUHN)
    node = model.B[2]
    p1_check, p1_bet = _P1_CHECK, _P1_BET
    assert node[p1_check, 0, 0] == pytest.approx(1.0)  # pass after the deal
    assert node[p1_bet, 0, 1] == pytest.approx(1.0)  # bet after the deal
    policy = KuhnOpponentPolicy.canonical_equilibrium()
    # The opponent's card is marginalised out, so the aggregate aggression rate
    # is what the node transition must reproduce. Row 0 is "bet after a check",
    # row 1 is "call a bet".
    aggression = policy.marginal_aggression(0)
    assert node[_P2_AFTER_CHECK, p1_check, 0] == pytest.approx(aggression)
    assert node[_TERMINAL_SHOWDOWN, p1_check, 0] == pytest.approx(1.0 - aggression)
    call = policy.marginal_aggression(1)
    assert node[_TERMINAL_SHOWDOWN, p1_bet, 1] == pytest.approx(call)
    assert node[_TERMINAL_FOLD, p1_bet, 1] == pytest.approx(1.0 - call)
    assert model.metadata["opponent_policy"] == "canonical_equilibrium"


def test_kuhn_illegal_action_is_a_placeholder_self_loop() -> None:
    model = derive_model("kuhn", 0, KUHN)
    node = model.B[2]
    for state, action in KUHN_ILLEGAL_ACTIONS:
        assert node[state, state, action] == pytest.approx(1.0)


def test_kuhn_action_names_are_the_declared_order() -> None:
    assert KUHN_ACTION_NAMES == ("pass", "bet")
    assert BLACKJACK_ACTION_NAMES == ("hit", "stand")


def test_blackjack_structure_and_prior() -> None:
    model = derive_model("blackjack", 0, BLACKJACK)
    assert model.factor_dims == BLACKJACK_DIMS.factor_dims
    assert model.modality_dims == BLACKJACK_DIMS.modality_dims
    assert model.control_dims == BLACKJACK_DIMS.control_dims
    assert tuple(np.asarray(model.D[1])) == pytest.approx(
        [4, 4, 4, 4, 4, 4, 4, 4, 16, 4] / np.asarray(52.0, dtype=float)
    )
    assert np.asarray(model.D[0]).sum() == pytest.approx(1.0)
    assert np.asarray(model.D[0]).shape == (BLACKJACK_HAND_DIM,)
    # The opening hand is two cards: bust and settled are unreachable.
    assert np.asarray(model.D[0])[-2:].sum() == 0.0


def test_blackjack_policy_prior_is_supported_on_coherent_rows_only() -> None:
    model = derive_model("blackjack", 0, BLACKJACK)
    coherent = tuple(model.metadata["coherent_policy_indices"])
    prior = np.asarray(model.E)
    assert coherent == (0, 7, 56, 63)
    assert prior[list(coherent)].sum() == pytest.approx(1.0)
    assert prior.sum() == pytest.approx(1.0)
    invalid = tuple(model.metadata["invalid_policy_indices"])
    assert set(coherent) | set(invalid) == set(range(model.n_policies()))
    assert not set(coherent) & set(invalid)


def test_blackjack_dealer_playout_is_a_distribution() -> None:
    shoe = BlackjackShoe()
    for upcard in range(len(BLACKJACK_UPCARDS)):
        weights = shoe.dealer_weights(upcard)
        assert weights.shape == (len(BLACKJACK_DEALER_STATES) - 2,)
        assert weights.sum() == pytest.approx(1.0)
        assert np.all(weights >= 0.0)


def test_blackjack_peeked_shoe_makes_transitions_deterministic() -> None:
    shoe = BlackjackShoe(kind="peeked", next_card=10, dealer_total=20)
    model = derive_model("blackjack", 0, {**BLACKJACK, "shoe": shoe})
    draw_from_four = model.B[0][:, 0, 0, 0]
    assert np.count_nonzero(draw_from_four) == 1
    bust = model.metadata["hand_labels"].index("bust")
    assert draw_from_four[bust] == 0.0
    assert np.count_nonzero(model.B[2][:, 0, 0, 1]) == 1


def test_blackjack_payoffs_are_the_declared_preference() -> None:
    model = derive_model("blackjack", 0, {**BLACKJACK, "beta": 2.5})
    assert tuple(np.asarray(model.C[2])) == pytest.approx(
        tuple(2.5 * value for value in BLACKJACK_PAYOFFS)
    )


def test_derive_ab_returns_the_model_tensors() -> None:
    model = derive_model("kuhn", 0, KUHN)
    a_tensors, b_tensors = derive_ab("kuhn", 0, KUHN)
    assert len(a_tensors) == model.n_modalities
    assert len(b_tensors) == model.n_factors
    for derived, expected in zip(a_tensors, model.A, strict=True):
        assert np.array_equal(derived, expected)


def test_unknown_game_and_unimplemented_method_are_rejected() -> None:
    with pytest.raises(ValueError, match="no derivation for game"):
        derive_model("go-fish", 0, {})
    with pytest.raises(NotImplementedError):
        derive_model("kuhn", 0, {}, method="mc")
    with pytest.raises(ValueError, match="beta"):
        derive_model("blackjack", 0, {"beta": -1.0})


def test_incompatible_declared_dims_are_rejected() -> None:
    wrong = ModelDims(
        factor_names=("s_f0", "s_f1", "s_f2"),
        factor_dims=(3, 3, 7),
        modality_names=("o_m0", "o_m1", "o_m2"),
        modality_dims=(3, 3, 5),
        control_names=("u_c0", "u_c1", "u_c2"),
        control_dims=(1, 1, 2),
    )
    with pytest.raises(ValueError):
        derive_model("kuhn", 0, KUHN, dims=wrong)
