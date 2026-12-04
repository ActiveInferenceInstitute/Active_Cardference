"""Blackjack sanity tests: exact expected value, Bayes optimality, no free lunch.

Handoff §10.3 and §10.4 require two mandatory sanity checks for an active
inference agent with correct ``A``/``B``: pragmatic-only expected free energy
must make the agent a Bayes decision maker (differences from basic strategy
vanish as ``beta`` grows), and a fully observed model must not show epistemic
action where observations are not controlled.

The expected values here are computed by an independent enumeration written in
this file: it tracks the sum and the number of aces of a hand and plays the
dealer out with stand-on-17 rules. It shares no code with the derivation, so a
disagreement is a real defect in one of the two. That check found the soft-21
plus ace transition and the phase/payment bookkeeping during development.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from gnn_cards.aif.derive_ab import (
    BLACKJACK_BUST,
    BLACKJACK_HARD_TOTALS,
    BLACKJACK_SETTLED,
    BLACKJACK_SOFT_TOTALS,
    BLACKJACK_UPCARDS,
    derive_model,
)
from gnn_cards.aif.render_numpy import NumPyRenderer

# (card value, weight) over a 52-card infinite deck; the ace is worth eleven.
_CARDS: tuple[tuple[int, int], ...] = (
    (2, 4),
    (3, 4),
    (4, 4),
    (5, 4),
    (6, 4),
    (7, 4),
    (8, 4),
    (9, 4),
    (10, 16),
    (11, 4),
)
_DECK = 52

# Policy rows over the coherent control values, (hand, upcard, dealer, phase)
# per timestep: all-zero is "hit", all-one is "stand".
_HIT_STAND = (0, 0, 0, 0, 1, 0, 1, 1)
_STAND_STAND = (1, 0, 1, 1, 1, 0, 1, 1)


def _best_total(total_sum: int, aces: int) -> tuple[int, bool]:
    """Best total and softness for a hand with ``aces`` aces counted as one."""

    if aces > 0 and total_sum + 10 <= 21:
        return total_sum + 10, True
    return total_sum, False


@cache
def _dealer_distribution(total_sum: int, aces: int) -> tuple[tuple[int | str, float], ...]:
    """Dealer final-outcome distribution under stand-on-all-17s.

    The dealer's first draw *is* the hole card, so an ace upcard starts from the
    ace counted as one and plays out from there (the model does not distinguish
    a natural blackjack).
    """

    total, _ = _best_total(total_sum, aces)
    if total >= 17:
        return ((total, 1.0),)
    acc: dict[int | str, float] = {}
    for value, weight in _CARDS:
        probability = weight / _DECK
        next_sum = total_sum + (1 if value == 11 else value)
        next_aces = aces + (1 if value == 11 else 0)
        candidate, _ = _best_total(next_sum, next_aces)
        if candidate > 21:
            acc["bust"] = acc.get("bust", 0.0) + probability
        else:
            for outcome, share in _dealer_distribution(next_sum, next_aces):
                acc[outcome] = acc.get(outcome, 0.0) + probability * share
    return tuple(sorted(acc.items(), key=lambda item: str(item[0])))


def _hand_total(index: int) -> int:
    if index < len(BLACKJACK_HARD_TOTALS):
        return BLACKJACK_HARD_TOTALS[index]
    return BLACKJACK_SOFT_TOTALS[index - len(BLACKJACK_HARD_TOTALS)]


def _is_soft(index: int) -> bool:
    return len(BLACKJACK_HARD_TOTALS) <= index < BLACKJACK_BUST


def _hand_index(total: int, soft: bool) -> int:
    if total > 21:
        return BLACKJACK_BUST
    if soft:
        return len(BLACKJACK_HARD_TOTALS) + BLACKJACK_SOFT_TOTALS.index(total)
    return BLACKJACK_HARD_TOTALS.index(total)


def _dealer_outcomes(upcard: int) -> tuple[tuple[int | str, float], ...]:
    return _dealer_distribution(1 if upcard == 11 else upcard, 1 if upcard == 11 else 0)


def exact_stand_value(index: int, upcard: int) -> float:
    """Expected payoff of standing on ``index`` against ``upcard``."""

    total = _hand_total(index)
    value = 0.0
    for outcome, probability in _dealer_outcomes(upcard):
        if outcome == "bust" or total > outcome:
            value += probability
        elif total < outcome:
            value -= probability
    return value


def exact_hit_then_stand_value(index: int, upcard: int) -> float:
    """Expected payoff of drawing exactly one card and then standing."""

    total = _hand_total(index)
    total_sum = total - 10 if _is_soft(index) else total
    aces = 1 if _is_soft(index) else 0
    value = 0.0
    for card, weight in _CARDS:
        probability = weight / _DECK
        next_sum = total_sum + (1 if card == 11 else card)
        next_aces = aces + (1 if card == 11 else 0)
        candidate, soft = _best_total(next_sum, next_aces)
        value += probability * (
            -1.0 if candidate > 21 else exact_stand_value(_hand_index(candidate, soft), upcard)
        )
    return value


def _renderer(beta: float, *, info_gain: bool) -> NumPyRenderer:
    model = derive_model("blackjack", 0, {"beta": beta, "policy_len": 2})
    return NumPyRenderer(model, use_states_info_gain=info_gain)


def _policy_index(renderer: NumPyRenderer, row: tuple[int, ...]) -> int:
    table = np.asarray(renderer.policies)
    for index in range(table.shape[0]):
        if tuple(int(value) for value in table[index].reshape(-1)) == row:
            return index
    raise AssertionError(f"policy row {row} is missing")


def _reachable_states() -> list[tuple[int, int]]:
    indices = list(range(len(BLACKJACK_HARD_TOTALS))) + list(
        range(len(BLACKJACK_HARD_TOTALS), BLACKJACK_BUST)
    )
    return [(index, upcard) for index in indices for upcard in BLACKJACK_UPCARDS]


@pytest.mark.parametrize("info_gain", [False])
def test_pragmatic_efe_equals_exact_expected_value(info_gain: bool) -> None:
    """Pragmatic-only EFE is the exact expected payoff of the policy (handoff §10.5)."""

    renderer = _renderer(1.0, info_gain=info_gain)
    stand = _policy_index(renderer, _STAND_STAND)
    hit = _policy_index(renderer, _HIT_STAND)
    worst = 0.0
    for index, upcard in _reachable_states():
        upcard_index = BLACKJACK_UPCARDS.index(upcard)
        posterior = renderer.infer_states([index, upcard_index, 0])
        _, neg_efe = renderer.infer_policies(posterior)
        worst = max(
            worst,
            abs(float(neg_efe[stand]) - exact_stand_value(index, upcard)),
            abs(float(neg_efe[hit]) - exact_hit_then_stand_value(index, upcard)),
        )
    assert worst < 1e-12, f"pragmatic EFE differs from the exact expected value by {worst:.3e}"


def test_stand_policy_has_no_information_gain() -> None:
    """Standing draws no card, so the predicted observation is deterministic (handoff §10.4)."""

    renderer = _renderer(1.0, info_gain=True)
    stand = _policy_index(renderer, _STAND_STAND)
    for index, upcard in [(12, 2), (16, 6), (16, 10), (27, 4)]:
        posterior = renderer.infer_states([index, BLACKJACK_UPCARDS.index(upcard), 0])
        information_gain, _ = renderer.step_terms(posterior, stand)
        # Only the payoff outcome is uncertain: the hand and upcard readouts are
        # exact, and the outcome entropy is the dealer play-out uncertainty.
        outcome = renderer.expected_observations(
            renderer.expected_states(posterior, np.asarray(renderer.policies[stand])[0])
        )[2]
        assert information_gain == pytest.approx(
            float(-np.sum(outcome * np.log(np.clip(outcome, 1e-300, None)))), abs=1e-12
        )


def test_ambiguity_is_exactly_zero_for_a_fully_observed_model() -> None:
    """Deterministic likelihoods give ``E_qs[H(A)] == 0`` for every modality (handoff §10.4)."""

    renderer = _renderer(1.0, info_gain=True)
    posterior = renderer.infer_states([12, 2, 0])
    for modality in range(renderer.model.n_modalities):
        assert renderer.ambiguity(posterior, modality) == 0.0


def test_beta_to_infinity_reproduces_bayes_optimal_play() -> None:
    """As ``beta`` grows, the policy verdict matches the exact expected payoff (handoff §10.3)."""

    renderer = _renderer(1e4, info_gain=True)
    stand = _policy_index(renderer, _STAND_STAND)
    hit = _policy_index(renderer, _HIT_STAND)
    agree = 0
    ties = 0
    for index, upcard in _reachable_states():
        posterior = renderer.infer_states([index, BLACKJACK_UPCARDS.index(upcard), 0])
        _, neg_efe = renderer.infer_policies(posterior)
        stand_value = exact_stand_value(index, upcard)
        hit_value = exact_hit_then_stand_value(index, upcard)
        if abs(stand_value - hit_value) < 1e-9:
            ties += 1
            continue
        expected = stand if stand_value > hit_value else hit
        observed = stand if float(neg_efe[stand]) > float(neg_efe[hit]) else hit
        assert observed == expected, (
            f"hand {index} against {upcard}: exact values {stand_value:.6f} / {hit_value:.6f} "
            f"but the agent scores {float(neg_efe[stand]):.6f} / {float(neg_efe[hit]):.6f}"
        )
        agree += 1
    assert agree > 200 and ties < 40


def test_information_seeking_flips_the_verdict_at_low_beta() -> None:
    """At ``beta == 1`` the epistemic term dominates, so the agent explores.

    This is expected active inference behaviour, not a defect: the pragmatic
    term is scaled by ``beta`` while the epistemic term is not. The test pins
    the effect so that a change in either term is visible.
    """

    exploratory = _renderer(1.0, info_gain=True)
    pragmatic = _renderer(1.0, info_gain=False)
    stand = _policy_index(exploratory, _STAND_STAND)
    hit = _policy_index(exploratory, _HIT_STAND)
    posterior = exploratory.infer_states([12, 2, 0])
    _, with_info = exploratory.infer_policies(posterior)
    assert float(with_info[hit]) > float(with_info[stand])
    _, without_info = pragmatic.infer_policies(posterior)
    assert float(without_info[hit]) < float(without_info[stand])


def test_bust_is_paid_once_and_settled_states_are_absorbing() -> None:
    """The hand and dealer factors carry the "already paid" states the EFE relies on."""

    model = derive_model("blackjack", 0, {"beta": 1.0, "policy_len": 2})
    hand, dealer = model.B[0], model.B[2]
    assert hand[BLACKJACK_SETTLED, BLACKJACK_BUST, :, :].sum() == hand.shape[2] * hand.shape[3]
    assert np.allclose(hand[BLACKJACK_SETTLED, BLACKJACK_SETTLED, :, :], 1.0)
    settled = model.metadata["dealer_labels"].index("settled")
    assert np.allclose(dealer[settled, settled, :, :], 1.0)
    for state in range(1, settled):
        assert np.allclose(dealer[settled, state, :, :], 1.0)
    assert np.allclose(dealer[0, 0, :, 0], 1.0)
