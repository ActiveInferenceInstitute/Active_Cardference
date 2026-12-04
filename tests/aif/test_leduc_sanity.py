"""Leduc sanity tests: pragmatic EFE is the exact expected payoff of a policy.

Handoff §10.3 and §10.5 require the derived ``A``/``B`` to make the factorised
expected free energy the exact expected payoff of a policy, and §9.3 asks for the
history factor to stay tractable rather than abstract.

The expected values here are computed by an independent arm's-length enumeration
written in this file from the printed rules: it replays the betting sequences,
applies the bet sizes, resolves folds and showdowns, and walks the same fixed
opponent policy. It shares no code with the derivation, so a disagreement is a
real defect in one of the two. That check found the round-transition timing and
the "pay the payoff once" bookkeeping during development.
"""

from __future__ import annotations

from functools import cache
from itertools import product

import numpy as np
import pytest

from gnn_cards.aif.derive_leduc import (
    LEDUC_DIMS,
    LEDUC_NODE_INDEX,
    LEDUC_STATES,
    LeducOpponentPolicy,
    leduc_model,
    showdown_result,
)
from gnn_cards.aif.render_numpy import NumPyRenderer

RANKS = 3
ANTE = 1
BETS = (2, 4)
MAX_RAISES = 2
SEQUENCES = ("", "c", "r", "cr", "rr", "crr")
POLICIES = ("always_call", "uniform")


def _contributions(sequence: str, entry: int, bet: int) -> list[int]:
    """Chips each seat has committed after ``sequence`` (recomputed from the rules)."""

    chips = [entry, entry]
    for index, step in enumerate(sequence):
        if step == "r":
            chips[index % 2] = max(chips) + bet
    return chips


def _completes(sequence: str) -> bool:
    return sequence.endswith("r") or sequence == "c"


def _legal(sequence: str, entry: int, bet: int) -> tuple[bool, bool, bool]:
    chips = _contributions(sequence, entry, bet)
    return (chips[0] != chips[1], True, sequence.count("r") < MAX_RAISES)


def _opponent_weights(
    policy_name: str, sequence: str, entry: int, bet: int
) -> tuple[float, float, float]:
    """The fixed opponent's action distribution (fold, call, raise) from the rules."""

    legal = _legal(sequence, entry, bet)
    if policy_name == "always_call":
        return (0.0, 1.0, 0.0)
    if policy_name == "uniform":
        weights = np.asarray(legal, dtype=np.float64)
        weights = weights / float(weights.sum())
        return (float(weights[0]), float(weights[1]), float(weights[2]))
    raise AssertionError(f"unexpected policy {policy_name!r}")


def _showdown_expectation(pot: int, own: int, board_weights: tuple[float, ...]) -> float:
    value = 0.0
    for board, weight in enumerate(board_weights):
        if weight == 0.0:
            continue
        for opponent in range(RANKS):
            value += weight * (1.0 / RANKS) * showdown_result(own, opponent, board) * pot
    return value


@cache
def _exact_value(
    policy_name: str,
    row: tuple[int, ...],
    step: int,
    round_no: int,
    entry: int,
    sequence: str,
    own: int,
    board_weights: tuple[float, ...],
) -> float:
    """Expected payoff of ``row`` from a public state, walking the game tree."""

    if step >= len(row):
        return 0.0
    actor = len(sequence) % 2
    bet = BETS[round_no - 1]
    chips = _contributions(sequence, entry, bet)
    fold_legal, _, raise_legal = _legal(sequence, entry, bet)

    def apply(action: int, next_step: int) -> float:
        if action == 0:  # fold: the folder loses what it has committed
            return -chips[0] if actor == 0 else chips[1]
        if action == 2:  # raise
            return _exact_value(
                policy_name, row, next_step, round_no, entry, sequence + "r", own, board_weights
            )
        if not _completes(sequence):  # check, the round stays open
            return _exact_value(
                policy_name, row, next_step, round_no, entry, "c", own, board_weights
            )
        pot = max(chips)
        if round_no == 1:
            # The round transition consumes one step on its own and reveals the
            # board on the following step.
            if next_step >= len(row):
                return 0.0
            return _exact_value(
                policy_name, row, next_step + 1, 2, pot, "", own, (0.0, 1 / 3, 1 / 3, 1 / 3)
            )
        return _showdown_expectation(pot, own, board_weights)

    if actor == 0:
        action = row[step]
        if action == 0 and not fold_legal:
            # Illegal actions are placeholder self-loops: the state does not move
            # but the planning step is consumed.
            return _exact_value(
                policy_name, row, step + 1, round_no, entry, sequence, own, board_weights
            )
        if action == 2 and not raise_legal:
            return _exact_value(
                policy_name, row, step + 1, round_no, entry, sequence, own, board_weights
            )
        return apply(action, step + 1)

    weights = _opponent_weights(policy_name, sequence, entry, bet)
    return sum(
        weight * apply(action, step + 1) for action, weight in enumerate(weights) if weight > 0.0
    )


def _renderer(
    policy_name: str, *, horizon: int = 3, beta: float = 1.0, info_gain: bool = False
) -> NumPyRenderer:
    factory = {
        "always_call": LeducOpponentPolicy.always_call,
        "always_raise": LeducOpponentPolicy.always_raise,
        "folds_facing_a_bet": LeducOpponentPolicy.folds_facing_a_bet,
        "uniform": LeducOpponentPolicy.uniform,
    }[policy_name]
    model = leduc_model(LEDUC_DIMS, policy=factory(), beta=beta, policy_len=horizon)
    return NumPyRenderer(model, use_states_info_gain=info_gain)


def _full_row(actions: tuple[int, ...]) -> tuple[int, ...]:
    """Control row for an action sequence: one (0, 0, 0, action) block per step."""

    row: list[int] = []
    for action in actions:
        row.extend((0, 0, 0, action))
    return tuple(row)


def _policy_index(renderer: NumPyRenderer, actions: tuple[int, ...]) -> int:
    table = np.asarray(renderer.policies)
    wanted = _full_row(actions)
    for index in range(table.shape[0]):
        if tuple(int(value) for value in table[index].reshape(-1)) == wanted:
            return index
    raise AssertionError(f"policy row {wanted} is missing")


def _posterior(node: int, own: int, board_weights: tuple[float, ...]) -> list[np.ndarray]:
    return [
        np.eye(RANKS)[own],
        np.full(RANKS, 1.0 / RANKS),
        np.asarray(board_weights, dtype=np.float64),
        np.eye(len(LEDUC_STATES))[node],
    ]


def _board_beliefs(round_no: int) -> list[tuple[int, tuple[float, ...]]]:
    if round_no == 1:
        return [(0, (1.0, 0.0, 0.0, 0.0))]
    return [
        (board, tuple(1.0 if value == board else 0.0 for value in range(4))) for board in (1, 2, 3)
    ]


@pytest.mark.parametrize("policy_name", POLICIES)
def test_pragmatic_efe_equals_exact_expected_value(policy_name: str) -> None:
    """Pragmatic-only EFE is the exact expected payoff over the whole betting tree."""

    horizon = 3
    renderer = _renderer(policy_name, horizon=horizon)
    rows = list(product(range(3), repeat=horizon))
    worst = 0.0
    compared = 0
    for node, state in enumerate(LEDUC_STATES):
        if state.kind != "decision":
            continue
        for _board, board_weights in _board_beliefs(state.round):
            for own in range(RANKS):
                posterior = _posterior(node, own, board_weights)
                for actions in rows:
                    _, utility = renderer.step_terms(posterior, _policy_index(renderer, actions))
                    expected = _exact_value(
                        policy_name,
                        actions,
                        0,
                        state.round,
                        state.entry,
                        state.history,
                        own,
                        board_weights,
                    )
                    worst = max(worst, abs(utility - expected))
                    compared += 1
    assert compared > 1000
    assert worst < 1e-12, f"pragmatic EFE differs from the exact expected payoff by {worst:.3e}"


def test_fold_pays_the_committed_chips_once() -> None:
    """A fold reports its payoff once and then goes neutral (handoff §10.3)."""

    renderer = _renderer("always_call", horizon=3)
    fold = 0
    facing = LEDUC_NODE_INDEX["r1:cr"]  # the opponent bet 2, the focal player has 1 in
    posterior = _posterior(facing, own=0, board_weights=(1.0, 0.0, 0.0, 0.0))
    index = _policy_index(renderer, (fold, fold, fold))
    info_gain, utility = renderer.step_terms(posterior, index)
    assert utility == pytest.approx(-1.0, abs=1e-12)
    assert info_gain == 0.0

    # Fold in the second round with 3 chips committed, then two paid-out steps.
    facing_round_two = LEDUC_NODE_INDEX["r2@3:cr"]  # the opponent bet 4, the focal has 3 in
    posterior = _posterior(facing_round_two, own=0, board_weights=(0.0, 1.0, 0.0, 0.0))
    _, utility = renderer.step_terms(posterior, index)
    assert utility == pytest.approx(-3.0, abs=1e-12)

    model = renderer.model
    paid = LEDUC_NODE_INDEX["paid"]
    assert np.allclose(model.B[3][paid, paid, :], 1.0)
    assert np.allclose(model.A[3][2, :, :, :, paid], 1.0)  # neutral outcome observation
    assert np.allclose(model.C[3][2], 0.0)


def test_board_is_hidden_until_the_round_transition() -> None:
    """The board stays ``none`` through the first round and is revealed once."""

    model = _renderer("always_call").model
    board = model.B[2]
    none = 0
    transition = LEDUC_NODE_INDEX["r1->r2@3"]
    for node, state in enumerate(LEDUC_STATES):
        if state.kind == "transition":
            assert np.allclose(board[1:, none, node, 0], 1.0 / 3.0)
            assert board[none, none, node, 0] == 0.0
        elif state.round == 1:
            assert board[none, none, node, 0] == 1.0
        else:
            for value in range(4):
                assert board[value, value, node, 0] == 1.0
    # A round-1 state cannot reveal the board, and a revealed board never returns.
    assert board[1:, none, LEDUC_NODE_INDEX["r1:start"], 0].sum() == 0.0
    assert board[none, 3, transition, 0] == 0.0


def test_ambiguity_is_zero_except_for_the_mixed_opponent_action() -> None:
    """Deterministic likelihoods have zero ambiguity (handoff §10.4)."""

    uniform = _renderer("uniform", info_gain=True)
    posterior = _posterior(LEDUC_NODE_INDEX["r1:c"], own=0, board_weights=(1.0, 0.0, 0.0, 0.0))
    assert uniform.ambiguity(posterior, 0) == 0.0
    assert uniform.ambiguity(posterior, 2) == 0.0
    assert uniform.ambiguity(posterior, 3) == 0.0
    assert uniform.ambiguity(posterior, 1) > 0.0  # the opponent mixes fold/call/raise

    deterministic = _renderer("always_call", info_gain=True)
    assert deterministic.ambiguity(posterior, 1) == 0.0


def test_opponent_policy_masks_illegal_actions() -> None:
    """Illegal actions are masked out of the opponent's policy and renormalized."""

    raiser = _renderer("always_raise").model
    capped = LEDUC_NODE_INDEX["r1:crr"]  # the opponent faces the second bet and cannot re-raise
    assert raiser.B[3][LEDUC_NODE_INDEX["r1:crr|fold"], capped, 0] == 0.0
    assert raiser.B[3][LEDUC_NODE_INDEX["showdown@5"], capped, 0] == 0.0
    assert np.allclose(raiser.B[3][LEDUC_NODE_INDEX["r1->r2@5"], capped, 0], 1.0)  # it calls

    folder = _renderer("folds_facing_a_bet").model
    opponent_node = LEDUC_NODE_INDEX["r1:c"]  # folding is not legal with nothing to call
    assert folder.B[3][LEDUC_NODE_INDEX["r1:r|fold"], opponent_node, 0] == 0.0
    assert np.allclose(folder.B[3][LEDUC_NODE_INDEX["r1->r2@1"], opponent_node, 0], 1.0)

    start = LEDUC_NODE_INDEX["r1:start"]
    # The focal player's own illegal fold is the documented placeholder self-loop.
    assert folder.B[3][start, start, 0] == 1.0
    assert (start, 0) in folder.metadata["placeholder_actions"]


def test_policy_prior_covers_the_declared_horizon() -> None:
    model = _renderer("always_call", horizon=3).model
    assert model.n_policies() == 27
    assert np.asarray(model.E).shape == (27,)
    assert float(np.sum(model.E)) == pytest.approx(1.0)


def test_pymdp_renderer_agrees_on_leduc() -> None:
    """Cross-renderer equivalence for the Leduc model (handoff §9.4)."""

    pytest.importorskip("pymdp")
    from gnn_cards.aif.equivalence import assert_equivalent, compare_sequence

    model = leduc_model(LEDUC_DIMS, policy=LeducOpponentPolicy.uniform(), beta=1.0, policy_len=3)
    # Observations are modality indices: (own card, opponent action, board, outcome).
    report = compare_sequence(
        model,
        [
            ([0, 0, 0, 0], []),  # start of the hand: J, nothing seen yet
            ([0, 2, 0, 0], [0, 0, 0, 1]),  # the opponent called the check
            ([0, 3, 1, 0], [0, 0, 0, 2]),  # the opponent raised; the board is a J
        ],
    )
    assert report.ok, report.summarize()
    assert_equivalent(report)
