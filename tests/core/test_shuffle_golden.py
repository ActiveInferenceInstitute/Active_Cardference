"""Golden statistical checks for RNG sanity and shuffle mixing.

These are the handoff §11.7 and §11.10 checks that land with L0. Every test is
deterministic (fixed seeds) and the module runs in about a second, so the
default suite includes it; heavier variants belong behind the ``slow`` marker.
Sample sizes and seeds are recorded in ``docs/roadmap.md``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from gnn_cards.core.rng import fisher_yates, riffle_gsr

pytestmark = pytest.mark.golden

_Z_ALPHA = 4.0


def _chi_square_critical(df: int, z: float = _Z_ALPHA) -> float:
    return df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3


def _exact_gsr_transition(
    n: int,
) -> tuple[list[tuple[int, ...]], dict[tuple[int, ...], int], np.ndarray]:
    """Return permutations and the exact one-pass GSR transition matrix.

    Every (cut, interleaving) pair of every source permutation has probability
    ``1 / 2**n``: the binomial cut probability ``C(n, c) / 2**n`` times the
    uniform interleaving probability ``1 / C(n, c)``.
    """
    permutations = list(itertools.permutations(range(n)))
    index = {permutation: position for position, permutation in enumerate(permutations)}
    transition = np.zeros((len(permutations), len(permutations)))
    for source in permutations:
        for cut in range(n + 1):
            left = list(source[:cut])
            right = list(source[cut:])
            for positions in itertools.combinations(range(n), cut):
                output: list[int | None] = [None] * n
                for position, card in zip(positions, left, strict=True):
                    output[position] = card
                remaining = iter(right)
                for position in range(n):
                    if output[position] is None:
                        output[position] = next(remaining)
                transition[index[source], index[tuple(output)]] += 1.0 / 2**n
    assert np.allclose(transition.sum(axis=1), 1.0)
    return permutations, index, transition


def test_derangements_approach_one_over_e() -> None:
    rng = np.random.default_rng(20261102)
    samples = 60_000
    derangements = sum(
        1
        for _ in range(samples)
        if all(card != position for position, card in enumerate(fisher_yates(range(10), rng)))
    )
    probability = derangements / samples
    standard_error = math.sqrt((1 / math.e) * (1 - 1 / math.e) / samples)
    assert abs(probability - 1 / math.e) < _Z_ALPHA * standard_error


def test_first_ace_position_matches_the_exact_law() -> None:
    rng = np.random.default_rng(11)
    samples = 30_000
    deck = range(52)
    aces = {0, 13, 26, 39}
    counts = np.zeros(49, dtype=np.int64)
    for _ in range(samples):
        first = next(
            position
            for position, card in enumerate(fisher_yates(deck, rng), start=1)
            if card in aces
        )
        counts[first - 1] += 1
    total = math.comb(52, 4)
    expected = np.array([math.comb(52 - (k + 1), 3) / total for k in range(49)]) * samples
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _chi_square_critical(48)


def test_same_card_matching_has_mean_one() -> None:
    rng = np.random.default_rng(5)
    samples = 20_000
    matches = np.zeros(samples, dtype=np.int64)
    deck = tuple(range(52))
    for index in range(samples):
        matches[index] = sum(
            left == right
            for left, right in zip(fisher_yates(deck, rng), fisher_yates(deck, rng), strict=True)
        )
    assert abs(matches.mean() - 1.0) < 4 * math.sqrt(1.0 / samples)
    assert abs(matches.var() - 1.0) < 0.1


def test_gsr_one_pass_matches_the_exact_model() -> None:
    size = 4
    permutations, index, transition = _exact_gsr_transition(size)
    rng = np.random.default_rng(19)
    samples = 48_000
    counts = np.zeros(len(permutations), dtype=np.int64)
    for _ in range(samples):
        counts[index[tuple(riffle_gsr(range(size), rng))]] += 1
    expected = transition[index[tuple(range(size))]] * samples
    reachable = expected > 0
    assert counts[~reachable].sum() == 0
    statistic = float(
        (((counts[reachable] - expected[reachable]) ** 2) / expected[reachable]).sum()
    )
    assert statistic < _chi_square_critical(len(permutations) - 1)


def _exact_gsr_curve(n: int, steps: int) -> list[float]:
    """Return the exact total-variation distance after ``steps`` GSR passes."""
    permutations, index, transition = _exact_gsr_transition(n)
    distribution = np.zeros(len(permutations))
    distribution[index[tuple(range(n))]] = 1.0
    uniform = np.full(len(permutations), 1.0 / len(permutations))
    curve = []
    for _ in range(steps + 1):
        curve.append(float(0.5 * np.abs(distribution - uniform).sum()))
        distribution = distribution @ transition
    return curve


def test_gsr_exact_mixing_curve_for_four_cards() -> None:
    # Values recomputed by the exact transition model above on 2026-11-02 with
    # CPython 3.14.9 + numpy 2.x (see the module docstring for the command).
    golden = [
        0.95833333,
        0.5,
        0.28125,
        0.14453125,
        0.07275391,
        0.03643799,
        0.01822662,
        0.00911427,
        0.00455725,
        0.00227864,
        0.00113932,
        0.00056966,
        0.00028483,
    ]
    curve = _exact_gsr_curve(4, len(golden) - 1)
    assert curve == pytest.approx(golden, abs=1e-8)
    assert all(later < earlier for earlier, later in itertools.pairwise(curve))


def test_fifty_two_card_position_marginals() -> None:
    """Each card's position marginal is uniform after one Fisher-Yates pass.

    One thousand 52-card shuffles give 1,000 observations per card over 52
    positions; a chi-square test per card (df = 51, z = 4.0) checks the marginal
    (§11.7 position uniformity). The permutation-level uniformity check lives in
    ``test_rng.py``.
    """
    rng = np.random.default_rng(20261102)
    shuffles = 1_000
    positions = np.zeros((52, 52), dtype=np.int64)
    for _ in range(shuffles):
        order = fisher_yates(range(52), rng)
        for position, card in enumerate(order):
            positions[card, position] += 1
    expected = shuffles / 52
    for card in range(52):
        counts = positions[card]
        statistic = float(((counts - expected) ** 2 / expected).sum())
        assert statistic < _chi_square_critical(51)
