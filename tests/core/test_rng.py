"""Unit and statistical tests for the L0 RNG service."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from gnn_cards.core.rng import (
    CRNRegistry,
    SeedTree,
    bounded_below,
    csm,
    fisher_yates,
    overhand,
    riffle_gsr,
)

# Two-sided normal quantile for alpha=0.001 with a Bonferroni allowance for the
# tests in this module. The Wilson-Hilferty approximation below is conservative
# at small degrees of freedom, which keeps the tests from flaking.
_Z_ALPHA = 4.0


def _chi_square_critical(df: int, z: float = _Z_ALPHA) -> float:
    """Return a Wilson-Hilferty approximation of the chi-square critical value."""
    return df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3


class _ScriptedRng:
    """A generator stub whose 64-bit draws are scripted."""

    def __init__(self, values: list[int]) -> None:
        self.values = list(values)
        self.draws = 0

    @property
    def bit_generator(self) -> _ScriptedRng:
        return self

    def random_raw(self) -> np.uint64:
        self.draws += 1
        return np.uint64(self.values.pop(0))


def test_bounded_below_rejects_on_the_low_product_word() -> None:
    # For n=6 the threshold is 4. Both 0 and 2**63 give low word 0,
    # while the small raw draw 1 gives low word 6 and must be accepted.
    scripted = _ScriptedRng([0, 1 << 63, 1])
    assert bounded_below(scripted, 6) == 0  # type: ignore[arg-type]
    assert scripted.draws == 3


def test_bounded_below_reaches_both_ends_of_large_ranges() -> None:
    modulus = 1 << 64
    n = (1 << 63) + 1
    scripted = _ScriptedRng([1, modulus - 1, modulus - 1])
    assert bounded_below(scripted, n) == 0  # type: ignore[arg-type]
    # The second product's low word equals the threshold, so it is accepted.
    assert bounded_below(scripted, n) == n - 1  # type: ignore[arg-type]
    assert bounded_below(scripted, modulus) == modulus - 1  # type: ignore[arg-type]
    assert scripted.draws == 3


@pytest.mark.parametrize("bins", [3, 6, 52, 129, 255])
def test_bounded_below_equal_multiplicities_in_a_complete_block(bins: int) -> None:
    # Scaling n by 2**56 makes a block of 256 raw words exercise every
    # low-word residue of the corresponding 8-bit multiply-and-reject rule.
    # Each subsequent block shifts the outputs by exactly 'bins'.
    n = bins << 56
    scripted = _ScriptedRng(list(range(256)))
    per_bin = 256 // bins
    draws = [
        bounded_below(scripted, n)  # type: ignore[arg-type]
        for _ in range(per_bin * bins)
    ]
    assert scripted.draws == 256
    assert np.bincount(draws, minlength=bins).tolist() == [per_bin] * bins


def test_bounded_below_rejects_invalid_bounds() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        bounded_below(rng, 0)
    with pytest.raises(ValueError):
        bounded_below(rng, (1 << 64) + 1)
    assert bounded_below(rng, 1) == 0


@pytest.mark.parametrize(("n", "samples"), [(2, 20_000), (3, 30_000), (6, 60_000), (52, 104_000)])
def test_bounded_below_is_uniform(n: int, samples: int) -> None:
    rng = np.random.default_rng(20261102 + n)
    counts = np.bincount([bounded_below(rng, n) for _ in range(samples)], minlength=n)
    expected = samples / n
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _chi_square_critical(n - 1)


def test_fisher_yates_is_uniform_over_permutations() -> None:
    permutations = list(itertools.permutations(range(5)))
    index = {permutation: position for position, permutation in enumerate(permutations)}
    rng = np.random.default_rng(7)
    samples = 24_000
    counts = np.zeros(len(permutations), dtype=np.int64)
    for _ in range(samples):
        counts[index[fisher_yates(range(5), rng)]] += 1
    expected = samples / len(permutations)
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _chi_square_critical(len(permutations) - 1)


def test_shuffles_are_deterministic_permutations() -> None:
    shuffles = (
        lambda cards, rng: fisher_yates(cards, rng),
        lambda cards, rng: riffle_gsr(cards, rng, passes=3),
        lambda cards, rng: overhand(cards, rng, packets=5),
    )
    for shuffle in shuffles:
        first = shuffle(list(range(30)), np.random.default_rng(11))
        second = shuffle(list(range(30)), np.random.default_rng(11))
        assert first == second
        assert sorted(first) == list(range(30))


def test_shuffle_parameter_validation() -> None:
    cards = list(range(10))
    rng = np.random.default_rng(3)
    with pytest.raises(ValueError):
        riffle_gsr(cards, rng, passes=0)
    with pytest.raises(ValueError):
        overhand(cards, rng, packets=1)


def test_seed_tree_is_key_addressed_and_separated() -> None:
    tree = SeedTree(123_456_789)
    deck = tree.generator("deck", 1).random(6)
    assert np.array_equal(deck, tree.generator("deck", 1).random(6))
    assert not np.array_equal(deck, tree.generator("agent", 1).random(6))
    assert not np.array_equal(deck, tree.generator("deck", 2).random(6))
    child = tree.child("deal", 3)
    assert np.array_equal(child.generator().random(6), tree.child("deal", 3).generator().random(6))
    assert not np.array_equal(
        child.generator().random(6), tree.child("deal", 4).generator().random(6)
    )


def test_seed_tree_manifest_and_validation() -> None:
    tree = SeedTree(123_456_789)
    manifest = tree.manifest()
    assert manifest["root_seed"] == 123_456_789
    assert manifest["root_seed_bits"] == 27
    assert manifest["bit_generator"] == "PCG64DXSM"
    assert manifest["numpy"] == np.__version__
    assert SeedTree.fresh().manifest()["root_seed_bits"] >= 128
    with pytest.raises(ValueError):
        SeedTree(-1)
    with pytest.raises(ValueError):
        SeedTree(1, bit_generator="MT19937")


def test_crn_registry_streams_are_reproducible_and_separated() -> None:
    registry = CRNRegistry(SeedTree(42))
    deck = registry.deck(7).random(5)
    assert np.array_equal(deck, CRNRegistry(SeedTree(42)).deck(7).random(5))
    assert not np.array_equal(deck, registry.deck(8).random(5))
    assert not np.array_equal(deck, registry.agent(7, 0).random(5))
    assert not np.array_equal(registry.agent(7, 0).random(5), registry.agent(7, 1).random(5))
    assert registry.manifest()["root"]["bit_generator"] == "PCG64DXSM"
    with pytest.raises(ValueError):
        registry.stream(-1, "deck")
    with pytest.raises(ValueError):
        registry.stream(0, "")


def test_csm_mixes_to_uniform_fast() -> None:
    """Exact one-round transition matrix plus an empirical uniformity check.

    The exact curve (four cards, 24 permutations) comes from the one-round
    matrix, whose rows enumerate every ``4**4`` lift-and-reinsert choice; the
    golden values below were produced by that matrix with the assignment in
    ``gnn_cards.core.rng.csm`` (CPython 3.14.9 + numpy 2.5.4). The empirical
    check draws 48,000 permutations with seed 23 (chi-square df = 23, z = 4.0).
    """
    size = 4
    permutations = list(itertools.permutations(range(size)))
    index = {permutation: position for position, permutation in enumerate(permutations)}
    transition = np.zeros((len(permutations), len(permutations)))
    weight = 1.0 / size**size
    for permutation in permutations:
        for choices in itertools.product(range(size), repeat=size):
            order = list(permutation)
            for lift, insertion in enumerate(choices):
                card = order[lift]
                rest = order[:lift] + order[lift + 1 :]
                order = [*rest[:insertion], card, *rest[insertion:]]
            transition[index[permutation], index[tuple(order)]] += weight
    assert np.allclose(transition.sum(axis=1), 1.0)
    uniform = np.full(len(permutations), 1.0 / len(permutations))
    distribution = np.zeros(len(permutations))
    distribution[index[tuple(range(size))]] = 1.0
    curve = []
    for _ in range(6):
        curve.append(float(0.5 * np.abs(distribution - uniform).sum()))
        distribution = distribution @ transition
    golden = [
        0.9583333333333334,
        0.17578125,
        0.0225677490234375,
        0.003068864345550537,
        0.0004181384574621916,
        5.695372510672314e-05,
    ]
    assert curve == pytest.approx(golden, abs=1e-12)
    assert all(later < earlier for earlier, later in itertools.pairwise(curve))
    rng = np.random.default_rng(23)
    samples = 48_000
    counts = np.zeros(len(permutations), dtype=np.int64)
    for _ in range(samples):
        counts[index[csm(range(size), rng, rounds=4)]] += 1
    expected = samples / len(permutations)
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _chi_square_critical(len(permutations) - 1)
