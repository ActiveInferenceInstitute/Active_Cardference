"""Tests for the statistics layer: summaries, bootstrap intervals, SPRT, Holm."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.bench.stats import (
    block_bootstrap_ci,
    effect_size_paired,
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
    sprt_bernoulli,
    sprt_normal,
    summarize,
    welford_merge,
)
from gnn_cards.core.rng import SeedTree


def _rng(name: str = "stats") -> np.random.Generator:
    return SeedTree(root_seed=101).generator(name)


def test_summarize_matches_plain_definitions() -> None:
    values = [1.0, 2.0, 3.0, 4.0]
    stats = summarize(values)
    assert stats.n == 4
    assert stats.mean == pytest.approx(2.5)
    assert stats.sd == pytest.approx(float(np.std(values, ddof=1)))
    assert stats.se == pytest.approx(stats.sd / 2.0)
    assert (stats.minimum, stats.maximum) == (1.0, 4.0)
    with pytest.raises(ValueError):
        summarize([])


def test_welford_merge_combines_partial_sums() -> None:
    left = np.asarray([1.0, 2.0, 3.0])
    right = np.asarray([4.0, 5.0])
    count, mean, m2 = welford_merge(
        len(left),
        float(left.mean()),
        float(((left - left.mean()) ** 2).sum()),
        len(right),
        float(right.mean()),
        float(((right - right.mean()) ** 2).sum()),
    )
    assert count == 5
    assert mean == pytest.approx(3.0)
    assert m2 == pytest.approx(10.0)
    assert welford_merge(0, 0.0, 0.0, 0, 0.0, 0.0) == (0, 0.0, 0.0)


def test_block_bootstrap_resamples_whole_groups() -> None:
    rng = _rng()
    groups = [list(rng.normal(1.0, 1.0, 8)) for _ in range(12)]
    interval = block_bootstrap_ci(groups, rng=rng, resamples=400, confidence=0.95)
    assert interval.n == 96
    assert interval.blocks == 12
    assert interval.estimate == pytest.approx(float(np.mean([np.mean(g) for g in groups])))
    assert interval.low <= interval.estimate <= interval.high
    with pytest.raises(ValueError):
        block_bootstrap_ci([], rng=rng)
    with pytest.raises(ValueError):
        block_bootstrap_ci(groups, rng=rng, confidence=1.0)


def test_paired_bootstrap_interval_coverage() -> None:
    """The nominal 95% interval should cover the truth nearly always."""
    rng = _rng("coverage")
    covered = 0
    trials = 60
    for _ in range(trials):
        sample = rng.normal(0.25, 1.0, 40)
        interval = paired_bootstrap_ci(sample, rng=rng, resamples=400)
        covered += int(interval.low <= 0.25 <= interval.high)
    assert covered >= 50


def test_paired_bootstrap_interval_is_degenerate_on_a_constant_sample() -> None:
    interval = paired_bootstrap_ci([2.0] * 10, rng=_rng("constant"), resamples=200)
    assert interval.estimate == pytest.approx(2.0)
    assert (interval.low, interval.high) == pytest.approx((2.0, 2.0))
    assert interval.se == 0.0


def test_one_bootstrap_resample_has_finite_standard_error() -> None:
    interval = paired_bootstrap_ci([1.0, 2.0, 3.0], rng=_rng(), resamples=1)
    assert interval.low == interval.high
    assert interval.se == 0.0


def test_effect_size_paired_is_cohens_dz() -> None:
    assert effect_size_paired([1.0, 1.0, 1.0]) is None
    assert effect_size_paired([0.1, 0.1, 0.1]) is None
    assert effect_size_paired([1.0]) is None
    sample = [0.0, 1.0, 2.0, 3.0]
    expected = float(np.mean(sample)) / float(np.std(sample, ddof=1))
    assert effect_size_paired(sample) == pytest.approx(expected)
    assert effect_size_paired([-1.0, 1.0]) == 0.0
    assert effect_size_paired([]) is None


def test_sprt_normal_decides_in_both_directions() -> None:
    rng = _rng("sprt")
    positive = list(rng.normal(1.0, 1.0, 200))
    result = sprt_normal(positive, delta1=0.5, sigma=1.0)
    assert result.status == "accept_h1"
    assert result.n <= len(positive)
    assert result.boundary_low < 0.0 < result.boundary_high

    negative = list(rng.normal(-1.0, 1.0, 200))
    assert sprt_normal(negative, delta1=0.5, sigma=1.0).status == "accept_h0"

    tied = [0.0] * 5
    undecided = sprt_normal(tied, delta1=0.5, sigma=1.0)
    assert undecided.status == "continue"
    assert undecided.llr == pytest.approx(5 * (0.5 * (0.0 - 0.5)) / 2.0)
    assert undecided.n == 5

    with pytest.raises(ValueError):
        sprt_normal([1.0], delta1=0.0, sigma=1.0)
    with pytest.raises(ValueError):
        sprt_normal([1.0], delta1=0.1, sigma=0.0)


def test_sprt_bernoulli_accepts_the_alternative_on_a_strong_signal() -> None:
    result = sprt_bernoulli([1] * 60, p0=0.5, p1=0.75)
    assert result.status == "accept_h1"
    assert result.n <= 60
    with pytest.raises(ValueError):
        sprt_bernoulli([1], p0=0.5, p1=0.5)


def test_holm_adjust_is_monotone_and_matches_the_step_down_values() -> None:
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert adjusted[0] == pytest.approx(0.03)
    assert adjusted[1] == pytest.approx(0.06)
    assert adjusted[2] == pytest.approx(0.06)
    assert list(adjusted) == sorted(adjusted)
    assert holm_adjust([]) == ()
    with pytest.raises(ValueError):
        holm_adjust([1.2])


def test_paired_bootstrap_pvalue_separates_signal_from_noise() -> None:
    """A strong paired effect is significant; a recentred negligible one is not."""
    rng = _rng("pvalue")
    strong = list(rng.normal(0.5, 1.0, 120))
    noise = list(rng.normal(0.0, 1.0, 120))
    negligible = [value - float(np.mean(noise)) + 0.02 for value in noise]
    strong_p = paired_bootstrap_pvalue(strong, rng=_rng("pvalue-strong"), resamples=600)
    weak_p = paired_bootstrap_pvalue(negligible, rng=_rng("pvalue-weak"), resamples=600)
    assert strong_p < 0.01
    assert weak_p > 0.5
    assert strong_p < weak_p


def test_paired_bootstrap_pvalue_is_never_zero_and_handles_small_samples() -> None:
    """A finite resample count cannot prove p = 0, so the result is floored by smoothing."""
    assert paired_bootstrap_pvalue([1.0] * 40, rng=_rng("p"), resamples=200) == pytest.approx(
        1 / 201
    )
    assert paired_bootstrap_pvalue([0.0] * 40, rng=_rng("p"), resamples=200) == 1.0
    assert paired_bootstrap_pvalue([1.0], rng=_rng("p")) == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap_pvalue([], rng=_rng("p"))
    with pytest.raises(ValueError):
        paired_bootstrap_pvalue([1.0, 2.0], rng=_rng("p"), resamples=0)


def test_paired_bootstrap_pvalue_is_reproducible_from_its_stream() -> None:
    values = list(_rng("sample").normal(0.2, 1.0, 80))
    first = paired_bootstrap_pvalue(values, rng=_rng("same"), resamples=300)
    second = paired_bootstrap_pvalue(values, rng=_rng("same"), resamples=300)
    assert first == second
