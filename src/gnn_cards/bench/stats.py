"""L6 statistics for paired comparisons (handoff §12.4).

The estimators here are deliberately simple and auditable:

* :func:`summarize` -- count, mean, sample standard deviation, standard error;
* :func:`block_bootstrap_ci` -- percentile bootstrap that resamples duplicate
  groups (blocks) rather than individual episodes, preserving within-group
  dependence;
* :func:`paired_bootstrap_ci` -- the same estimator for per-group differences;
* :func:`sprt_normal` and :func:`sprt_bernoulli` -- Wald sequential tests for
  optional early stopping, with the variance assumption stated explicitly;
* :func:`welford_merge` -- Chan's parallel variance merge for multi-process
  aggregation;
* :func:`holm_adjust` -- family-wise correction across multiple comparisons.

No function returns only a p-value: every reported comparison carries an effect
size and an interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "IntervalEstimate",
    "SPRTResult",
    "Summary",
    "block_bootstrap_ci",
    "effect_size_paired",
    "holm_adjust",
    "paired_bootstrap_ci",
    "sprt_bernoulli",
    "sprt_normal",
    "summarize",
    "welford_merge",
]


@dataclass(frozen=True, slots=True)
class Summary:
    """Basic descriptive statistics of one sample."""

    n: int
    mean: float
    sd: float
    se: float
    minimum: float
    maximum: float


@dataclass(frozen=True, slots=True)
class IntervalEstimate:
    """A bootstrap interval for a mean or a paired difference."""

    n: int
    estimate: float
    low: float
    high: float
    se: float
    confidence: float
    resamples: int
    blocks: int


@dataclass(frozen=True, slots=True)
class SPRTResult:
    """The outcome of a sequential probability ratio test."""

    status: str
    llr: float
    n: int
    boundary_low: float
    boundary_high: float
    delta1: float
    alpha: float
    beta: float


def summarize(values: Sequence[float]) -> Summary:
    """Return descriptive statistics for ``values``."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot summarize an empty sample")
    mean = float(array.mean())
    sd = float(array.std(ddof=1)) if array.size > 1 else 0.0
    se = sd / float(np.sqrt(array.size))
    return Summary(
        n=int(array.size),
        mean=mean,
        sd=sd,
        se=se,
        minimum=float(array.min()),
        maximum=float(array.max()),
    )


def welford_merge(
    count_a: int,
    mean_a: float,
    m2_a: float,
    count_b: int,
    mean_b: float,
    m2_b: float,
) -> tuple[int, float, float]:
    """Merge two samples' ``(count, mean, M2)`` triples (Chan et al.)."""
    if count_a < 0 or count_b < 0:
        raise ValueError("counts must be non-negative")
    total = count_a + count_b
    if total == 0:
        return 0, 0.0, 0.0
    delta = mean_b - mean_a
    mean = mean_a + delta * count_b / total
    m2 = m2_a + m2_b + delta * delta * count_a * count_b / total
    return total, mean, m2


def _bootstrap_means(
    blocks: Sequence[np.ndarray],
    rng: np.random.Generator,
    resamples: int,
    chunk: int = 64,
) -> np.ndarray:
    """Percentile-bootstrap the mean of equally weighted block means."""
    n_blocks = len(blocks)
    if n_blocks == 0:
        raise ValueError("cannot bootstrap zero blocks")
    block_means = np.array([float(block.mean()) for block in blocks], dtype=np.float64)
    estimates = np.empty(resamples, dtype=np.float64)
    filled = 0
    while filled < resamples:
        size = min(chunk, resamples - filled)
        indices = rng.integers(0, n_blocks, size=(size, n_blocks))
        estimates[filled : filled + size] = block_means[indices].mean(axis=1)
        filled += size
    return estimates


def block_bootstrap_ci(
    groups: Sequence[Sequence[float]],
    *,
    rng: np.random.Generator,
    resamples: int = 2000,
    confidence: float = 0.95,
) -> IntervalEstimate:
    """Bootstrap the mean of per-group means by resampling whole groups.

    A single resample yields a degenerate interval and zero empirical spread.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    blocks = [np.asarray(group, dtype=np.float64) for group in groups]
    if not blocks:
        raise ValueError("groups must not be empty")
    if any(block.size == 0 for block in blocks):
        raise ValueError("groups must not be empty")
    block_means = np.array([float(block.mean()) for block in blocks], dtype=np.float64)
    estimate = float(block_means.mean())
    estimates = _bootstrap_means(blocks, rng, resamples)
    tail = (1.0 - confidence) / 2.0
    low, high = np.percentile(estimates, [100.0 * tail, 100.0 * (1.0 - tail)])
    se = float(estimates.std(ddof=1)) if resamples > 1 else 0.0
    return IntervalEstimate(
        n=int(sum(block.size for block in blocks)),
        estimate=estimate,
        low=float(low),
        high=float(high),
        se=se,
        confidence=confidence,
        resamples=resamples,
        blocks=len(blocks),
    )


def paired_bootstrap_ci(
    differences: Sequence[float],
    *,
    rng: np.random.Generator,
    resamples: int = 2000,
    confidence: float = 0.95,
) -> IntervalEstimate:
    """Bootstrap a paired difference sample (one value per deal group)."""
    array = np.asarray(differences, dtype=np.float64)
    if array.size == 0:
        raise ValueError("differences must not be empty")
    return block_bootstrap_ci(
        [[float(value)] for value in array],
        rng=rng,
        resamples=resamples,
        confidence=confidence,
    )


def effect_size_paired(differences: Sequence[float]) -> float | None:
    """Return mean difference over sample SD, when Cohen's dz is defined.

    Fewer than two independent paired differences, or zero sample dispersion,
    leave the standardized effect undefined.
    """
    array = np.asarray(differences, dtype=np.float64)
    if array.size < 2 or bool(np.all(array == array[0])):
        return None
    sd = float(array.std(ddof=1))
    if sd == 0.0:
        return None
    return float(array.mean()) / sd


def paired_bootstrap_pvalue(
    differences: Sequence[float],
    *,
    rng: np.random.Generator,
    resamples: int = 2000,
) -> float:
    """Two-sided bootstrap p-value for a paired difference sample.

    Resamples are drawn from the observed differences and recentred on the
    observed mean, which is the percentile construction for a null of no
    difference: the tail beyond the observed value is read off the recentred
    distribution. Add-one smoothing keeps zero out of the output, because a
    finite resample count cannot prove a p-value of exactly zero. A sample with
    fewer than two differences, or one whose mean is exactly zero, returns 1.0.
    """
    array = np.asarray(differences, dtype=np.float64)
    if array.size == 0:
        raise ValueError("differences must not be empty")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    observed = float(array.mean())
    if array.size < 2 or observed == 0.0:
        return 1.0
    units = [np.asarray([value], dtype=np.float64) for value in array]
    estimates = _bootstrap_means(units, rng, resamples)
    extreme = int(np.count_nonzero(np.abs(estimates - observed) >= abs(observed)))
    return float((extreme + 1) / (resamples + 1))


def sprt_normal(
    differences: Sequence[float],
    *,
    delta1: float,
    sigma: float,
    alpha: float = 0.05,
    beta: float = 0.20,
) -> SPRTResult:
    """Wald SPRT for ``H0: delta = 0`` against ``H1: delta = delta1``.

    ``sigma`` is the *assumed* standard deviation of one observation and is
    treated as known; estimating it from the same data invalidates the nominal
    error rates. Callers must fix it before the run (for example from a pilot)
    and record it in the receipt.
    """
    if delta1 == 0.0:
        raise ValueError("delta1 must be non-zero")
    if sigma <= 0.0:
        raise ValueError("sigma must be positive")
    if not 0.0 < alpha < 1.0 or not 0.0 < beta < 1.0:
        raise ValueError("alpha and beta must be in (0, 1)")
    boundary_high = float(np.log((1.0 - beta) / alpha))
    boundary_low = float(np.log(beta / (1.0 - alpha)))
    llr = 0.0
    status = "continue"
    n = 0
    for value in differences:
        llr += (delta1 * (2.0 * float(value) - delta1)) / (2.0 * sigma * sigma)
        n += 1
        if llr >= boundary_high:
            status = "accept_h1"
            break
        if llr <= boundary_low:
            status = "accept_h0"
            break
    return SPRTResult(
        status=status,
        llr=llr,
        n=n,
        boundary_low=boundary_low,
        boundary_high=boundary_high,
        delta1=delta1,
        alpha=alpha,
        beta=beta,
    )


def sprt_bernoulli(
    outcomes: Sequence[int],
    *,
    p0: float,
    p1: float,
    alpha: float = 0.05,
    beta: float = 0.20,
) -> SPRTResult:
    """Wald SPRT for a Bernoulli success rate between ``p0`` and ``p1``."""
    if not 0.0 < p0 < p1 < 1.0:
        raise ValueError("need 0 < p0 < p1 < 1")
    if not 0.0 < alpha < 1.0 or not 0.0 < beta < 1.0:
        raise ValueError("alpha and beta must be in (0, 1)")
    boundary_high = float(np.log((1.0 - beta) / alpha))
    boundary_low = float(np.log(beta / (1.0 - alpha)))
    log_ratio_success = float(np.log(p1 / p0))
    log_ratio_failure = float(np.log((1.0 - p1) / (1.0 - p0)))
    llr = 0.0
    status = "continue"
    n = 0
    for outcome in outcomes:
        if outcome not in (0, 1):
            raise ValueError("outcomes must be 0 or 1")
        llr += log_ratio_success if outcome == 1 else log_ratio_failure
        n += 1
        if llr >= boundary_high:
            status = "accept_h1"
            break
        if llr <= boundary_low:
            status = "accept_h0"
            break
    return SPRTResult(
        status=status,
        llr=llr,
        n=n,
        boundary_low=boundary_low,
        boundary_high=boundary_high,
        delta1=p1 - p0,
        alpha=alpha,
        beta=beta,
    )


def holm_adjust(pvalues: Sequence[float]) -> tuple[float, ...]:
    """Return Holm-adjusted p-values in the input order."""
    values = [float(value) for value in pvalues]
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("p-values must be in [0, 1]")
    m = len(values)
    order = sorted(range(m), key=lambda index: values[index])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        candidate = values[index] * (m - rank)
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return tuple(adjusted)
