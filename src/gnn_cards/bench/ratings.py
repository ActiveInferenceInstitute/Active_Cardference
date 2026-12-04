"""Regularized Bradley-Terry score ratings with whole-deal uncertainty."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gnn_cards.bench.stats import block_bootstrap_ci

ELO_CENTER = 1500.0
ELO_PER_LOG_ODDS = 400.0 / math.log(10.0)
RATING_RIDGE = 1.0


def _fit_logits(
    design: NDArray[np.float64],
    points: NDArray[np.float64],
    legs_per_pair: int,
) -> NDArray[np.float64]:
    """Solve the strictly convex ridge objective by damped Newton steps."""
    theta = np.zeros(design.shape[1])
    penalty = RATING_RIDGE * np.eye(theta.size)

    def loss(candidate: NDArray[np.float64]) -> float:
        logits = design @ candidate
        return float(
            (legs_per_pair * np.logaddexp(0.0, logits) - points * logits).sum()
            + 0.5 * RATING_RIDGE * (candidate @ candidate)
        )

    for _ in range(100):
        logits = design @ theta
        probabilities = np.exp(-np.logaddexp(0.0, -logits))
        gradient = design.T @ (legs_per_pair * probabilities - points) + RATING_RIDGE * theta
        if np.max(np.abs(gradient)) < 1e-9:
            return np.asarray(theta - theta.mean())
        curvature = legs_per_pair * probabilities * (1.0 - probabilities)
        hessian = (design.T * curvature) @ design + penalty
        step = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(step)) < 1e-10:
            return np.asarray(theta - theta.mean())
        current_loss = loss(theta)
        for _ in range(30):
            candidate = theta - step
            if loss(candidate) <= current_loss + 1e-12:
                theta = candidate
                break
            step *= 0.5
        else:
            raise ArithmeticError("Bradley-Terry line search did not converge")
    raise ArithmeticError("Bradley-Terry fit did not converge")


def summarize_ratings(
    policies: Sequence[str],
    score_blocks: Sequence[Sequence[Sequence[float]]],
    payoff_blocks: Sequence[Sequence[Sequence[float]]],
    *,
    rng: np.random.Generator,
    resamples: int,
    confidence: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fit ratings and pair summaries from [deal, unordered pair, seat of A] arrays."""
    pairs = list(combinations(range(len(policies)), 2))
    scores = np.asarray(score_blocks, dtype=np.float64)
    payoffs = np.asarray(payoff_blocks, dtype=np.float64)
    shape = (len(score_blocks), len(pairs), 2)
    if (
        len(policies) < 2
        or len(set(policies)) != len(policies)
        or shape[0] < 2
        or scores.shape != shape
        or payoffs.shape != shape
        or not np.isin(scores, (0.0, 0.5, 1.0)).all()
        or not np.isfinite(payoffs).all()
    ):
        raise ValueError("ratings require two seat swaps per pair in at least two complete deals")
    if resamples < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("ratings require positive resamples and confidence in (0, 1)")

    design = np.zeros((len(pairs), len(policies)), dtype=np.float64)
    for pair, (a, b) in enumerate(pairs):
        design[pair, a], design[pair, b] = 1.0, -1.0
    points_by_deal = scores.sum(axis=2)
    deals = len(points_by_deal)
    legs_per_pair = 2 * deals
    theta = _fit_logits(design, points_by_deal.sum(axis=0), legs_per_pair)
    fitted_scores = np.exp(-np.logaddexp(0.0, -(design @ theta)))
    elo = ELO_CENTER + ELO_PER_LOG_ODDS * theta
    samples = np.empty((resamples, len(policies)), dtype=np.float64)
    for sample in range(resamples):
        selected = rng.integers(deals, size=deals)
        draw = _fit_logits(design, points_by_deal[selected].sum(axis=0), legs_per_pair)
        samples[sample] = ELO_CENTER + ELO_PER_LOG_ODDS * draw
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, (tail, 1.0 - tail), axis=0)
    ratings = [
        {
            "policy": policy,
            "elo": float(elo[index]),
            "low": float(low[index]),
            "high": float(high[index]),
        }
        for index, policy in enumerate(policies)
    ]

    pair_rows = []
    for pair, (a, b) in enumerate(pairs):
        pair_scores = scores[:, pair]
        pair_rows.append({
            "policy_a": policies[a],
            "policy_b": policies[b],
            "wins_a": int(np.count_nonzero(pair_scores == 1.0)),
            "draws": int(np.count_nonzero(pair_scores == 0.5)),
            "losses_a": int(np.count_nonzero(pair_scores == 0.0)),
            "score_a": asdict(block_bootstrap_ci(
                pair_scores.tolist(), rng=rng, resamples=resamples, confidence=confidence,
            )),
            "payoff_a": asdict(block_bootstrap_ci(
                payoffs[:, pair].tolist(), rng=rng, resamples=resamples, confidence=confidence,
            )),
            "fitted_score_a": float(fitted_scores[pair]),
        })
    return ratings, pair_rows
