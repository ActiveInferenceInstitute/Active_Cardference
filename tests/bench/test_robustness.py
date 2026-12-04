"""Scientific regression checks for paired, cross-seed engine benchmarks."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from gnn_cards.agents.neural import FEATURE_VERSION, HIDDEN, WEIGHT_COUNT
from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.robustness import (
    FIXED_POLICIES,
    RobustnessConfig,
    crossed_interval,
    load_checkpoints,
    run_robustness,
)
from gnn_cards.bench.tournament import DEFAULT_POLICIES
from gnn_cards.bench.train_neural import train_game
from gnn_cards.core.rng import SeedTree


def test_crossed_bootstrap_shares_deal_indices_across_checkpoint_rows() -> None:
    # Each held-out deal has the same seed-averaged contrast, but the conditional
    # checkpoint effects vary with the deal. Compute the two-margin draw directly.
    data = np.array([[1.0, 4.0, 7.0], [7.0, 4.0, 1.0]])
    estimate = crossed_interval(data, rng=np.random.default_rng(12), resamples=16, confidence=.8)
    rng = np.random.default_rng(12)
    expected = []
    for _ in range(16):
        seeds = rng.integers(2, size=2)
        deals = rng.integers(3, size=3)
        expected.append(data[np.ix_(seeds, deals)].mean())
    assert estimate.estimate == 4
    assert [estimate.low, estimate.high] == pytest.approx(np.quantile(expected, [.1, .9]))
    assert estimate.blocks == 3
    assert estimate.n == 6


def _train_kuhn_checkpoints(directory: Path) -> None:
    for seed in (11, 29):
        tree = SeedTree(seed)
        record = {
            "schema": 1, "feature_version": FEATURE_VERSION, "hidden_units": HIDDEN,
            "root_seed": seed, "seed_manifest": tree.manifest(),
            "games": dict.fromkeys(DECISION_GAMES) | {"kuhn": train_game("kuhn", 8, tree)},
        }
        (directory / f"seed-{seed}.json").write_text(json.dumps(record), encoding="utf-8")


def test_real_kuhn_design_keeps_deal_pairing_and_seed_heldout_identity(tmp_path: Path) -> None:
    _train_kuhn_checkpoints(tmp_path)
    checkpoints = load_checkpoints(tmp_path, "kuhn")
    assert [item.training_seed for item in checkpoints] == [11, 29]
    assert len({item.weights_sha256 for item in checkpoints}) == 2
    with pytest.raises(ValueError, match="held-out root"):
        run_robustness(RobustnessConfig("kuhn", 3, 11), checkpoints)
    config = RobustnessConfig("kuhn", 3, 73, resamples=12, rating_resamples=12)
    evidence, raw = run_robustness(config, checkpoints)
    parallel, parallel_raw = run_robustness(config, checkpoints, workers=2)
    assert raw == parallel_raw
    assert evidence["ordered_blocks_sha256"] == parallel["ordered_blocks_sha256"]
    assert evidence["ordered_blocks_sha256"] == sha256_digest(raw)
    assert [row["roster"] for row in evidence["focal"]] == [
        "rule-informed", "rule-stochastic", "gnn",
    ]
    assert evidence["summary"]["focal_appearances"] == 108
    assert evidence["summary"]["focal_episodes"] == 81
    assert evidence["summary"]["head_to_head_episodes"] == 84
    assert evidence["summary"]["head_to_head_fitted_leg_appearances"] == 120
    assert evidence["summary"]["total_episodes"] == 165
    focal_blocks = raw["focal"][0]["blocks"]
    first_roster = np.asarray([block["payoffs"][0] for block in focal_blocks])
    focal = evidence["focal"][0]
    policy = {row["policy"]: row for row in focal["policies"]}
    assert policy["rule-informed"]["contrast"]["estimate"] == 0
    assert policy["gnn"]["contrast"]["estimate"] == pytest.approx(
        (first_roster[:, 0] - first_roster[:, 1]).mean()
    )
    assert focal["neural_vs_gnn"]["contrast"]["estimate"] == pytest.approx(
        (first_roster[:, len(FIXED_POLICIES):] - first_roster[:, 0, None]).mean()
    )
    fixed_pairs = [
        index for index, pair in enumerate(combinations(DEFAULT_POLICIES, 2))
        if "neural-rl" not in pair
    ]
    for block in raw["ratings"]["blocks"]:
        for pair in fixed_pairs:
            assert block["scores_a"][0][pair] == block["scores_a"][1][pair]
            assert block["payoffs_a"][0][pair] == block["payoffs_a"][1][pair]
    models = {row["policy"]: row for row in evidence["models"]}
    assert models["neural-rl"]["trainable_parameters"] == WEIGHT_COUNT
    assert models["neural-rl"]["runtime_trainable_parameters"] == 0
    assert models["gnn"]["trainable_parameters"] == 0
    assert models["gnn"]["fixed_tensor_cells"] == sum(
        item["elements"] for item in models["gnn"]["parameters"]
    )
