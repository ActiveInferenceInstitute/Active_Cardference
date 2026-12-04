"""The study keeps matched focal payoffs separate from duplicate Elo fits."""

import json
from pathlib import Path

import numpy as np
import pytest

from gnn_cards.bench.ratings import summarize_ratings
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.study import RATED_GAMES, StudyConfig, main, run_study


def test_default_study_preflights_every_decision_variant() -> None:
    configs = StudyConfig().focal_configs()
    assert len(configs) == 15
    assert sum(item.players for item in configs) == 40
    assert {item.game for item in configs if item.players == 2 and item.game in RATED_GAMES} == {
        "draw5", "holdem", "kuhn", "leduc", "uno",
    }
    assert [item.players for item in configs if item.game == "hanabi"] == [2, 3, 4, 5]
    assert [item.players for item in configs if item.game == "uno"] == [2, 3, 4]


def test_specialized_candidates_are_preflighted_for_selected_games() -> None:
    roster = ("rule-informed", "blackjack-basic", "blackjack-hilo")
    item, = StudyConfig(games=("blackjack",), policies=roster).focal_configs()
    assert item.policies == roster
    with pytest.raises(ValueError, match="unavailable for kuhn"):
        StudyConfig(games=("blackjack", "kuhn"), policies=roster).focal_configs()


def test_dual_arms_have_independent_and_parallel_reproducible_blocks() -> None:
    config = StudyConfig(
        games=("kuhn",), policies=("first-legal", "last-legal"), reference="first-legal",
        focal_deals=4, h2h_deals=4, root_seed=191, resamples=32, rating_resamples=32,
    )
    report = run_study(config)
    parallel = run_study(config, workers=2)
    assert report["validation"] == parallel["validation"]
    focal, = report["focal"]
    h2h, = report["head_to_head"]
    assert h2h == parallel["head_to_head"][0]
    assert report["validation"]["focal_episodes"] == 16
    assert report["validation"]["head_to_head_episodes"] == 8
    assert report["validation"]["head_to_head_pairs"] == 1
    assert {block["deal_key"] for block in focal["blocks"]}.isdisjoint(
        block["deal_key"] for block in h2h["blocks"]
    )
    assert h2h["paired_outcomes_sha256"] == sha256_digest(h2h["blocks"])
    for block in h2h["blocks"]:
        payoffs, = block["payoffs_a"]
        scores, = block["scores_a"]
        assert len(scores) == len(payoffs) == 2
        assert scores == [1.0 if payoff > 0 else 0.0 for payoff in payoffs]
    pair, = focal["pairwise_focal"]
    assert pair["a_minus_b"]["estimate"] == pytest.approx(
        focal["summaries"][0]["raw_payoff"]["estimate"]
        - focal["summaries"][1]["raw_payoff"]["estimate"]
    )


def test_regularized_elo_centers_and_accounts_for_ties() -> None:
    scores = [
        [[1.0, 1.0], [1.0, 1.0], [0.5, 0.5]],
        [[1.0, 0.5], [1.0, 1.0], [0.5, 0.5]],
        [[1.0, 1.0], [1.0, 1.0], [0.5, 1.0]],
        [[1.0, 1.0], [1.0, 0.5], [0.0, 0.5]],
    ]
    payoffs = [[[2.0 * score - 1.0 for score in legs] for legs in deal] for deal in scores]
    rows, pairs = summarize_ratings(
        ("a", "b", "c"), scores, payoffs,
        rng=np.random.default_rng(12), resamples=64, confidence=0.95,
    )
    assert sum(row["elo"] for row in rows) / len(rows) == pytest.approx(1500.0)
    assert rows[0]["elo"] > rows[1]["elo"]
    assert rows[0]["elo"] > rows[2]["elo"]
    assert rows[0]["low"] < rows[0]["high"]
    assert (pairs[0]["wins_a"], pairs[0]["draws"], pairs[0]["losses_a"]) == (7, 1, 0)
    assert pairs[0]["score_a"]["estimate"] == pytest.approx(7.5 / 8)
    assert pairs[0]["score_a"]["blocks"] == 4
    assert pairs[0]["score_a"]["n"] == 8
    assert 0.5 < pairs[0]["fitted_score_a"] < 1.0

    tied, tied_pairs = summarize_ratings(
        ("a", "b"), [[[0.5, 0.5]]] * 2, [[[0.0, 0.0]]] * 2,
        rng=np.random.default_rng(12), resamples=8, confidence=0.95,
    )
    assert all(row["elo"] == row["low"] == row["high"] == 1500 for row in tied)
    assert tied_pairs[0]["fitted_score_a"] == 0.5


def test_cli_omits_head_to_head_by_default(tmp_path: Path) -> None:
    path = tmp_path / "study.json"
    assert main([
        "--games", "kuhn", "--policies", "first-legal,last-legal", "--reference", "first-legal",
        "--focal-deals", "2", "--resamples", "8", "--out", str(path),
    ]) == 0
    receipt = json.loads(path.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == "cardference-policy-study-v1"
    assert receipt["head_to_head"] == []
    assert receipt["rating_scope"][0]["eligible"]
    assert receipt["validation"]["total_episodes"] == 8
    assert receipt["command"][-2:] == ["--out", str(path)]
