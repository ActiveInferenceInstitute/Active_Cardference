"""Focal substitution keeps opponents and matched deal blocks explicit."""

import json
from pathlib import Path

import pytest

from gnn_cards.bench.compare import main as compare_main
from gnn_cards.bench.game_spec import load_game_spec
from gnn_cards.bench.tournament import TournamentConfig, main, run_tournament, war_baseline


def test_matched_focal_substitution_repeats_payoffs_and_seats() -> None:
    config = TournamentConfig(
        "kuhn", 2, ("first-legal", "last-legal"), ("rule-informed",),
        "first-legal", 3, 7, resamples=32,
    )
    first = run_tournament(config)
    second = run_tournament(config, workers=2)
    assert first["paired_payoffs_sha256"] == second["paired_payoffs_sha256"]
    assert first["summaries"] == second["summaries"]
    assert first["episodes"] == 12
    assert all(len(row["focal_payoffs"]["last-legal"]) == 2 for row in first["blocks"])
    reference, candidate = first["summaries"]
    contrast = candidate["contrast"]["candidate_minus_reference"]
    assert contrast["estimate"] == pytest.approx(
        candidate["raw_payoff"]["estimate"] - reference["raw_payoff"]["estimate"]
    )
    assert contrast["blocks"] == 3
    assert set(row["agent"] for row in first["focal_decision_budgets"]) == set(config.policies)


def test_variable_size_compare_loader_resolves_engine_seats() -> None:
    spec, source = load_game_spec("hanabi", players=4)
    assert spec.n_players == 4
    assert spec.hooks.n_players == 4
    assert source["digest"] == spec.digest


def test_war_is_measured_as_automatic() -> None:
    first = war_baseline(2, 7)
    second = war_baseline(2, 7)
    assert first["status"] == "automatic"
    assert first["outcomes_sha256"] == second["outcomes_sha256"]
    assert first["termination_counts"] == second["termination_counts"]
    assert "summaries" not in first


def test_tournament_selects_all_declared_player_counts(tmp_path: Path) -> None:
    out = tmp_path / "tournament.json"
    assert main([
        "--games", "uno", "--all-seat-counts", "--deals", "2", "--resamples", "8",
        "--policies", "first-legal,last-legal", "--reference", "first-legal", "--out", str(out),
    ]) == 0
    rows = json.loads(out.read_text())["games"]
    assert [row["config"]["players"] for row in rows] == [2, 3, 4]
    assert all(len(row["config"]["opponents"]) == row["config"]["players"] - 1 for row in rows)


def test_compare_supports_shipped_gnn_strategy_id(tmp_path: Path) -> None:
    out = tmp_path / "compare.json"
    assert compare_main([
        "--game", "kuhn", "--agents", "gnn,rule-informed", "--deals", "2",
        "--bootstrap-resamples", "8", "--out", str(out), "--quiet",
    ]) == 0
    record = json.loads(out.read_text())
    assert record["results"]["model_source"]["kind"] == "shipped-gnn"
    assert len(record["results"]["model_source"]["document_sha256"]) == 64
