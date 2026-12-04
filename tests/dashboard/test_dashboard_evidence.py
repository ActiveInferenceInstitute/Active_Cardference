"""Dashboard evidence keeps recorded quantities and diagnostics separate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from gnn_cards.dashboard import evidence
from gnn_cards.validation.golden import load_record, record_path


def _report(name: str) -> dict[str, Any]:
    return next(report for report in evidence.build_evidence()["reports"] if report["id"] == name)


def test_reports_identify_the_exact_packaged_bytes_and_rebuild_command() -> None:
    payload = evidence.build_evidence()
    assert payload["schema_version"] == "cardference-evidence-v1"
    assert payload["benchmark"]["resampling_unit"] == "Complete deal block"
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    assert {report["id"] for report in payload["reports"]} == {
        "blackjack", "baccarat", "kuhn", "leduc", "poker_frequencies", "war", "rng_validation",
        "model_inference_audit", "strategy_tournament_smoke",
        "benchmark_study", "policy_cost_study", "strategy_robustness", "gnn_learning_study",
    }
    for report in payload["reports"]:
        name = report["id"]
        record = load_record(name)
        source = report["source"]
        assert source == {
            "path": f"src/gnn_cards/validation/golden/{name}.json",
            "sha256": hashlib.sha256(record_path(name).read_bytes()).hexdigest(),
            "command": record["generated_by"],
            "seed": record["root_seed"],
            "bit_generator": record["bit_generator"],
        }
        assert report["checks"] == [
            {"rule": check["rule"], "passed": check["passed"]}
            for check in record["checks"]["acceptance"]
        ]
        for measurement in report["measurements"]:
            assert measurement["estimand"]
            if measurement["kind"] == "exact":
                assert measurement["sample"] is measurement["uncertainty"] is None
            elif measurement["kind"] == "sampled":
                assert measurement["sample"]["size"] > 0


def test_blackjack_interval_and_acceptance_band_are_distinct() -> None:
    report = _report("blackjack")
    recorded = load_record("blackjack")["estimate"]
    returns, dealer, slope = report["measurements"]
    assert returns["value"] == pytest.approx(100 * recorded["mean_edge"])
    assert returns["value"] < 0
    assert returns["sample"] == {"size": recorded["rounds"], "unit": "fresh-shoe rounds"}
    assert returns["uncertainty"]["lower"] == pytest.approx(100 * recorded["ci95"][0])
    assert returns["uncertainty"]["upper"] == pytest.approx(100 * recorded["ci95"][1])
    assert returns["reference"]["lower"] == pytest.approx(100 * recorded["acceptance_band"][0])
    assert returns["reference"]["upper"] == pytest.approx(100 * recorded["acceptance_band"][1])
    assert dealer["kind"] == "exact"
    assert slope["uncertainty"] is None
    assert "within dealt-down shoes" in slope["sample"]["unit"]
    dealer_plot = report["plots"][0]
    ace = next(point for point in dealer_plot["series"][1]["points"] if point["x"] == "ace")
    assert ace["y"] == dealer["value"]


def test_exact_baccarat_edges_and_engine_diagnostic_use_separate_domains() -> None:
    report = _report("baccarat")
    record = load_record("baccarat")
    banker, player, tie, diagnostic = report["measurements"]
    for bet, result in zip(("banker", "player", "tie"), (banker, player, tie), strict=True):
        assert result["kind"] == "exact"
        assert result["value"] == pytest.approx(100 * record["enumeration"]["edges"][bet])
        assert result["sample"] is None
    assert diagnostic["kind"] == "diagnostic"
    assert diagnostic["sample"] == {"size": record["engine_check"]["deals"], "unit": "seeded coups"}


def test_war_length_counts_only_terminating_games() -> None:
    report = _report("war")
    record = load_record("war")["summary"]
    cycles, length = report["measurements"]
    assert cycles["sample"]["size"] == record["sample_size"]
    assert length["sample"]["size"] == record["terminated"]
    assert length["uncertainty"] is None


def test_strategy_study_preserves_all_configuration_and_rating_scopes() -> None:
    record = load_record("benchmark_study")
    report = _report("benchmark_study")
    plots = {plot["id"]: plot for plot in report["plots"]}
    measures = {item["id"]: item for item in report["measurements"]}
    assert len(plots) == len(record["focal"]) + len(record["head_to_head"])
    for row in record["focal"]:
        group = f"study-focal-{row['game']}-{row['players']}"
        assert plots[group]["unit"] == row["outcome_units"]
        assert len([m for m in report["measurements"]
                    if m["id"].startswith(group + ":") and m["id"].endswith(":pair")]) == 10
    for row in record["head_to_head"]:
        rating = plots[f"study-rating-{row['game']}"]
        assert rating["kind"] == "interval" and rating["unit"] == "Elo points"
        for point, result in zip(rating["series"][0]["points"], row["ratings"], strict=True):
            assert [point["y"], point["low"], point["high"]] == [
                result["elo"], result["low"], result["high"],
            ]
        for pair in row["pairs"]:
            a, b = pair["policy_a"], pair["policy_b"]
            measure = measures[f"study-rating-{row['game']}:{a}:{b}:score"]
            observed, fitted = pair["score_a"]["estimate"], pair["fitted_score_a"]
            assert measure["value"] == observed
            assert f"Fitted score {fitted:.1%}" in measure["note"]
            assert f"{100 * (observed - fitted):+.1f} percentage points" in measure["note"]


def test_strategy_timing_is_diagnostic_and_storage_counts_are_exact() -> None:
    report = _report("policy_cost_study")
    rows = {row["id"]: row for row in report["measurements"]}
    assert rows["study-cost-holdem-2:gnn:wall"]["kind"] == "diagnostic"
    assert rows["study-cost-holdem-2:gnn:fixed"]["value"] > 0
    assert rows["study-cost-holdem-2:gnn:weights"]["value"] == 0
    assert rows["study-cost-holdem-2:neural-rl:weights"]["kind"] == "exact"
    assert rows["study-cost-holdem-2:neural-rl:weights"]["value"] > 0


def test_robustness_preserves_crossed_and_seed_conditional_contrasts() -> None:
    record = load_record("strategy_robustness")
    report = _report("strategy_robustness")
    plots = {plot["id"]: plot for plot in report["plots"]}
    measures = {item["id"]: item for item in report["measurements"]}
    assert report["robustness"]["summary"] == record["summary"]
    for shard in record["provenance"]:
        scope = f"{shard['game']}-{shard['players']}"
        proof = report["robustness"]["provenance"][scope]
        assert proof["ordered_blocks_sha256"] == shard["ordered_blocks_sha256"]
        assert proof["raw_file_sha256"] == shard["raw_file_sha256"]
    for row in record["focal"]:
        scope = f"{row['game']}-{row['players']}"
        group = f"robust-focal-{scope}"
        seed_plot = plots[f"robust-seeds-{scope}"]
        assert plots[group]["unit"] == seed_plot["unit"] == row["outcome_units"]
        assert plots[group]["reference_y"] == seed_plot["reference_y"] == 0
        policy = next(item for item in row["policies"] if item["policy"] == "neural-rl")
        pooled = measures[f"{group}:{row['roster']}:neural-rl"]
        assert pooled["value"] == policy["contrast"]["estimate"]
        assert pooled["sample"]["size"] == row["deals"]
        assert pooled["uncertainty"]["method"].startswith("Crossed")
        assert pooled["uncertainty"]["lower"] == policy["contrast"]["low"]
        for seed in policy["seeds"]:
            measure = measures[f"{pooled['id']}:{seed['training_seed']}"]
            assert measure["value"] == seed["contrast"]["estimate"]
            assert "conditional on seed" in measure["uncertainty"]["method"]
            assert seed["checkpoint_sha256"] in measure["note"]
        assert len(seed_plot["series"]) == len(policy["seeds"]) + 1


def test_robust_ratings_use_numeric_trainable_count_within_each_seed_pool() -> None:
    record = load_record("strategy_robustness")
    report = _report("strategy_robustness")
    plots = {plot["model_scope"]: plot for plot in report["plots"]
             if plot["group"] == "Ratings by model size"}
    assert set(plots) == {f"{row['game']}-{row['players']}" for row in record["ratings"]}
    for row in record["ratings"]:
        scope = f"{row['game']}-{row['players']}"
        plot = plots[scope]
        assert plot["kind"] == "interval" and plot["unit"] == "Elo points"
        assert not plot["dodge"]
        models = {model["policy"]: model for model in report["model_profiles"][scope]}
        series = {entry["label"]: entry for entry in plot["series"]}
        gnn, neural = models["gnn"], models["neural-rl"]
        assert gnn["trainable_parameters"] == 0 < gnn["fixed_tensor_cells"]
        assert neural["trainable_parameters"] == sum(
            item["elements"] for item in neural["parameters"]
        )
        assert neural["runtime_trainable_parameters"] == 0
        checkpoints = neural["provenance"]["checkpoints"]
        assert {item["training_seed"] for item in checkpoints} == {
            str(pool["training_seed"]) for pool in row["seeds"]
        }
        for index, pool in enumerate(row["seeds"]):
            for result in pool["ratings"]:
                model = models[result["policy"]]
                point = series[model["name"]]["points"][index]
                assert point == {
                    "x": model["trainable_parameters"], "y": result["elo"],
                    "low": result["low"], "high": result["high"],
                    "label": f"RL seed {pool['training_seed']}",
                }


def test_gnn_learning_curves_and_parameter_partitions_match_the_receipt() -> None:
    record = load_record("gnn_learning_study")
    report = _report("gnn_learning_study")
    plots = {plot["id"]: plot for plot in report["plots"]}
    measures = {row["id"]: row for row in report["measurements"]}
    assert report["learning_study"]["configurations"] == len(record["curves"])
    assert len(plots) == 4 * len(record["curves"])
    for curve in record["curves"]:
        scope = f"{curve['game']}-{curve['players']}"
        models = {model["policy"]: model for model in report["model_profiles"][scope]}
        assert set(models) == {"gnn", "gnn-learn-a", "gnn-learn-b", "gnn-learn-ab", "neural-rl"}
        fixed = models["gnn"]
        assert fixed["trainable_parameters"] == fixed["learnable_tensor_cells"] == 0
        for model in models.values():
            assert model["runtime_trainable_parameters"] == 0
        for policy in ("gnn-learn-a", "gnn-learn-b", "gnn-learn-ab"):
            model = models[policy]
            assert 0 < model["learnable_degrees_of_freedom"] <= model["learnable_tensor_cells"]
            assert (model["fixed_tensor_cells"] + model["learnable_tensor_cells"]
                    == fixed["fixed_tensor_cells"])
        for metric in ("score", "vs_fixed", "vs_neural", "vs_initial"):
            plot_id = f"learning-{metric}-{scope}"
            plot = plots[plot_id]
            assert plot["kind"] == "line" and plot["unit"] == curve["outcome_units"]
            assert plot["reference_y"] == (None if metric == "score" else 0)
            if metric == "vs_neural":
                assert plot["group"] == "Difference from neural RL"
                assert plot["y_label"] == "Payoff minus neural RL"
            series = {series["label"]: series["points"] for series in plot["series"]}
            for point in curve["points"]:
                policy, episodes = point["policy"], point["training_episodes"]
                result = point[metric]
                name = "Fixed GNN" if policy == "gnn" else models[policy]["name"]
                assert {"x": episodes, "y": result["estimate"], "low": result["low"],
                        "high": result["high"], "label": None} in series[name]
                measure_id = f"{plot_id}:{policy}:{episodes}"
                measure = measures[measure_id]
                assert measure["sample"]["size"] == curve["heldout_deals"]
                if metric == "vs_neural" and policy == "gnn":
                    assert measure["uncertainty"]["method"].startswith("Crossed")
                    assert "neural RL seeds" in measure["note"]
                if metric == "vs_neural" and policy == "neural-rl":
                    assert measure["uncertainty"]["method"] == "Identity contrast"
                    assert result["estimate"] == result["low"] == result["high"] == 0
                for replicate in point["replicates"]:
                    row = measures[f"{measure_id}:{replicate['training_seed']}"]
                    assert row["value"] == replicate[metric]["estimate"]
                    assert replicate["checkpoint_sha256"] in row["note"]


@pytest.mark.parametrize("body", [None, "{\"estimate\": NaN}", "{}"])
def test_unreadable_or_malformed_records_report_unavailable(
    body: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "blackjack.json"
    if body is not None:
        target.write_text(body, encoding="utf-8")
    monkeypatch.setattr(evidence, "record_path", lambda _name: target)
    with pytest.raises(evidence.EvidenceError, match=r"^Packaged evidence .* blackjack\.$"):
        evidence.build_evidence()
