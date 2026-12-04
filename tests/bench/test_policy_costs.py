"""Cost probes measure real policy calls on one matched set of decisions."""

import json
from pathlib import Path

from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.bench.policy_costs import CostConfig, main, measure_game
from gnn_cards.bench.tournament import DEFAULT_POLICIES


def test_matching_is_independent_of_warmup_deals() -> None:
    # Given the same measured deal seeds and different warm-up counts
    cold = CostConfig(deals=2, warmup_deals=0, root_seed=7)
    warm = CostConfig(deals=2, warmup_deals=1, root_seed=7)

    # When the policies process actual engine trajectories
    left, right = (measure_game("kuhn", 2, config) for config in (cold, warm))

    # Then every policy sees the same decisions and the warm-up stays out of the samples
    assert left["context_sha256"] == right["context_sha256"]
    assert left["candidate_counts"] == right["candidate_counts"]
    assert right["contexts"] == sum(right["contexts_per_seat"]) > 0
    assert right["candidate_counts"]["n"] == right["contexts"]
    assert tuple(row["policy"] for row in right["policies"]) == DEFAULT_POLICIES
    for row in right["policies"]:
        assert row["decision_wall_ms"]["n"] == row["decision_cpu_ms"]["n"] == right["contexts"]
        assert row["setup_wall_ms"]["n"] == row["reset_wall_ms"]["n"] == 4
        assert row["replay_commit_wall_ms"]["n"] == (right["contexts"] if row["policy"] == "gnn"
                                                     else 0)


def test_policy_inventory_uses_the_runtime_models() -> None:
    # Given a shipped play model and the corresponding decision workload
    model = build_game_gnn_agent("baccarat", seat=0, players=2).model
    arrays = (*model.A, *model.B, *model.C, *model.D, model.E)

    # When the measured policies are inventoried
    row = measure_game("baccarat", 2, CostConfig(deals=2, warmup_deals=0))
    inventory = {policy["policy"]: policy["inventory"] for policy in row["policies"]}

    # Then fixed tensors, fitted weights and source heuristics are accounted for separately
    assert inventory["gnn"]["fixed_model_entries"] == sum(array.size for array in arrays)
    assert inventory["gnn"]["fixed_model_bytes"] == sum(array.nbytes for array in arrays)
    assert inventory["gnn"]["model_policies"] == model.n_policies()
    assert inventory["gnn"]["learned_parameters"] == 0
    neural = inventory["neural-rl"]
    assert neural["learned_parameters"] == 264
    assert neural["learned_weight_bytes"] == sum(array["bytes"] for array in neural["arrays"])
    assert neural["runtime_trainable_parameters"] == 0
    assert inventory["rule-informed"]["kind"] == inventory["rule-stochastic"]["kind"] == (
        "hand_written_heuristic"
    )
    assert inventory["rule-stochastic"]["temperature"] > 0
    assert inventory["random"]["arrays"] == []


def test_war_receipt_keeps_automatic_work_separate(tmp_path: Path) -> None:
    # Given an automatic game and an output file
    out = tmp_path / "costs.json"

    # When the CLI measures only War
    assert main(["--games", "war", "--deals", "2", "--out", str(out)]) == 0

    # Then no player decision timings or policy parameters are reported
    (war,) = json.loads(out.read_text())["games"]
    assert war["status"] == "automatic"
    assert war["contexts"] == 0
    assert war["policies"] == []
    assert war["candidate_counts"]["p95"] is None
    assert war["episodes"] == 2
