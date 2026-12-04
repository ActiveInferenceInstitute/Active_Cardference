"""Evidence invariants for learning comparisons on the composable game engines."""

from dataclasses import replace
from pathlib import Path
from shutil import copytree
from typing import Any

import pytest

from gnn_cards.bench import learning_study
from gnn_cards.bench.learning_study import (
    FIXED,
    GNN_MODES,
    LEARNERS,
    NEURAL,
    POLICIES,
    LearningStudyConfig,
    combine_shards,
    run_learning_study,
)
from gnn_cards.bench.report import sha256_digest


@pytest.fixture(scope="module")
def study_config() -> LearningStudyConfig:
    return LearningStudyConfig(
        "kuhn", training_seeds=(101, 211), checkpoints=(0, 4, 8), deals=3,
        root_seed=373, resamples=30,
    )


@pytest.fixture(scope="module")
def study(study_config: LearningStudyConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    return run_learning_study(study_config)


def test_real_training_and_frozen_evaluation(
    study: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    receipt, raw = study
    assert receipt["ordered_blocks_sha256"] == sha256_digest(raw)
    assert all(check["passed"] for check in receipt["checks"]["acceptance"])
    config = raw["config"]
    assert config["root_seed"] not in config["training_seeds"]
    assert config["train_domain"] != config["heldout_domain"]
    row, = raw["configurations"]
    assert row["players"] == 2
    assert receipt["summary"]["training_episodes"] == 2 * 8 * len(LEARNERS)

    for training in row["training"]:
        assert [episode["seat"] for episode in training["episodes"]] == [0, 1] * 4
        assert [checkpoint["training_episodes"] for checkpoint in training["checkpoints"]] == [
            0, 4, 8,
        ]
        snapshots = training["checkpoints"][-1]["policies"]
        assert snapshots["gnn-learn-a"]["a_l1_change"] > 0
        assert snapshots["gnn-learn-a"]["b_l1_change"] == 0
        assert snapshots["gnn-learn-b"]["a_l1_change"] == 0
        assert snapshots["gnn-learn-b"]["b_l1_change"] > 0
        assert snapshots["gnn-learn-ab"]["a_l1_change"] > 0
        assert snapshots["gnn-learn-ab"]["b_l1_change"] > 0
        assert snapshots["gnn-learn-ab"]["updates"]["terminal"] == 8
        assert snapshots[NEURAL]["weight_l1_change"] > 0

    for block in row["blocks"]:
        assert all(check["before"] == check["after"] for check in block["freeze_checks"])
        for checkpoint_rows in block["checkpoint_payoffs"]:
            assert len(checkpoint_rows) == 3
            assert checkpoint_rows[0][:len(GNN_MODES)] == [block["fixed"]] * len(GNN_MODES)
            assert all(len(payoff) == 2 for checkpoint in checkpoint_rows for payoff in checkpoint)
    assert receipt["summary"]["heldout_episodes"] < receipt["summary"]["heldout_logical_episodes"]


def test_matched_intervals_and_model_inventory(
    study: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    receipt, _ = study
    assert [row["policy"] for row in receipt["models"]] == list(POLICIES)
    for model in receipt["models"]:
        assert model["stored_tensor_cells"] == (
            model["fixed_tensor_cells"] + model["learnable_tensor_cells"]
        )
        assert model["runtime_trainable_parameters"] == 0
        assert model["trainable_parameters"] == model["training_runtime_trainable_parameters"]
        assert sum(item["elements"] for item in model["parameters"]) == model["stored_tensor_cells"]
    fixed, a, b, ab, neural = receipt["models"]
    assert fixed["trainable_parameters"] == 0
    assert a["learnable_degrees_of_freedom"] < a["trainable_parameters"]
    assert ab["trainable_parameters"] == a["trainable_parameters"] + b["trainable_parameters"]
    assert neural["fixed_tensor_cells"] == 0
    assert neural["trainable_parameters"] == neural["learnable_degrees_of_freedom"]

    curve, = receipt["curves"]
    for point in curve["points"]:
        if point["training_episodes"] == 0 and point["policy"] in GNN_MODES:
            assert point["vs_fixed"]["estimate"] == 0
            assert point["vs_fixed"]["low"] == 0
            assert point["vs_fixed"]["high"] == 0
        if point["policy"] != FIXED:
            assert point["score"]["n"] == 6
            assert {replicate["score"]["n"] for replicate in point["replicates"]} == {3}
            assert point["vs_fixed"]["blocks"] == 3
        else:
            assert point["vs_initial"]["estimate"] == 0
            assert point["replicates"] == []


def test_combiner_binds_raw_evidence_and_rejects_duplicates(
    study: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    receipt, raw = study
    combined, aggregate = combine_shards([study])
    assert combined["summary"] == receipt["summary"]
    assert combined["ordered_blocks_sha256"] == sha256_digest(aggregate)
    assert "game" not in aggregate["config"]
    assert combined["curves"] == receipt["curves"]
    with pytest.raises(ValueError, match="duplicate"):
        combine_shards([study, study])
    with pytest.raises(ValueError, match="digest"):
        combine_shards([(receipt, {**raw, "configurations": []})])


def test_shared_game_decoder_changes_the_study_source_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = Path(learning_study.__file__)
    package = tmp_path / "gnn_cards"
    copytree(original.parents[1], package)
    monkeypatch.setattr(learning_study, "__file__", str(package / "bench" / original.name))
    before = learning_study._sources("hearts")
    decoder = package / "games" / "decode.py"
    decoder.write_bytes(decoder.read_bytes() + b"\n# Source identity changed.\n")
    after = learning_study._sources("hearts")
    assert after.keys() == before.keys()
    assert {name for name in before if before[name] != after[name]} == {"games/decode.py"}


def test_distinct_roots_and_valid_checkpoint_order(study_config: LearningStudyConfig) -> None:
    with pytest.raises(ValueError, match="distinct"):
        replace(study_config, root_seed=study_config.training_seeds[0])
    with pytest.raises(ValueError, match="increasing"):
        replace(study_config, checkpoints=(0, 8, 4))


def test_process_worker_count_does_not_change_evidence(
    study_config: LearningStudyConfig, study: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    assert run_learning_study(study_config, workers=2) == study


def test_matching_is_recomputed_from_the_ordered_evidence(
    study_config: LearningStudyConfig, study: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    import json

    from gnn_cards.bench.learning_study import _verify_matching

    _, raw = study
    row, = raw["configurations"]
    _verify_matching(study_config, row["players"], row["training"], row["blocks"])

    def tampered() -> list[dict[str, Any]]:
        # A JSON round trip, as the builder reads it: rows that share one
        # in-memory list while the study runs become independent values.
        return json.loads(json.dumps(row["blocks"]))

    wrong_deal = tampered()
    wrong_deal[0]["deal_key"] += 1
    with pytest.raises(ValueError, match="addressed deal"):
        _verify_matching(study_config, row["players"], row["training"], wrong_deal)

    missing_seat = tampered()
    missing_seat[1]["fixed"] = missing_seat[1]["fixed"][:-1]
    with pytest.raises(ValueError, match="focal seat"):
        _verify_matching(study_config, row["players"], row["training"], missing_seat)

    # Checkpoint zero of every GNN variant is the fixed profile, so its row on
    # a deal has to equal the fixed row; a shifted row is a mislabelled axis.
    shifted = tampered()
    shifted[2]["checkpoint_payoffs"][0][0][0][0] += 1.0
    with pytest.raises(ValueError, match="two payoffs"):
        _verify_matching(study_config, row["players"], row["training"], shifted)


def test_provenance_binds_every_package_that_can_change_a_payoff() -> None:
    from gnn_cards.bench.learning_study import _SOURCE_PACKAGES, _sources

    sources = _sources("kuhn")
    for package in _SOURCE_PACKAGES:
        assert any(path.startswith(f"{package}/") for path in sources), package
    # The rule policies and neural features read the hand evaluators.
    assert "eval/evaluators.py" in sources and "agents/trivial.py" in sources
    assert any(path.startswith("games/kuhn/") for path in sources)
    assert not any(path.startswith("games/leduc/") for path in sources)
    assert not any("__pycache__" in path or path.endswith(".md") for path in sources)
