"""Verify every learning shard and derive manuscript evidence from ordered payoffs."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.bench.learning_study import (
    BOOTSTRAP_DOMAIN,
    DEFAULT_CHECKPOINTS,
    DEFAULT_ROOT_SEED,
    DEFAULT_TRAINING_SEEDS,
    FIXED,
    GNN_MODES,
    LEARNERS,
    NEURAL,
    LearningStudyConfig,
    _curves,
    _distance,
    _inventory,
    _sources,
    _validate_imports,
    _verify_fit,
    _verify_matching,
    combine_shards,
)
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.robustness import crossed_interval
from gnn_cards.bench.stats import paired_bootstrap_ci
from gnn_cards.bench.study import _write_receipt
from gnn_cards.core.rng import SeedTree

POLICIES = (*GNN_MODES, "neural-rl")


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def _verify_checkpoints(
    config: LearningStudyConfig, players: int, trained: tuple[dict[str, Any], ...],
    blocks: list[dict[str, Any]],
) -> None:
    _validate_imports(config, players, trained)
    for run in trained:
        if ([row["episode"] for row in run["episodes"]] != list(range(config.checkpoints[-1]))
                or any(row["seat"] != row["episode"] % players for row in run["episodes"])
                or [row["training_episodes"] for row in run["checkpoints"]]
                != list(config.checkpoints)):
            raise ValueError("The training trace differs from the declared budget or seat schedule")
        initial = run["checkpoints"][0]["policies"]
        for checkpoint in run["checkpoints"]:
            for policy, record in checkpoint["policies"].items():
                payload = record["snapshot"]
                base = initial[policy]["snapshot"]
                if record["checkpoint_sha256"] != sha256_digest(payload):
                    raise ValueError(f"Checkpoint identity differs for {policy}")
                if policy == "neural-rl":
                    distances = {
                        "weight_l1_change": _distance([payload["weights"]], [base["weights"]]),
                    }
                else:
                    distances = {
                        f"{family.lower()}_l1_change": _distance(payload[family], base[family])
                        for family in ("A", "B")
                    }
                    if payload["episodes"] != checkpoint["training_episodes"]:
                        raise ValueError(f"Checkpoint episode count differs for {policy}")
                if any(record[key] != value for key, value in distances.items()):
                    raise ValueError(f"Reported parameter movement differs for {policy}")
    for block in blocks:
        checks = block["freeze_checks"]
        identities = {(check["family"], check["inference_sha256"]) for check in checks}
        if (len(identities) != len(checks) or block["engine_episodes"] != players * len(checks)
                or any(check["before"] != check["after"] for check in checks)):
            raise ValueError("Held-out freeze evidence or distinct episode count differs")


def _verify_curves(
    receipt: dict[str, Any], raw: dict[str, Any],
    configs: dict[tuple[str, int], LearningStudyConfig],
) -> None:
    for curve, row in zip(receipt["curves"], raw["configurations"], strict=True):
        identity = (row["game"], row["players"])
        config = configs[identity]
        trained = tuple(row["training"])
        blocks = row["blocks"]
        if (tuple(run["training_seed"] for run in trained) != config.training_seeds
                or [block["block"] for block in blocks] != list(range(config.deals))):
            raise ValueError(f"Unexpected training seeds or deal sequence for {identity}")
        _verify_checkpoints(config, row["players"], trained, blocks)
        _verify_fit(config, row["players"], trained, blocks)
        _verify_matching(config, row["players"], trained, blocks)
        if _curves(config, row["players"], trained, blocks) != curve["points"]:
            raise ValueError(f"Curves differ from the ordered evidence for {identity}")
        model_rows = [model for model in receipt["models"]
                      if (model["game"], model["players"]) == identity]
        if _inventory(config, row["players"]) != model_rows:
            raise ValueError(f"Inventory differs from the current profiles for {identity}")
        _add_neural_contrasts(curve, blocks, config, row["players"])


def _add_neural_contrasts(
    curve: dict[str, Any], blocks: list[dict[str, Any]], config: LearningStudyConfig, players: int,
) -> None:
    fixed = np.asarray([block["fixed"] for block in blocks], dtype=np.float64).mean(axis=-1)
    candidates = np.asarray(
        [block["checkpoint_payoffs"] for block in blocks], dtype=np.float64,
    ).mean(axis=-1).swapaxes(0, 1)
    bootstrap = SeedTree(config.root_seed).child(BOOTSTRAP_DOMAIN, config.game, players)
    options = {"resamples": config.resamples, "confidence": config.confidence}
    for point in curve["points"]:
        policy = point["policy"]
        budget = point["training_episodes"]
        index = config.checkpoints.index(budget)
        peer = candidates[:, :, index, LEARNERS.index(NEURAL)]
        values = fixed if policy == FIXED else candidates[:, :, index, LEARNERS.index(policy)]
        paired = values - peer
        point["vs_neural"] = asdict(crossed_interval(
            paired, rng=bootstrap.generator(policy, budget, "vs-neural"), **options,
        ))
        for seed_index, replicate in enumerate(point["replicates"]):
            seed = replicate["training_seed"]
            replicate["vs_neural"] = asdict(paired_bootstrap_ci(
                paired[seed_index].tolist(),
                rng=bootstrap.generator(policy, budget, seed, "vs-neural"), **options,
            ))


def _directional_summary(
    receipt: dict[str, Any], metric: str, policies: tuple[str, ...],
) -> dict[str, Any]:
    results = {}
    final = receipt["config"]["checkpoints"][-1]
    for policy in policies:
        estimates = [
            point[metric] for curve in receipt["curves"] for point in curve["points"]
            if point["policy"] == policy and point["training_episodes"] == final
        ]
        results[policy] = {
            "positive": sum(row["estimate"] > 0 for row in estimates),
            "zero": sum(row["estimate"] == 0 for row in estimates),
            "negative": sum(row["estimate"] < 0 for row in estimates),
            "interval_above_zero": sum(row["low"] > 0 for row in estimates),
            "interval_below_zero": sum(row["high"] < 0 for row in estimates),
            "interval_includes_zero": sum(row["low"] <= 0 <= row["high"] for row in estimates),
        }
    return results


def build(runs: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    base_configs = [LearningStudyConfig(game=game) for game in sorted(DECISION_GAMES)]
    configs = {
        (cfg.game, players): LearningStudyConfig(game=cfg.game, players=players)
        for cfg in base_configs for players in cfg.player_counts()
    }
    shards = [(_read(runs / f"{game}-{players}/summary.json"),
               _read(runs / f"{game}-{players}/blocks.json"))
              for game, players in configs]
    receipt, raw = combine_shards(shards)
    cfg = receipt["config"]
    expected = {
        "training_seeds": list(DEFAULT_TRAINING_SEEDS), "checkpoints": list(DEFAULT_CHECKPOINTS),
        "deals": 32, "root_seed": DEFAULT_ROOT_SEED, "resamples": 1000, "confidence": 0.95,
    }
    if any(cfg[key] != value for key, value in expected.items()):
        raise ValueError("The inputs differ from the prespecified study design")
    if receipt["provenance"]["engine_sources"] != {game: _sources(game) for game in DECISION_GAMES}:
        raise ValueError("The current study engine differs from the measured sources")
    _verify_curves(receipt, raw, configs)
    receipt["generated_by"] = (
        "python scripts/manuscript/build_gnn_learning_evidence.py --runs-dir runs "
        "--out runs/gnn_learning_study.json --raw-out runs/all-blocks.json"
    )
    summary = receipt["summary"]
    summary["max_training_episodes_per_replicate"] = DEFAULT_CHECKPOINTS[-1]
    summary["final_checkpoint_vs_fixed"] = _directional_summary(receipt, "vs_fixed", POLICIES)
    summary["final_checkpoint_vs_neural"] = _directional_summary(
        receipt, "vs_neural", (FIXED, *GNN_MODES),
    )
    hanabi = next(curve for curve in receipt["curves"]
                  if (curve["game"], curve["players"]) == ("hanabi", 3))
    summary["hanabi_3_final_vs_fixed"] = {
        point["policy"]: point["vs_fixed"] for point in hanabi["points"]
        if point["training_episodes"] == DEFAULT_CHECKPOINTS[-1]
    }
    joint = [row for row in receipt["models"] if row["policy"] == "gnn-learn-ab"]
    summary["joint_gnn_learnable_cells"] = {
        "min": min(row["learnable_tensor_cells"] for row in joint),
        "max": max(row["learnable_tensor_cells"] for row in joint),
    }
    summary["joint_gnn_learnable_dof"] = {
        "min": min(row["learnable_degrees_of_freedom"] for row in joint),
        "max": max(row["learnable_degrees_of_freedom"] for row in joint),
    }
    present = [(curve["game"], curve["players"]) for curve in receipt["curves"]]
    complete = sorted(present) == sorted(configs) and len(set(present)) == len(present)
    if not complete:
        raise ValueError("A declared decision game or supported seat count is missing")
    # The second rule is the work of _verify_curves above, which raises when a
    # recomputed curve or inventory differs; reaching this line is the evidence.
    receipt["checks"]["acceptance"].extend([
        {"rule": "every declared decision game and supported seat count is present",
         "passed": complete},
        {"rule": "plotted intervals and exact cell counts recompute from the ordered evidence",
         "passed": True},
    ])
    return receipt, raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw-out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve() == args.raw_out.resolve():
        parser.error("compact and raw receipts require distinct paths")
    receipt, raw = build(args.runs_dir)
    _write_receipt(args.out, receipt)
    _write_receipt(args.raw_out, raw)
    print(json.dumps(receipt["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
