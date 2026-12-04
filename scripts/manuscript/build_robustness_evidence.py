"""Verify and combine the held-out robustness shards for readers and the dashboard."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.bench.report import canonical_json, sha256_digest
from gnn_cards.bench.robustness import (
    FIXED_POLICIES,
    PEER_POLICIES,
    RATED_GAMES,
    RAW_SCHEMA_VERSION,
    SCHEMA_VERSION,
    RobustnessConfig,
    _candidates,
    _focal_rows,
    _rating_pool,
    _roster_sensitivity,
    _rosters,
    _write_receipt,
    load_checkpoints,
)
from gnn_cards.bench.tournament import DEFAULT_POLICIES
from gnn_cards.core.rng import SeedTree
from gnn_cards.games import read_game_declaration

PACKAGE = Path(__file__).resolve().parents[2] / "src/gnn_cards"
EVIDENCE_SCHEMA = "cardference-strategy-robustness-v1"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _read(path: Path) -> tuple[dict[str, Any], str]:
    _require(path.is_file() and not path.is_symlink(), f"Missing regular receipt {path}")
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _configurations() -> list[tuple[str, int]]:
    return [(game, seats) for game in sorted(DECISION_GAMES)
            for seats in range(read_game_declaration(game).player_bounds[0],
                               read_game_declaration(game).player_bounds[1] + 1)]


def _check_model(model: dict[str, Any], game: str, players: int) -> None:
    policy = model["policy"]
    learned = model["trainable_parameters"]
    fixed = model["fixed_tensor_cells"]
    _require(model["game"] == game and model["players"] == players
             and model["runtime_trainable_parameters"] == 0
             and all(type(value) is int and value >= 0 for value in (learned, fixed))
             and learned + fixed == sum(item["elements"] for item in model["parameters"])
             and ((learned > 0) == (policy == "neural-rl"))
             and ((fixed > 0) == (policy == "gnn")),
             f"Invalid frozen model inventory for {game}/{players}/{policy}")
    for item in model["parameters"]:
        _require(math.prod(item["shape"]) == item["elements"],
                 f"Invalid parameter shape for {game}/{players}/{policy}")


def _check_blocks(
    blocks: list[dict[str, Any]], deals: int, episodes: int, root: SeedTree,
    prefix: tuple[str | int, ...],
) -> None:
    _require([block["block"] for block in blocks] == list(range(deals))
             and all(block["engine_episodes"] == episodes and block["deal_key"] == int(
                 root.child(*prefix, block["block"]).generator("deal-key").integers(1 << 31),
             ) for block in blocks),
             "Invalid held-out block order, keys or engine-episode counts")


def _shard(
    directory: Path, checkpoints_dir: Path, game: str, players: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row, _ = _read(directory / "summary.json")
    raw, raw_hash = _read(directory / "blocks.json")
    config = RobustnessConfig(**row["config"])
    _require(
        row["schema_version"] == SCHEMA_VERSION and row["status"] == "ran"
        and raw["schema_version"] == RAW_SCHEMA_VERSION and row["game"] == raw["game"] == game
        and config.players == players and config.deals >= 128
        and raw["config"] == row["config"] and row["root_seed"] == config.root_seed
        and sha256_digest(raw) == row["ordered_blocks_sha256"],
        f"Invalid exact shard or raw digest for {game}/{players}",
    )
    checkpoints = load_checkpoints(checkpoints_dir, game)
    training = [checkpoint.provenance() for checkpoint in checkpoints]
    provenance = row["provenance"]
    _require(len(checkpoints) >= 4 and config.root_seed not in {
        checkpoint.training_seed for checkpoint in checkpoints
    } and training == raw["training_checkpoints"] == provenance["training_checkpoints"],
        f"Checkpoint identity or held-out namespace changed for {game}/{players}")
    for relative, expected in provenance["source_sha256"].items():
        path = PACKAGE / relative
        _require(path.resolve().is_relative_to(PACKAGE)
                 and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                 f"Benchmark input changed after evaluation: {relative}")
    _require(provenance["game_declaration_sha256"] == read_game_declaration(game).digest,
             f"Game declaration changed: {game}")

    focal, = raw["focal"]
    rosters = _rosters(players)
    candidates = _candidates(checkpoints)
    lineups = {
        tuple(candidate if seat == focal_seat else peers[(seat - focal_seat) % players - 1]
              for seat in range(players))
        for _, peers in rosters for candidate in candidates for focal_seat in range(players)
    }
    _require(focal["players"] == players and focal["rosters"] == [name for name, _ in rosters]
             and focal["peers"] == [list(peers) for _, peers in rosters]
             and focal["candidate_order"] == list(candidates),
             f"Incomplete roster, checkpoint or seat cross for {game}/{players}")
    root = SeedTree(config.root_seed)
    _check_blocks(focal["blocks"], config.deals, len(lineups), root,
                  ("robustness-heldout-focal-v1", game, players))
    focal_rows = _focal_rows(config, players, checkpoints, focal["blocks"])
    _require(canonical_json(focal_rows) == canonical_json(row["focal"])
             and canonical_json(_roster_sensitivity(focal_rows))
             == canonical_json(row["roster_sensitivity"])
             and focal["engine_episodes"] == config.deals * len(lineups)
             == row["summary"]["focal_episodes"]
             and row["summary"]["training_runs"] == len(checkpoints)
             and row["summary"]["training_episodes_per_run"] == checkpoints[0].training_episodes,
             f"Focal analysis disagrees with the ordered blocks for {game}/{players}")

    models = row["models"]
    _require([model["policy"] for model in models] == list(DEFAULT_POLICIES),
             f"Incomplete policy inventory for {game}/{players}")
    for model in models:
        _check_model(model, game, players)
    _require(models[-1]["provenance"]["checkpoints"] == training,
             f"Neural model inventory lost its checkpoint identities for {game}/{players}")

    rated = players == 2 and game in RATED_GAMES
    if rated:
        raw_rating = raw["ratings"]
        seeds = [checkpoint.training_seed for checkpoint in checkpoints]
        _require(raw_rating["seed_order"] == seeds
                 and raw_rating["pairs_order"] == [
                     list(pair) for pair in combinations(DEFAULT_POLICIES, 2)
                 ], f"Invalid rating panel order for {game}")
        unique_legs = len(FIXED_POLICIES) * (len(FIXED_POLICIES) - 1 + 2 * len(checkpoints))
        _check_blocks(raw_rating["blocks"], config.deals, unique_legs, root,
                      ("robustness-heldout-rating-v1", game))
        fixed_pairs = [index for index, pair in enumerate(raw_rating["pairs_order"])
                       if "neural-rl" not in pair]
        for block in raw_rating["blocks"]:
            payoffs = np.asarray(block["payoffs_a"], dtype=np.float64)
            scores = np.asarray(block["scores_a"], dtype=np.float64)
            _require(payoffs.shape == scores.shape == (len(checkpoints), 10, 2)
                     and bool(np.isfinite(payoffs).all())
                     and bool(np.array_equal(scores, np.where(
                         np.abs(2 * payoffs) <= 1e-9, .5, payoffs > 0,
                     ))) and bool((payoffs[:, fixed_pairs] == payoffs[0, fixed_pairs]).all()),
                     f"Invalid payoff, score or fixed-pair reuse in {game}")
        rating = _rating_pool(config, checkpoints, raw_rating["blocks"])
        _require(canonical_json(rating) == canonical_json(row["ratings"]),
                 f"Rating analysis disagrees with the ordered blocks for {game}")
    else:
        _require(raw["ratings"] is None and row["ratings"] is None,
                 f"Unexpected rating for {game}/{players}")
    commands = list(row["command"])
    for flag, value in (("--checkpoints", "CHECKPOINTS"), ("--out", "SHARD/summary.json"),
                        ("--raw-out", "SHARD/blocks.json")):
        commands[commands.index(flag) + 1] = value
    return row, {
        "game": game, "players": players, "command": commands,
        "ordered_blocks_sha256": row["ordered_blocks_sha256"], "raw_file_sha256": raw_hash,
        **provenance,
    }


def _reverses(values: Sequence[float]) -> bool:
    return min(values) < 0 < max(values)


def build_evidence(runs_dir: Path, checkpoints_dir: Path) -> dict[str, Any]:
    configurations = _configurations()
    expected = {f"{game}-{players}" for game, players in configurations}
    _require({path.name for path in runs_dir.iterdir()} == expected,
             "The evaluated configurations must cover exactly the decision-game catalog")
    results = [_shard(runs_dir / f"{game}-{players}", checkpoints_dir, game, players)
               for game, players in configurations]
    rows = [row for row, _ in results]
    root, = {row["root_seed"] for row in rows}
    bit_generator, = {row["bit_generator"] for row in rows}
    deals, = {row["config"]["deals"] for row in rows}
    confidence, = {row["config"]["confidence"] for row in rows}
    train_seeds, = {row["summary"]["training_runs"] for row in rows}
    train_episodes, = {row["summary"]["training_episodes_per_run"] for row in rows}
    focal = [item for row in rows for item in row["focal"]]
    sensitivity = [item for row in rows for item in row["roster_sensitivity"]]
    ratings = [row["ratings"] for row in rows if row["ratings"] is not None]
    models = [item for row in rows for item in row["models"]]
    weights, = {model["trainable_parameters"] for model in models if model["policy"] == "neural-rl"}
    gnn_by_scope: dict[tuple[str, int], list[float]] = defaultdict(list)
    for item in focal:
        gnn = next(policy for policy in item["policies"] if policy["policy"] == "gnn")
        gnn_by_scope[item["game"], item["players"]].append(gnn["contrast"]["estimate"])

    def seed_reversal(record: dict[str, Any]) -> bool:
        return _reverses([seed["contrast"]["estimate"] for seed in record["seeds"]])

    focal_episodes = sum(row["summary"]["focal_episodes"] for row in rows)
    rating_episodes = sum(rating["episodes"] for rating in ratings)
    holdem_neural = {
        item["roster"]: next(policy["contrast"]["estimate"] for policy in item["policies"]
                             if policy["policy"] == "neural-rl")
        for item in focal if (item["game"], item["players"]) == ("holdem", 2)
    }
    return {
        "schema_version": EVIDENCE_SCHEMA, "status": "ran",
        "generated_by": "python scripts/manuscript/build_robustness_evidence.py",
        "command": ["python", "scripts/manuscript/build_robustness_evidence.py",
                    "--runs-dir", "RUNS", "--checkpoints", "CHECKPOINTS",
                    "--out", "src/gnn_cards/validation/golden/strategy_robustness.json"],
        "root_seed": root, "bit_generator": bit_generator, "confidence": confidence,
        "config": {"deals": deals, "confidence": confidence, "peer_policies": list(PEER_POLICIES),
                   "training_seeds": train_seeds, "training_episodes_per_game": train_episodes},
        "summary": {
            "training_seeds": train_seeds, "training_episodes_per_game": train_episodes,
            "evaluation_deals": deals, "focal_configurations": len(configurations),
            "focal_cells": len(focal), "focal_deal_blocks": len(configurations) * deals,
            "peer_profiles": len(PEER_POLICIES), "focal_episodes": focal_episodes,
            "focal_appearances": sum(row["episodes"] for row in focal),
            "rating_games": len(ratings), "rating_deal_blocks": len(ratings) * deals,
            "rating_episodes": rating_episodes, "total_episodes": focal_episodes + rating_episodes,
            "neural_trainable_parameters": weights,
            "holdem_neural_vs_rules": holdem_neural,
            "gnn_roster_sign_reversals": sum(_reverses(items) for items in gnn_by_scope.values()),
            "neural_rule_seed_sign_reversals": sum(seed_reversal(next(
                policy for policy in item["policies"] if policy["policy"] == "neural-rl"
            )) for item in focal),
            "neural_gnn_seed_sign_reversals": sum(seed_reversal(item["neural_vs_gnn"])
                                                 for item in focal),
        },
        "checks": {"acceptance": [{"rule": rule, "passed": True} for rule in (
            "Complete decision catalog and declared peer profiles evaluated",
            "Training checkpoint bytes and held-out namespaces verified",
            "Ordered raw payoff blocks and analysis reproducible across all configurations",
            "Rating credit, pair order and trained parameter inventories verified",
        )]},
        "provenance": [proof for _, proof in results],
        "focal": focal, "ratings": ratings, "models": models, "roster_sensitivity": sensitivity,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    _write_receipt(args.out, build_evidence(args.runs_dir, args.checkpoints))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
