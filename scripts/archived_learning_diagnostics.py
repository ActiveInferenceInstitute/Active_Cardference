"""Summarize recorded Cardference checkpoint payoffs without running any games."""

from __future__ import annotations

import argparse
import io
import json
import math
import tarfile
from hashlib import sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = Path("output/benchmarks/learning-study-cee4b482")
ARCHIVE = EVIDENCE / "learning-study-cee4b482.tar.gz"
VERIFICATION = EVIDENCE / "verification.json"
OUTPUT = Path("output/reports/archived_learning_diagnostics.json")
EXPECTED_AXES = ["training_seed", "training_episodes", "learner", "focal_seat"]


def _seat_delta(candidate: list[float], fixed: list[float], players: int) -> float:
    if len(candidate) != players or len(fixed) != players:
        raise ValueError("Payoff vectors must cover every focal seat")
    return math.fsum(a - b for a, b in zip(candidate, fixed, strict=True)) / players


def summarize_shard(record: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Keep the original seat vectors for ties and average seats for each deal contrast."""
    if record["checkpoint_payoff_axes"] != EXPECTED_AXES:
        raise ValueError("Unexpected checkpoint payoff axes")
    (config,) = record["configurations"]
    settings = record["config"]
    players = config["players"]
    seeds = settings["training_seeds"]
    checkpoints = settings["checkpoints"]
    blocks = config["blocks"]
    if (
        (config["game"], players) != (settings["game"], settings["players"])
        or [run["training_seed"] for run in config["training"]] != seeds
        or not seeds
        or len(set(seeds)) != len(seeds)
        or not checkpoints
        or checkpoints != sorted(set(checkpoints))
        or len(blocks) != settings["deals"]
        or not blocks
        or len({block["deal_key"] for block in blocks}) != len(blocks)
    ):
        raise ValueError("Unexpected training-seed, checkpoint or held-out deal inventory")

    learners = record["learner_order"]
    a_only = learners.index("gnn-learn-a")
    joint = learners.index("gnn-learn-ab")
    a_deltas: list[float] = []
    exact_vectors = 0
    hanabi_seeds: list[dict[str, Any]] = []
    for seed_index, seed in enumerate(seeds):
        joint_deltas = []
        for block in blocks:
            fixed = block["fixed"]
            seed_payoffs = block["checkpoint_payoffs"]
            if len(seed_payoffs) != len(seeds) or len(seed_payoffs[seed_index]) != len(checkpoints):
                raise ValueError("Unexpected checkpoint payoff shape")
            final = seed_payoffs[seed_index][-1]
            if len(final) != len(learners):
                raise ValueError("Unexpected learner payoff shape")
            a_deltas.append(_seat_delta(final[a_only], fixed, players))
            exact_vectors += final[a_only] == fixed
            joint_deltas.append(_seat_delta(final[joint], fixed, players))

        if (config["game"], players) == ("hanabi", 3):
            hanabi_seeds.append(
                {
                    "training_seed": seed,
                    "mean_delta_team_points": math.fsum(joint_deltas) / len(joint_deltas),
                    "negative_deals": sum(delta < 0 for delta in joint_deltas),
                    "zero_deals": joint_deltas.count(0),
                    "positive_deals": sum(delta > 0 for delta in joint_deltas),
                    "deal_deltas_team_points": joint_deltas,
                }
            )

    return {
        "game": config["game"],
        "players": players,
        "training_seeds": len(seeds),
        "heldout_deals": len(blocks),
        "final_training_episodes": checkpoints[-1],
        "a_only_mean_delta": math.fsum(a_deltas) / len(a_deltas),
        "seed_deal_blocks": len(a_deltas),
        "exact_fixed_payoff_vectors": exact_vectors,
    }, hanabi_seeds


def build_receipt(root: Path) -> dict[str, Any]:
    archive_data = (root / ARCHIVE).read_bytes()
    verification_data = (root / VERIFICATION).read_bytes()
    verification = json.loads(verification_data)
    rows = []
    hanabi = None
    with tarfile.open(fileobj=io.BytesIO(archive_data), mode="r:gz") as archive:
        verification_member = archive.extractfile(f"{ARCHIVE.parent.name}/verification.json")
        if verification_member is None or verification_member.read() != verification_data:
            raise ValueError("The embedded and adjacent learning verifications differ")
        shards = sorted(
            member.name for member in archive.getmembers() if member.name.endswith("/blocks.json")
        )
        if len(shards) != verification["verified_shard_count"] or len(set(shards)) != len(shards):
            raise ValueError("The retained learning shard inventory differs from its verification")
        for name in shards:
            stream = archive.extractfile(name)
            if stream is None:
                raise ValueError(f"Missing learning block content for {name}")
            row, seeds = summarize_shard(json.load(stream))
            if name != f"{ARCHIVE.parent.name}/{row['game']}-{row['players']}/blocks.json":
                raise ValueError(f"Unexpected learning configuration for {name}")
            rows.append(row)
            if seeds:
                hanabi = {"deals_per_seed": row["heldout_deals"], "seeds": seeds}

    block_counts = {row["seed_deal_blocks"] for row in rows}
    checkpoints = {row["final_training_episodes"] for row in rows}
    if len(block_counts) != 1 or len(checkpoints) != 1 or hanabi is None:
        raise ValueError("Unexpected cross-configuration learning design")

    return {
        "schema": "aii.cardference.archived-learning-diagnostics.v1",
        "command": "python scripts/archived_learning_diagnostics.py",
        "inputs": {
            path.as_posix(): sha256(content).hexdigest()
            for path, content in ((ARCHIVE, archive_data), (VERIFICATION, verification_data))
        },
        "learning_source_commit": verification["source_commit"],
        "method": {
            "checkpoint": checkpoints.pop(),
            "estimand": "candidate minus fixed GNN, equally averaged over focal seats in a deal",
            "ties": "equality of all recorded seat payoffs within each training seed and deal",
            "scope": "descriptive contrasts on recorded policies and held-out deals",
        },
        "a_only": {
            "zero_mean_configurations": sum(row["a_only_mean_delta"] == 0 for row in rows),
            "exact_fixed_payoff_configurations": sum(
                row["seed_deal_blocks"] == row["exact_fixed_payoff_vectors"] for row in rows
            ),
            "seed_deal_blocks_per_configuration": block_counts.pop(),
            "configurations": rows,
        },
        "hanabi_three_seat": hanabi,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Require the stored receipt to match.")
    args = parser.parse_args()
    payload = json.dumps(build_receipt(ROOT), indent=2, allow_nan=False) + "\n"
    output = ROOT / OUTPUT
    if args.check:
        if output.read_text(encoding="utf-8") != payload:
            parser.exit(1, f"Archived learning receipt differs: {OUTPUT}\n")
    else:
        output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
