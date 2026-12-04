"""Reduce a fixed tournament smoke run to reproducible coverage evidence."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import Any

from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.tournament import DEFAULT_POLICIES
from gnn_cards.games import available_games, read_game_declaration

OUT = "src/gnn_cards/validation/golden/strategy_tournament_smoke.json"


def summarize_tournament(record: dict[str, Any]) -> dict[str, Any]:
    """Retain the exercised configurations and deterministic payoff fingerprints."""
    if record["schema"] != 1:
        raise ValueError("Unsupported tournament receipt schema")
    games: list[dict[str, Any]] = []
    automatic: dict[str, Any] | None = None
    settings: set[tuple[str, int]] = set()
    command = list(record["command"])
    all_sizes = "--all-seat-counts" in command
    expected: set[tuple[str, int]] = set()
    for name in available_games():
        if name == "war":
            continue
        declaration = read_game_declaration(name)
        minimum, maximum = declaration.player_bounds
        counts = range(minimum, maximum + 1) if all_sizes else (declaration.n_players,)
        expected.update((name, count) for count in counts)
    for row in record["games"]:
        if row["status"] == "automatic":
            if (
                row["game"] != "war" or automatic is not None
                or row["game_declaration_sha256"] != read_game_declaration("war").digest
            ):
                raise ValueError("Unexpected automatic baseline")
            automatic = {key: row[key] for key in (
                "game", "game_declaration_sha256", "episodes", "protocol", "outcomes_sha256",
            )}
            continue
        if row["status"] != "ran":
            raise ValueError("The validation receipt requires a complete tournament")
        config = row["config"]
        name = config["game"]
        players = config["players"]
        policies = config["policies"]
        spec = read_game_declaration(name)
        if (
            (name, players) in settings or (name, players) not in expected
            or spec.digest != row["game_declaration_sha256"]
            or policies != list(DEFAULT_POLICIES) or config["reference"] != "rule-informed"
            or config["opponents"] != ["rule-stochastic"] * (players - 1)
        ):
            raise ValueError(f"Unexpected tournament validation configuration for {name}")
        settings.add((name, players))
        blocks = row["blocks"]
        digest = sha256_digest(blocks)
        if (
            len(blocks) != config["deals"] or digest != row["paired_payoffs_sha256"]
            or row["episodes"] != config["deals"] * players * len(policies)
        ):
            raise ValueError(f"Payoff blocks or episode counts differ for {name}")
        summaries = row["summaries"]
        if [summary["policy"] for summary in summaries] != policies:
            raise ValueError(f"Payoff summary policy order differs for {name}")
        for index, block in enumerate(blocks):
            payoffs = block["focal_payoffs"]
            if index != block["block"] or set(payoffs) != set(policies) or any(
                len(values) != players or not all(isfinite(value) for value in values)
                for values in payoffs.values()
            ):
                raise ValueError(f"Malformed payoff block for {name}")
        games.append({
            "game": name,
            "players": players,
            "deck": row["deck"],
            "rules_sha256": spec.digest,
            "blocks": len(blocks),
            "episodes": row["episodes"],
            "outcome_units": row["outcome_units"],
            "reference": config["reference"],
            "opponents": config["opponents"],
            "confidence": config["confidence"],
            "resamples": config["resamples"],
            "summaries": summaries,
            "policy_provenance": row["policy_provenance"],
            "paired_payoffs_sha256": digest,
        })
    if automatic is None or settings != expected:
        raise ValueError("Missing a declared tournament configuration or the automatic baseline")
    if any(game["blocks"] != automatic["episodes"] for game in games):
        raise ValueError("Decision game blocks differ from the automatic baseline schedule")
    command[command.index("--out") + 1] = "/tmp/cardference_tournament.json"
    return {
        "schema_version": "cardference-strategy-tournament-smoke-v1",
        "generated_by": (
            f"uv run python scripts/manuscript/build_tournament_validation.py "
            f"--in /tmp/cardference_tournament.json --out {OUT}"
        ),
        "tournament_command": command,
        "root_seed": record["rng"]["root_seed"],
        "bit_generator": record["rng"]["bit_generator"],
        "rng": record["rng"],
        "scope": "Fixed integration check of policy construction, legal play and reporting.",
        "policies": list(DEFAULT_POLICIES),
        "games": games,
        "automatic": automatic,
        "summary": {
            "decision_games": len({game["game"] for game in games}),
            "configurations": len(games),
            "policy_families": len(DEFAULT_POLICIES),
            "episodes": sum(game["episodes"] for game in games),
            "automatic_episodes": automatic["episodes"],
        },
        "checks": {"acceptance": [
            {"rule": "Registered games and automatic baseline represented", "passed": True},
            {"rule": "Engine episode counts and payoff block digests match", "passed": True},
            {"rule": "All seat-rotated payoff rows are finite", "passed": True},
        ]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in", dest="source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args()
    summary = summarize_tournament(json.loads(options.source.read_text(encoding="utf-8")))
    options.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
