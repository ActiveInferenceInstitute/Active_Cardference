"""Train the packaged masked MLPs on reproducible rule-engine episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from gnn_cards.agents.neural import FEATURE_VERSION, HIDDEN, NeuralPolicyAgent, initial_weights
from gnn_cards.agents.rules.decision import DECISION_GAMES, RuleInformedAgent
from gnn_cards.api import Agent
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import load_game, read_game_declaration

TRAINING_ROOT = 202611080910
DEFAULT_EPISODES = 48


def _source_hashes(game: str) -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    selected = [
        package / "agents/neural.py",
        package / "agents/rules/decision.py",
        package / "bench/train_neural.py",
        package / "engine/orchestrator.py",
        package / "core/rng.py",
        package / "agents/rules/blackjack_basic.py",
        *sorted((package / "games" / game).glob("*.py")),
        package / "games" / game / "game.yaml",
    ]
    return {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in selected}


def train_game(game: str, episodes: int, seeds: SeedTree) -> dict[str, Any]:
    """Rotate supported seat counts and focal seats with one frozen peer policy."""
    declaration = read_game_declaration(game)
    low, high = declaration.player_bounds
    counts = tuple(range(low, high + 1))
    if episodes < sum(counts):
        raise ValueError(f"{game} requires at least {sum(counts)} training episodes")
    assignments = [(players, seat) for players in counts for seat in range(players)]
    loaded = {players: load_game(game, players=players) for players in counts}
    tree = seeds.child("neural-training-v1", game)
    learner = NeuralPolicyAgent(training_weights=initial_weights(tree.generator("weights")))
    for episode in range(episodes):
        players, focal = assignments[episode % len(assignments)]
        agents = cast(Sequence[Agent], [
            learner if seat == focal else RuleInformedAgent(temperature=0.22)
            for seat in range(players)
        ])
        engine = Orchestrator(
            loaded[players], agents, tree.child("episode", episode),
            record_log=False, record_seed=False, stream_events=False, perfect_recall=False,
        )
        engine.play_episode(episode)
    if not learner.updates:
        raise ValueError(f"{game} received no neural training updates")
    return {
        "episodes": episodes,
        "seat_counts": list(counts),
        "updates": learner.updates,
        "sources": _source_hashes(game),
        "weights": learner.weights.tolist(),
    }


def training_record(episodes: int, seed: int) -> dict[str, Any]:
    """Return a checkpoint and source receipt for every decision game."""
    tree = SeedTree(seed)
    return {
        "schema": 1,
        "feature_version": FEATURE_VERSION,
        "hidden_units": HIDDEN,
        "root_seed": seed,
        "seed_manifest": tree.manifest(),
        "opponents": "rule-stochastic with temperature 0.22",
        "objective": "clipped normalized payoff plus observed progress in Hanabi and Klondike",
        "algorithm": "episodic REINFORCE with mean decision gradient and running baseline",
        "command": f"python -m gnn_cards.bench.train_neural --episodes {episodes} --seed {seed}",
        "games": {game: train_game(game, episodes, tree) for game in DECISION_GAMES},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--seed", type=int, default=TRAINING_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args(argv)
    record = training_record(options.episodes, options.seed)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    options.out.write_text(payload, encoding="utf-8")
    for game, item in record["games"].items():
        print(f"{game}: {item['updates']}/{item['episodes']} nonzero training updates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
