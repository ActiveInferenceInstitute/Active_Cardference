"""Matched policy performance and optional duplicate head-to-head ratings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypedDict

from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.bench.ratings import ELO_CENTER, RATING_RIDGE, summarize_ratings
from gnn_cards.bench.report import environment_manifest, sha256_digest
from gnn_cards.bench.stats import paired_bootstrap_ci
from gnn_cards.bench.tournament import (
    DEFAULT_POLICIES,
    TournamentConfig,
    _names,
    _policy,
    run_tournament,
)
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import available_games, load_game, read_game_declaration

SCHEMA_VERSION = "cardference-policy-study-v1"
RATED_GAMES = frozenset({"draw5", "holdem", "kuhn", "leduc", "uno"})
_H2H_DOMAIN = "performance-study-head-to-head-v1"
_H2H_BOOTSTRAP = "performance-study-rating-bootstrap-v1"
_FOCAL_PAIRWISE_BOOTSTRAP = "performance-study-focal-pairwise-bootstrap-v1"


@dataclass(frozen=True, slots=True)
class StudyConfig:
    """Configuration shared by the independent focal and head-to-head arms."""

    games: tuple[str, ...] = ("all",)
    policies: tuple[str, ...] = DEFAULT_POLICIES
    reference: str = "rule-informed"
    peer: str = "rule-stochastic"
    focal_deals: int = 64
    h2h_deals: int = 0
    root_seed: int = 7
    resamples: int = 1000
    rating_resamples: int = 500
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if not self.games or len(set(self.games)) != len(self.games):
            raise ValueError("select each game at most once")
        if self.games != ("all",) and (unknown := set(self.games).difference(DECISION_GAMES)):
            raise ValueError(f"games without a decision study: {sorted(unknown)}")
        if not 0 <= self.root_seed < (1 << 256):
            raise ValueError("root seed must be a non-negative integer of at most 256 bits")
        if self.h2h_deals < 0 or self.h2h_deals == 1:
            raise ValueError("use zero or at least two head-to-head deals")
        if self.rating_resamples < 1:
            raise ValueError("rating resamples must be positive")

    def focal_configs(self) -> list[TournamentConfig]:
        """Preflight every selected configuration before starting any episodes."""
        games = self.games
        if games == ("all",):
            games = tuple(game for game in available_games() if game in DECISION_GAMES)
        configs = []
        for game in games:
            minimum, maximum = read_game_declaration(game).player_bounds
            for players in range(minimum, maximum + 1):
                configs.append(TournamentConfig(
                    game, players, self.policies, (self.peer,) * (players - 1),
                    self.reference, self.focal_deals, self.root_seed, self.resamples,
                    self.confidence,
                ))
        return configs


class HeadToHeadBlock(TypedDict):
    block: int
    deal_key: int
    payoffs_a: list[list[float]]
    scores_a: list[list[float]]


def _head_to_head_block(job: tuple[str, tuple[str, ...], int, int]) -> HeadToHeadBlock:
    game, policies, root_seed, block = job
    spec = load_game(game, players=2)
    seeds = SeedTree(root_seed).child(_H2H_DOMAIN, game, block)
    deal = int(seeds.generator("deal-key").integers(1 << 31))
    payoffs, scores = [], []
    for a, b in combinations(policies, 2):
        pair_payoffs, pair_scores = [], []
        for seat_a, lineup in enumerate(((a, b), (b, a))):
            agents = [_policy(name, game, seat, 2) for seat, name in enumerate(lineup)]
            engine = Orchestrator(
                spec, agents, seeds, record_log=False, record_seed=False, perfect_recall=False,
            )
            result = engine.play_episode(deal)
            payoff_a = float(result.payoffs[seat_a])
            payoff_b = float(result.payoffs[1 - seat_a])
            if not (
                math.isfinite(payoff_a)
                and math.isfinite(payoff_b)
                and math.isclose(payoff_a, -payoff_b, rel_tol=0.0, abs_tol=1e-9)
            ):
                raise ValueError(f"{game} violated the finite zero-sum rating contract")
            pair_payoffs.append(payoff_a)
            if math.isclose(payoff_a, payoff_b, rel_tol=0.0, abs_tol=1e-9):
                pair_scores.append(0.5)
            else:
                pair_scores.append(float(payoff_a > payoff_b))
        payoffs.append(pair_payoffs)
        scores.append(pair_scores)
    return {"block": block, "deal_key": deal, "payoffs_a": payoffs, "scores_a": scores}


def _head_to_head(
    config: StudyConfig, focal: dict[str, Any], workers: int,
) -> dict[str, Any]:
    game = str(focal["config"]["game"])
    jobs = [
        (game, config.policies, config.root_seed, block) for block in range(config.h2h_deals)
    ]
    if workers == 1:
        blocks = list(map(_head_to_head_block, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            blocks = list(pool.map(_head_to_head_block, jobs))
    rng = SeedTree(config.root_seed).generator(_H2H_BOOTSTRAP, game)
    ratings, pairs = summarize_ratings(
        config.policies,
        [row["scores_a"] for row in blocks],
        [row["payoffs_a"] for row in blocks],
        rng=rng,
        resamples=config.rating_resamples,
        confidence=config.confidence,
    )
    return {
        "game": game,
        "players": 2,
        "outcome_units": focal["outcome_units"],
        "game_declaration_sha256": focal["game_declaration_sha256"],
        "source_sha256": focal["source_sha256"],
        "policy_provenance": {
            name: metadata for name, metadata in focal["policy_provenance"].items()
            if name in config.policies
        },
        "episodes": 2 * len(blocks) * len(pairs),
        "deals": len(blocks),
        "block_layout": "payoffs_a and scores_a index [pair in pairs order, seat of policy_a]",
        "resampling_unit": "one complete game deal with all unordered pairs and both seat swaps",
        "rating_model": {
            "method": "ridge Bradley-Terry on fractional match scores",
            "draw_score": 0.5,
            "ridge": RATING_RIDGE,
            "center": ELO_CENTER,
            "confidence": config.confidence,
            "resamples": config.rating_resamples,
            "interval": "pointwise percentile deal-block bootstrap",
        },
        "pairs": pairs,
        "ratings": ratings,
        "paired_outcomes_sha256": sha256_digest(blocks),
        "blocks": blocks,
    }


def _all_focal_pairs(config: TournamentConfig, focal: dict[str, Any]) -> list[dict[str, Any]]:
    seeds = SeedTree(config.root_seed).child(_FOCAL_PAIRWISE_BOOTSTRAP, config.game, config.players)
    pairs = []
    for a, b in combinations(config.policies, 2):
        differences = []
        for block in focal["blocks"]:
            payoffs = block["focal_payoffs"]
            seat_differences = (x - y for x, y in zip(payoffs[a], payoffs[b], strict=True))
            differences.append(math.fsum(seat_differences) / config.players)
        pairs.append({
            "policy_a": a,
            "policy_b": b,
            "a_minus_b": asdict(paired_bootstrap_ci(
                differences,
                rng=seeds.generator(a, b),
                resamples=config.resamples,
                confidence=config.confidence,
            )),
        })
    return pairs


def _rating_scope(game: str, players: int) -> str:
    if game in RATED_GAMES and players == 2:
        return "eligible two-seat adversarial zero-sum variant"
    if game in {"blackjack", "baccarat"}:
        return "each policy competes with the house"
    if game == "hanabi":
        return "cooperative shared payoff"
    if game == "klondike":
        return "solo task"
    return "multiplayer configuration"


def run_study(
    config: StudyConfig,
    *,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Return native-unit focal outcomes and separate within-game ratings."""
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    configs = config.focal_configs()
    focal_rows = []
    head_to_head = []
    rating_scope = []
    for item in configs:
        row = run_tournament(item, workers=workers)
        row["pairwise_focal"] = _all_focal_pairs(item, row)
        row["pairwise_focal_interval"] = (
            "pointwise exploratory intervals. Reference tests use Holm separately"
        )
        focal_rows.append(row)
        scope = _rating_scope(item.game, item.players)
        eligible = item.game in RATED_GAMES and item.players == 2
        rating_scope.append({
            "game": item.game, "players": item.players, "eligible": eligible, "reason": scope,
        })
        if progress is not None:
            progress(f"{item.game}/{item.players} focal: {row['episodes']} episodes")
        if config.h2h_deals and eligible:
            rating_row = _head_to_head(config, row, workers)
            head_to_head.append(rating_row)
            if progress is not None:
                progress(f"{item.game}/2 head-to-head: {rating_row['episodes']} episodes")

    focal_episodes = sum(row["episodes"] for row in focal_rows)
    h2h_episodes = sum(row["episodes"] for row in head_to_head)
    package = Path(__file__).resolve().parents[1]
    code_paths = ("bench/study.py", "bench/ratings.py", "core/rng.py")
    return {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(config),
        "workers": workers,
        "provenance": {
            "environment": environment_manifest().to_dict(),
            "rng": SeedTree(config.root_seed).manifest(),
            "seed_domains": {
                "focal": "focal-substitution-evaluation-v1",
                "focal_pairwise_bootstrap": _FOCAL_PAIRWISE_BOOTSTRAP,
                "head_to_head": _H2H_DOMAIN,
                "rating_bootstrap": _H2H_BOOTSTRAP,
            },
            "benchmark_source_sha256": {
                path: hashlib.sha256((package / path).read_bytes()).hexdigest()
                for path in code_paths
            },
        },
        "validation": {
            "focal_game_configurations": len(focal_rows),
            "focal_blocks": len(focal_rows) * config.focal_deals,
            "focal_episodes": focal_episodes,
            "head_to_head_games": len(head_to_head),
            "head_to_head_blocks": sum(row["deals"] for row in head_to_head),
            "head_to_head_pairs": sum(len(row["pairs"]) for row in head_to_head),
            "head_to_head_episodes": h2h_episodes,
            "total_episodes": focal_episodes + h2h_episodes,
            "payoff_data_sha256": sha256_digest({
                "focal": [row["paired_payoffs_sha256"] for row in focal_rows],
                "head_to_head": [row["paired_outcomes_sha256"] for row in head_to_head],
            }),
        },
        "rating_scope": rating_scope,
        "automatic_games": {"war": "automatic rules game without policy decisions"},
        "focal": focal_rows,
        "head_to_head": head_to_head,
    }


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        payload = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=_names, default=("all",))
    parser.add_argument("--policies", type=_names, default=DEFAULT_POLICIES)
    parser.add_argument("--reference", default="rule-informed")
    parser.add_argument("--peer", default="rule-stochastic")
    parser.add_argument("--focal-deals", type=int, default=64)
    parser.add_argument("--h2h-deals", type=int, default=0, help="zero omits head-to-head ratings")
    parser.add_argument("--root-seed", type=int, default=7)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--rating-resamples", type=int, default=500)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        config = StudyConfig(
            games=args.games, policies=args.policies, reference=args.reference, peer=args.peer,
            focal_deals=args.focal_deals, h2h_deals=args.h2h_deals, root_seed=args.root_seed,
            resamples=args.resamples, rating_resamples=args.rating_resamples,
            confidence=args.confidence,
        )
        config.focal_configs()
        if not 1 <= args.workers <= 16:
            raise ValueError("workers must be between 1 and 16")
    except ValueError as error:
        parser.error(str(error))
    receipt = run_study(config, workers=args.workers, progress=lambda line: print(line, flush=True))
    receipt["command"] = ["python", "-m", "gnn_cards.bench.study", *argv]
    _write_receipt(args.out, receipt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
