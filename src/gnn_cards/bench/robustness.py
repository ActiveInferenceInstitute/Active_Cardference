"""Cross checkpoint seeds and held-out deals across declared peer rosters."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from gnn_cards.agents.neural import FEATURE_VERSION, HIDDEN, WEIGHT_COUNT, NeuralPolicyAgent
from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.api import Agent, GameInfo
from gnn_cards.bench.policy_cost_inventory import policy_complexity, policy_inventory
from gnn_cards.bench.ratings import ELO_CENTER, RATING_RIDGE, summarize_ratings
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.stats import IntervalEstimate, paired_bootstrap_ci
from gnn_cards.bench.study import RATED_GAMES, _write_receipt
from gnn_cards.bench.tournament import _UNITS, DEFAULT_POLICIES, _policy, _sources
from gnn_cards.bench.train_neural import _source_hashes
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import load_game, read_game_declaration
from gnn_cards.games.loader import LoadedGame

SCHEMA_VERSION = "cardference-robustness-shard-v1"
RAW_SCHEMA_VERSION = "cardference-robustness-blocks-v1"
FIXED_POLICIES = tuple(policy for policy in DEFAULT_POLICIES if policy != "neural-rl")
PEER_POLICIES = ("rule-informed", "rule-stochastic", "gnn")
REFERENCE = "rule-informed"
_FOCAL_DOMAIN = "robustness-heldout-focal-v1"
_RATING_DOMAIN = "robustness-heldout-rating-v1"
_BOOTSTRAP_DOMAIN = "robustness-bootstrap-v1"
_MARGINAL = "percentile bootstrap of complete matched deal blocks"
_CROSSED = "percentile bootstrap of independent checkpoint and shared deal indices"

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Checkpoint:
    training_seed: int
    checkpoint_sha256: str
    weights_sha256: str
    training_episodes: int
    training_updates: int
    weights: tuple[float, ...]

    @property
    def key(self) -> str:
        return f"neural-rl@{self.training_seed}"

    def provenance(self) -> dict[str, Any]:
        return {name: value for name, value in asdict(self).items() if name != "weights"}


def load_checkpoints(directory: Path, game: str) -> tuple[Checkpoint, ...]:
    """Validate independent frozen vectors against their own training source."""
    source_hashes = _source_hashes(game)
    minimum, maximum = read_game_declaration(game).player_bounds
    counts = list(range(minimum, maximum + 1))
    checkpoints: list[Checkpoint] = []
    for path in sorted(directory.glob("seed-*.json")):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"expected a regular checkpoint: {path.name}")
        payload = path.read_bytes()
        try:
            record = json.loads(payload)
            item = record["games"][game]
            seed, episodes, updates = record["root_seed"], item["episodes"], item["updates"]
            weights = np.asarray(item["weights"], dtype=np.float64)
            if (
                record["schema"] != 1
                or record["feature_version"] != FEATURE_VERSION
                or record["hidden_units"] != HIDDEN
                or set(record["games"]) != set(DECISION_GAMES)
                or type(seed) is not int
                or not 0 <= seed < 1 << 256
                or path.name != f"seed-{seed}.json"
                or record["seed_manifest"] != SeedTree(seed).manifest()
                or type(episodes) is not int
                or type(updates) is not int
                or episodes < sum(counts)
                or not 0 < updates <= episodes
                or item["seat_counts"] != counts
                or item["sources"] != source_hashes
                or weights.shape != (WEIGHT_COUNT,)
                or not np.isfinite(weights).all()
            ):
                raise ValueError("checkpoint metadata, weights or training source mismatch")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid training checkpoint {path.name}: {error}") from error
        checkpoints.append(Checkpoint(
            seed, hashlib.sha256(payload).hexdigest(), sha256_digest(weights.tolist()),
            episodes, updates, tuple(weights.tolist()),
        ))
    _validate_checkpoints(checkpoints)
    return tuple(sorted(checkpoints, key=lambda item: item.training_seed))


def _validate_checkpoints(checkpoints: Sequence[Checkpoint]) -> None:
    size = len(checkpoints)
    if (size < 2 or len({item.training_seed for item in checkpoints}) != size
            or len({item.weights_sha256 for item in checkpoints}) != size
            or len({item.training_episodes for item in checkpoints}) != 1
            or any(item.weights_sha256 != sha256_digest(list(item.weights))
                   for item in checkpoints)):
        raise ValueError("use distinct independent checkpoints with equal training budgets")


@dataclass(frozen=True, slots=True)
class RobustnessConfig:
    game: str
    deals: int
    root_seed: int
    resamples: int = 1000
    rating_resamples: int = 500
    confidence: float = 0.95
    players: int | None = None

    def __post_init__(self) -> None:
        if self.game not in DECISION_GAMES:
            raise ValueError(f"{self.game} has no player-decision robustness benchmark")
        if not 0 <= self.root_seed < 1 << 256:
            raise ValueError("held-out root must be a non-negative integer of at most 256 bits")
        if self.deals < 2 or min(self.resamples, self.rating_resamples) < 2:
            raise ValueError("use at least two deals and two resamples")
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be in (0, 1)")
        self.player_counts()

    def player_counts(self) -> tuple[int, ...]:
        minimum, maximum = read_game_declaration(self.game).player_bounds
        if self.players is None:
            return tuple(range(minimum, maximum + 1))
        if not minimum <= self.players <= maximum:
            raise ValueError(f"{self.game} requires {minimum} to {maximum} seats")
        return (self.players,)


def crossed_interval(
    values: FloatArray, *, rng: np.random.Generator, resamples: int, confidence: float,
) -> IntervalEstimate:
    """Bootstrap one crossed [checkpoint, common deal] matrix by both margins."""
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError("crossed bootstrap requires a finite seed-by-deal matrix")
    if resamples < 2 or not 0 < confidence < 1:
        raise ValueError("invalid crossed bootstrap parameters")
    seeds, deals = values.shape
    samples = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        seed_sample = np.asarray(rng.integers(seeds, size=(seeds,)))
        # One common deal draw preserves pairing among the sampled checkpoints.
        deal_sample = np.asarray(rng.integers(deals, size=(deals,)))
        samples[index] = values[seed_sample[:, None], deal_sample].mean()
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return IntervalEstimate(
        n=int(values.size), estimate=float(values.mean()), low=float(low), high=float(high),
        se=float(samples.std(ddof=1)), confidence=confidence, resamples=resamples, blocks=deals,
    )


def _candidates(checkpoints: Sequence[Checkpoint]) -> tuple[str, ...]:
    return (*FIXED_POLICIES, *(item.key for item in checkpoints))


def _rosters(players: int) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return (("solo", ()),) if players == 1 else tuple(
        (peer, (peer,) * (players - 1)) for peer in PEER_POLICIES
    )


def _agent(
    key: str, game: LoadedGame, seat: int, checkpoints: dict[str, Checkpoint],
) -> Agent:
    if key in checkpoints:
        weights = np.asarray(checkpoints[key].weights, dtype=np.float64)
        return cast(Agent, NeuralPolicyAgent(evaluation_weights=weights))
    return _policy(key, game.name, seat, game.n_players)


class _MatchedDeal:
    """Cache deterministic repeats of an identical ordered lineup in one deal."""

    def __init__(
        self, game: LoadedGame, seeds: SeedTree, checkpoints: Sequence[Checkpoint],
    ) -> None:
        self.game = game
        self.seeds = seeds
        self.deal = int(seeds.generator("deal-key").integers(1 << 31))
        self.checkpoints = {item.key: item for item in checkpoints}
        self.lineups: dict[tuple[str, ...], tuple[float, ...]] = {}
        self.agents: dict[tuple[str, int], Agent] = {}

    def play(self, lineup: tuple[str, ...]) -> tuple[float, ...]:
        if lineup not in self.lineups:
            agents = []
            for seat, key in enumerate(lineup):
                if (key, seat) not in self.agents:
                    self.agents[key, seat] = _agent(key, self.game, seat, self.checkpoints)
                agents.append(self.agents[key, seat])
            # The selected agents consume projected decisions; GNN event callbacks only log.
            engine = Orchestrator(
                self.game, agents, self.seeds, record_log=False, record_seed=False,
                stream_events=False, perfect_recall=False,
            )
            settlement = engine.play_episode(self.deal).payoffs
            seats = range(self.game.n_players)
            if settlement.keys() != set(seats) or not all(map(math.isfinite, settlement.values())):
                raise ValueError(
                    f"{self.game.name} deal {self.deal} lineup {lineup} returned {settlement}"
                )
            payoffs = tuple(float(settlement[seat]) for seat in seats)
            self.lineups[lineup] = payoffs
        return self.lineups[lineup]


@dataclass(frozen=True, slots=True)
class _Job:
    game: str
    players: int
    root_seed: int
    block: int
    checkpoints: tuple[Checkpoint, ...]


def _focal_block(job: _Job) -> dict[str, Any]:
    game = load_game(job.game, players=job.players)
    seeds = SeedTree(job.root_seed).child(_FOCAL_DOMAIN, job.game, job.players, job.block)
    matched = _MatchedDeal(game, seeds, job.checkpoints)
    result = []
    for _, peers in _rosters(job.players):
        roster_payoffs = []
        for candidate in _candidates(job.checkpoints):
            policy_payoffs = []
            for focal in range(job.players):
                lineup = tuple(
                    candidate if seat == focal else peers[(seat - focal) % job.players - 1]
                    for seat in range(job.players)
                )
                policy_payoffs.append(matched.play(lineup)[focal])
            roster_payoffs.append(policy_payoffs)
        result.append(roster_payoffs)
    return {"block": job.block, "deal_key": matched.deal, "payoffs": result,
            "engine_episodes": len(matched.lineups)}


def _rating_block(job: _Job) -> dict[str, Any]:
    game = load_game(job.game, players=2)
    seeds = SeedTree(job.root_seed).child(_RATING_DOMAIN, job.game, job.block)
    matched = _MatchedDeal(game, seeds, job.checkpoints)
    payoffs, scores = [], []
    for checkpoint in job.checkpoints:
        fit_payoffs, fit_scores = [], []
        for a, b in combinations((*FIXED_POLICIES, checkpoint.key), 2):
            pair_payoffs, pair_scores = [], []
            for seat_a, lineup in enumerate(((a, b), (b, a))):
                outcome = matched.play(lineup)
                payoff_a, payoff_b = outcome[seat_a], outcome[1 - seat_a]
                if not math.isclose(payoff_a, -payoff_b, rel_tol=0, abs_tol=1e-9):
                    raise ValueError(
                        f"{job.game} rating block {job.block}, deal {matched.deal}, "
                        f"lineup {lineup} violated zero-sum settlement with {outcome}"
                    )
                pair_payoffs.append(payoff_a)
                tied = math.isclose(payoff_a, payoff_b, rel_tol=0, abs_tol=1e-9)
                pair_scores.append(0.5 if tied else float(payoff_a > payoff_b))
            fit_payoffs.append(pair_payoffs)
            fit_scores.append(pair_scores)
        payoffs.append(fit_payoffs)
        scores.append(fit_scores)
    return {"block": job.block, "deal_key": matched.deal, "payoffs_a": payoffs,
            "scores_a": scores, "engine_episodes": len(matched.lineups)}


def _sample(
    function: Callable[[_Job], dict[str, Any]], jobs: Sequence[_Job], workers: int,
) -> list[dict[str, Any]]:
    if workers == 1:
        return list(map(function, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, jobs, chunksize=2))


def _contrast(
    values: FloatArray, config: RobustnessConfig, tree: SeedTree, policy: str,
) -> dict[str, Any]:
    return asdict(paired_bootstrap_ci(
        values.tolist(), rng=tree.generator(policy), resamples=config.resamples,
        confidence=config.confidence,
    ))


def _seed_contrasts(
    values: FloatArray, payoffs: FloatArray, checkpoints: Sequence[Checkpoint],
    config: RobustnessConfig, tree: SeedTree,
) -> dict[str, Any]:
    return {
        "contrast": asdict(crossed_interval(
            values, rng=tree.generator("crossed"), resamples=config.resamples,
            confidence=config.confidence,
        )),
        "uncertainty": _CROSSED,
        "mean_payoff": float(payoffs.mean()),
        "seeds": [
            checkpoint.provenance() | {
                "contrast": _contrast(row, config, tree, checkpoint.key),
                "uncertainty": _MARGINAL,
                "mean_payoff": float(payoff.mean()),
            }
            for checkpoint, row, payoff in zip(checkpoints, values, payoffs, strict=True)
        ],
    }


def _focal_rows(
    config: RobustnessConfig, players: int, checkpoints: tuple[Checkpoint, ...],
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    payoffs = np.asarray([block["payoffs"] for block in blocks], dtype=np.float64)
    rosters = _rosters(players)
    if (payoffs.shape != (config.deals, len(rosters), len(_candidates(checkpoints)), players)
            or not np.isfinite(payoffs).all()):
        raise ValueError("incomplete focal roster, checkpoint, deal or seat cross")
    reference = FIXED_POLICIES.index(REFERENCE)
    gnn = FIXED_POLICIES.index("gnn")
    rows = []
    for index, (roster, peers) in enumerate(rosters):
        values = payoffs[:, index]
        native_means = values.mean(axis=-1)
        differences = (values - values[:, reference, None, :]).mean(axis=-1)
        tree = SeedTree(config.root_seed).child(
            _BOOTSTRAP_DOMAIN, "focal", config.game, players, roster,
        )
        summaries = [
            {
                "policy": policy,
                "contrast": _contrast(differences[:, i], config, tree, policy),
                "uncertainty": _MARGINAL,
                "mean_payoff": float(native_means[:, i].mean()),
                "seeds": [],
            }
            for i, policy in enumerate(FIXED_POLICIES)
        ]
        neural_native = native_means[:, len(FIXED_POLICIES):].T
        summaries.append({"policy": "neural-rl"} | _seed_contrasts(
            differences[:, len(FIXED_POLICIES):].T, neural_native, checkpoints, config,
            tree.child("neural-vs-rule-informed"),
        ))
        neural_vs_gnn = (values[:, len(FIXED_POLICIES):, :] - values[:, gnn, None, :]).mean(axis=-1)
        rows.append({
            "game": config.game, "players": players, "roster": roster, "peers": list(peers),
            "outcome_units": _UNITS[config.game], "deals": config.deals,
            "episodes": config.deals * players * len(_candidates(checkpoints)),
            "policies": summaries,
            "neural_vs_gnn": _seed_contrasts(
                neural_vs_gnn.T, neural_native, checkpoints, config, tree.child("neural-vs-gnn"),
            ),
        })
    return rows


def _roster_sensitivity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize the range of observed contrasts without pooling peer rosters."""
    output = []
    for index, policy in enumerate(DEFAULT_POLICIES):
        values = [
            {"roster": row["roster"], "estimate": row["policies"][index]["contrast"]["estimate"]}
            for row in rows
        ]
        estimates = [item["estimate"] for item in values]
        output.append({
            "game": rows[0]["game"], "players": rows[0]["players"], "policy": policy,
            "outcome_units": rows[0]["outcome_units"], "roster_count": len(rows),
            "minimum": min(estimates), "maximum": max(estimates),
            "positive_rosters": sum(value > 0 for value in estimates),
            "negative_rosters": sum(value < 0 for value in estimates),
            "zero_rosters": sum(value == 0 for value in estimates),
            "rosters": values,
        })
    return output


def _rating_pool(
    config: RobustnessConfig, checkpoints: tuple[Checkpoint, ...], blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    panels = []
    for index, checkpoint in enumerate(checkpoints):
        # Identical resampling indices make any fixed-pair inputs common to all fits.
        rng = SeedTree(config.root_seed).generator(_BOOTSTRAP_DOMAIN, "ratings", config.game)
        ratings, pairs = summarize_ratings(
            DEFAULT_POLICIES,
            [block["scores_a"][index] for block in blocks],
            [block["payoffs_a"][index] for block in blocks],
            rng=rng, resamples=config.rating_resamples, confidence=config.confidence,
        )
        panels.append(checkpoint.provenance() | {"ratings": ratings, "pairs": pairs})
    return {
        "game": config.game, "players": 2, "deals": config.deals,
        "episodes": sum(block["engine_episodes"] for block in blocks),
        "fitted_leg_appearances": config.deals * len(checkpoints) * 2
        * len(list(combinations(DEFAULT_POLICIES, 2))),
        "seeds": panels, "policy_order": list(DEFAULT_POLICIES),
        "rating_model": {
            "method": "ridge Bradley-Terry on fractional scores, fit separately per checkpoint",
            "center": ELO_CENTER, "ridge": RATING_RIDGE, "draw_score": 0.5,
            "confidence": config.confidence, "resamples": config.rating_resamples,
            "uncertainty": _MARGINAL,
        },
    }


def _models(
    game: LoadedGame, checkpoints: tuple[Checkpoint, ...], seed: SeedTree,
) -> list[dict[str, Any]]:
    rows = []
    first = checkpoints[0]
    for policy in DEFAULT_POLICIES:
        key = first.key if policy == "neural-rl" else policy
        agent = _agent(key, game, 0, {first.key: first})
        agent.reset(0, GameInfo(game.name, game.n_players, game.deck, game.params, game.rules),
                    seed.generator("inventory", game.name, game.n_players, policy))
        if policy == "neural-rl":
            inventory = policy_inventory(agent, game.name, checkpoint=first.provenance())
            provenance = {"checkpoints": [checkpoint.provenance() for checkpoint in checkpoints]}
        else:
            inventory = policy_inventory(agent, game.name)
            provenance = {key: inventory[key] for key in ("document_sha256", "backend")
                          if key in inventory}
        rows.append({
            "game": game.name, "players": game.n_players, "policy": policy,
            "kind": inventory["kind"],
            "trainable_parameters": inventory["learned_parameters"],
            "runtime_trainable_parameters": inventory["runtime_trainable_parameters"],
            "fixed_tensor_cells": inventory["fixed_model_entries"],
            "parameters": inventory["arrays"],
            "scope": inventory.get("scope"),
            "temperature": inventory.get("temperature"),
            "complexity": policy_complexity(game.name, policy),
            "provenance": provenance,
        })
    return rows


def run_robustness(
    config: RobustnessConfig,
    checkpoints: tuple[Checkpoint, ...],
    *,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one real-engine shard with shared decks across rosters and training seeds."""
    _validate_checkpoints(checkpoints)
    training_seeds = [checkpoint.training_seed for checkpoint in checkpoints]
    if config.root_seed in training_seeds:
        raise ValueError("held-out root must differ from all training roots")
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    root = SeedTree(config.root_seed)
    counts = config.player_counts()
    focal: list[dict[str, Any]] = []
    sensitivity = []
    raw_focal: list[dict[str, Any]] = []
    models = []
    ratings = None
    raw_ratings = None
    for players in counts:
        jobs = [_Job(config.game, players, config.root_seed, block, checkpoints)
                for block in range(config.deals)]
        blocks = _sample(_focal_block, jobs, workers)
        rows = _focal_rows(config, players, checkpoints, blocks)
        focal.extend(rows)
        sensitivity.extend(_roster_sensitivity(rows))
        count = sum(block["engine_episodes"] for block in blocks)
        raw_focal.append({
            "players": players, "rosters": [row["roster"] for row in rows],
            "peers": [row["peers"] for row in rows], "engine_episodes": count,
            "candidate_order": _candidates(checkpoints), "blocks": blocks,
            "layout": "[roster, candidate checkpoint or policy, focal seat] within each deal",
        })
        models.extend(_models(load_game(config.game, players=players), checkpoints, root))
        if progress is not None:
            progress(f"{config.game}/{players} focal: {count} unique engine episodes")
        if players == 2 and config.game in RATED_GAMES:
            rating_blocks = _sample(_rating_block, jobs, workers)
            ratings = _rating_pool(config, checkpoints, rating_blocks)
            raw_ratings = {
                "blocks": rating_blocks,
                "seed_order": training_seeds,
                "pairs_order": list(combinations(DEFAULT_POLICIES, 2)),
                "layout": "[neural checkpoint fit, pair, seat of policy A] within each deal",
            }
            if progress is not None:
                progress(f"{config.game}/2 ratings: {ratings['episodes']} unique engine episodes")
    declaration = read_game_declaration(config.game)
    raw = {
        "schema_version": RAW_SCHEMA_VERSION, "game": config.game, "config": asdict(config),
        "training_checkpoints": [checkpoint.provenance() for checkpoint in checkpoints],
        "focal": raw_focal, "ratings": raw_ratings,
    }
    focal_episodes = sum(row["engine_episodes"] for row in raw_focal)
    rating_episodes = ratings["episodes"] if ratings is not None else 0
    summary = {
        "focal_configurations": len(counts), "focal_roster_configurations": len(focal),
        "focal_deal_blocks": config.deals * len(counts), "focal_episodes": focal_episodes,
        "focal_appearances": sum(row["episodes"] for row in focal),
        "head_to_head_games": int(ratings is not None),
        "head_to_head_deal_blocks": config.deals if ratings is not None else 0,
        "head_to_head_episodes": rating_episodes,
        "head_to_head_fitted_leg_appearances": (
            ratings["fitted_leg_appearances"] if ratings is not None else 0
        ),
        "total_episodes": focal_episodes + rating_episodes,
        "training_runs": len(checkpoints),
        "training_episodes_per_run": checkpoints[0].training_episodes,
    }
    producer_paths = ("robustness.py", "ratings.py", "policy_cost_inventory.py", "train_neural.py")
    producer_hashes = {
        f"bench/{name}": hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in producer_paths
    }
    evidence = {
        "schema_version": SCHEMA_VERSION, "status": "ran", "game": config.game,
        "generated_by": "gnn_cards.bench.robustness",
        "root_seed": config.root_seed, "bit_generator": root.bit_generator,
        "config": asdict(config), "summary": summary,
        "focal": focal, "ratings": ratings, "models": models, "roster_sensitivity": sensitivity,
        "ordered_blocks_sha256": sha256_digest(raw),
        "checks": {"acceptance": [{"rule": rule, "passed": True} for rule in (
            "distinct neural training roots and frozen weights",
            "held-out root and domains separate from training",
            "complete finite roster-policy-deal-seat cross",
            "seat-swapped rating legs satisfy finite zero-sum settlement",
        ) if ratings is not None or "rating" not in rule]},
        "provenance": {
            "environment": {
                "python": sys.version.split()[0], "numpy": np.__version__,
                "platform": sys.platform, "machine": platform.machine(),
            },
            "workers": workers, "rng": root.manifest(),
            "seed_domains": {
                "focal": _FOCAL_DOMAIN, "head_to_head": _RATING_DOMAIN,
                "bootstrap": _BOOTSTRAP_DOMAIN,
            },
            "game_declaration_sha256": declaration.digest,
            "source_sha256": _sources(config.game) | producer_hashes,
            "training_checkpoints": raw["training_checkpoints"],
            "reference": REFERENCE, "fixed_policies": list(FIXED_POLICIES),
        },
    }
    return evidence, raw


def main(argv: Sequence[str] | None = None) -> int:
    """Run a game shard and write compact evidence plus its ordered raw blocks."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True, choices=DECISION_GAMES)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw-out", required=True, type=Path)
    parser.add_argument("--deals", type=int, default=128)
    parser.add_argument("--root-seed", required=True, type=int)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--rating-resamples", type=int, default=500)
    parser.add_argument("--confidence", type=float, default=.95)
    parser.add_argument("--players", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.out.resolve() == args.raw_out.resolve():
            raise ValueError("the summary and ordered raw blocks require different output paths")
        config = RobustnessConfig(
            args.game, args.deals, args.root_seed, args.resamples, args.rating_resamples,
            args.confidence, args.players,
        )
        checkpoints = load_checkpoints(args.checkpoints, args.game)
        evidence, raw = run_robustness(config, checkpoints, workers=args.workers,
                                       progress=lambda line: print(line, flush=True))
    except ValueError as error:
        parser.error(str(error))
    evidence["command"] = ["python", "-m", "gnn_cards.bench.robustness", *argv]
    _write_receipt(args.raw_out, raw)
    _write_receipt(args.out, evidence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
