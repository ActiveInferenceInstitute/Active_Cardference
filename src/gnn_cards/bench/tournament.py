"""Compare fixed policies by focal substitution on shared, seat-rotated deals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

from gnn_cards.agents import registry
from gnn_cards.agents.neural import checkpoint_identity
from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.api import Agent
from gnn_cards.bench.budgets import BudgetedAgent, BudgetMeasurement, merge_measurements
from gnn_cards.bench.report import environment_manifest, sha256_digest
from gnn_cards.bench.stats import (
    block_bootstrap_ci,
    effect_size_paired,
    holm_adjust,
    paired_bootstrap_ci,
    paired_bootstrap_pvalue,
    summarize,
)
from gnn_cards.core.rng import CRNRegistry, SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import available_games, load_game, read_game_declaration
from gnn_cards.games.war import rules as war_rules

DEFAULT_POLICIES = ("gnn", "rule-informed", "rule-stochastic", "random", "neural-rl")
_GENERIC = {
    *DEFAULT_POLICIES, "first-legal", "last-legal", "always-fold", "always-call",
}
_SPECIALIZED = {
    "blackjack": {"blackjack-basic", "blackjack-hilo"},
    "baccarat": {"baccarat-banker", "baccarat-player", "baccarat-tie"},
}
_UNITS = {
    "baccarat": "wager units",
    "blackjack": "stake units",
    "draw5": "net chips",
    "hanabi": "shared firework points",
    "hearts": "negative penalty points",
    "holdem": "net chips",
    "klondike": "completion indicator",
    "kuhn": "net chips",
    "leduc": "net chips",
    "uno": "round payoff",
}
_EVALUATION_DOMAIN = "focal-substitution-evaluation-v1"


@dataclass(frozen=True, slots=True)
class TournamentConfig:
    """One game and a fixed cyclic peer roster."""

    game: str
    players: int
    policies: tuple[str, ...]
    opponents: tuple[str, ...]
    reference: str
    deals: int
    root_seed: int
    resamples: int = 2000
    confidence: float = 0.95
    budget_ms: float | None = None
    strict_budgets: bool = False

    def __post_init__(self) -> None:
        if self.game not in DECISION_GAMES:
            raise ValueError(f"{self.game} has no player-decision tournament")
        if type(self.players) is not int or self.players < 1:
            raise ValueError("players must be a positive integer")
        if len(self.opponents) != self.players - 1:
            raise ValueError("one peer strategy is required per nonfocal seat")
        if len(self.policies) < 2 or len(set(self.policies)) != len(self.policies):
            raise ValueError("choose at least two distinct candidate policies")
        if self.reference not in self.policies:
            raise ValueError("reference must be a candidate policy")
        if self.deals < 2 or self.resamples < 1 or not 0 < self.confidence < 1:
            raise ValueError("use at least two deals, positive resamples and a valid confidence")
        if self.budget_ms is not None and (
            not math.isfinite(self.budget_ms) or self.budget_ms <= 0
        ):
            raise ValueError("budget_ms must be finite and positive when supplied")
        available = _GENERIC | _SPECIALIZED.get(self.game, set())
        if unknown := set((*self.policies, *self.opponents)) - available:
            raise ValueError(f"policies unavailable for {self.game}: {sorted(unknown)}")


def _policy(name: str, game: str, seat: int, players: int) -> Agent:
    if name == "gnn":
        from gnn_cards.aif import build_game_gnn_agent

        return cast(Agent, build_game_gnn_agent(game, seat=seat, players=players))
    return cast(Agent, registry.build(name))


def _block(
    job: tuple[TournamentConfig, int],
) -> tuple[dict[str, Any], list[BudgetMeasurement]]:
    config, block = job
    spec = load_game(config.game, players=config.players)
    seeds = SeedTree(config.root_seed).child(
        _EVALUATION_DOMAIN, config.game, config.players, block
    )
    # The independent key randomizes rule features addressed by deal ID,
    # including the rotating Hearts pass direction.
    deal = int(seeds.generator("deal-key").integers(1 << 31))
    results: dict[str, list[float]] = {}
    timings: list[BudgetMeasurement] = []
    for candidate in config.policies:
        payoff_row = []
        for focal in range(config.players):
            lineup = [candidate if seat == focal else
                      config.opponents[(seat - focal) % config.players - 1]
                      for seat in range(config.players)]
            agents = [_policy(name, config.game, seat, config.players)
                      for seat, name in enumerate(lineup)]
            measured = BudgetedAgent(
                agents[focal], strict=config.strict_budgets, budget_ms=config.budget_ms,
            )
            agents[focal] = cast(Agent, measured)
            engine = Orchestrator(
                spec, agents, seeds, record_log=False, record_seed=False,
                perfect_recall=False,
            )
            outcome = engine.play_episode(deal)
            payoff = float(outcome.payoffs[focal])
            if not math.isfinite(payoff):
                raise ValueError("engine returned a nonfinite tournament payoff")
            payoff_row.append(payoff)
            timings.append(replace(measured.measurement(), agent=candidate))
        results[candidate] = payoff_row
    return {"block": block, "deal_key": deal, "focal_payoffs": results}, timings


def _summaries(config: TournamentConfig, blocks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    tree = SeedTree(config.root_seed).child("focal-bootstrap-v1", config.game, config.players)
    reference = [row["focal_payoffs"][config.reference] for row in blocks]
    summaries: list[dict[str, Any]] = []
    contrasts: list[dict[str, Any]] = []
    for policy in config.policies:
        group = [row["focal_payoffs"][policy] for row in blocks]
        summary: dict[str, Any] = {
            "policy": policy,
            "raw_payoff": asdict(block_bootstrap_ci(
                group, rng=tree.generator(policy, "absolute"),
                resamples=config.resamples, confidence=config.confidence,
            )),
            "seat_means": [summarize([float(block[seat]) for block in group]).mean
                           for seat in range(config.players)],
        }
        if policy != config.reference:
            differences = [sum(a - b for a, b in zip(values, baseline, strict=True)) /
                           config.players
                           for values, baseline in zip(group, reference, strict=True)]
            contrast = {
                "candidate_minus_reference": asdict(paired_bootstrap_ci(
                    differences, rng=tree.generator(policy, "paired"),
                    resamples=config.resamples, confidence=config.confidence,
                )),
                "cohen_dz": effect_size_paired(differences),
                "pvalue": paired_bootstrap_pvalue(
                    differences, rng=tree.generator(policy, "null"), resamples=config.resamples,
                ),
            }
            summary["contrast"] = contrast
            contrasts.append(contrast)
        summaries.append(summary)
    for contrast, adjusted in zip(
        contrasts, holm_adjust([row["pvalue"] for row in contrasts]), strict=True,
    ):
        contrast["holm_pvalue"] = adjusted
    return summaries


def _sources(game: str) -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    game_dir = package / "games" / game
    paths = (
        package / "bench/tournament.py", package / "bench/stats.py",
        package / "agents/rules/decision.py", package / "agents/registry.py",
        package / "agents/neural.py", package / "agents/random.py",
        package / "agents/rules/blackjack_basic.py",
        package / "aif/decision_models.py", package / "aif/gnn_binding.py",
        package / "aif/render_numpy.py", package / "engine/orchestrator.py",
        *sorted(game_dir.glob("*.py")), game_dir / "game.yaml",
    )
    return {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def run_tournament(config: TournamentConfig, *, workers: int = 1) -> dict[str, Any]:
    """Replay each block with every focal strategy in every seat."""
    if not 1 <= workers <= 16:
        raise ValueError("workers must be between 1 and 16")
    spec = load_game(config.game, players=config.players)
    policy_names = {*config.policies, *config.opponents}
    provenance = {}
    if "neural-rl" in policy_names:
        provenance["neural-rl"] = checkpoint_identity(config.game)
    if "gnn" in policy_names:
        from gnn_cards.aif import build_game_gnn_agent

        agent = build_game_gnn_agent(config.game, seat=0, players=config.players)
        provenance["gnn"] = {
            "document_sha256": agent.receipt["document"]["document_sha256"],
            "profile": agent.receipt["play_profile"],
            "seat_profiles": list(range(config.players)),
            "renderer": agent.renderer.receipt(),
        }
    start = time.perf_counter()
    jobs = [(config, block) for block in range(config.deals)]
    if workers == 1:
        samples = list(map(_block, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            samples = list(pool.map(_block, jobs))
    blocks = [row for row, _ in samples]
    timings = merge_measurements([sample for _, measurements in samples for sample in measurements])
    return {
        "status": "ran",
        "config": asdict(config),
        "deck": spec.deck,
        "game_declaration_sha256": spec.digest,
        "source_sha256": _sources(config.game),
        "outcome_units": _UNITS[config.game],
        "policy_provenance": provenance,
        "estimand": (
            "Mean raw focal payoff with fixed clockwise peers, averaged within independent "
            "matched deal blocks across focal seats"
        ),
        "resampling_unit": "complete deal block",
        "holm_family": "all candidate-minus-reference contrasts within this game",
        "episodes": config.deals * config.players * len(config.policies),
        "workers": workers,
        "elapsed_seconds": time.perf_counter() - start,
        "summaries": _summaries(config, blocks),
        "focal_decision_budgets": [row.to_dict() for row in timings],
        "paired_payoffs_sha256": sha256_digest(blocks),
        "blocks": blocks,
    }


def war_baseline(deals: int, root_seed: int) -> dict[str, Any]:
    """Measure the automatic rules kernel using the engine battle cap."""
    if deals < 2:
        raise ValueError("use at least two deals")
    spec = load_game("war")
    seeds = SeedTree(root_seed).child(_EVALUATION_DOMAIN, "war")
    streams = CRNRegistry(seeds)
    ranks = war_rules.rank_keys(spec.spec)
    cap = int(spec.params["max_battles"])
    start_wall, start_cpu = time.perf_counter(), time.process_time()
    outcomes = [
        war_rules.play_out(war_rules.deal_piles(spec.spec, streams.deck(index)), ranks,
                           max_battles=cap, detect_cycles=False)
        for index in range(deals)
    ]
    elapsed = time.perf_counter() - start_wall
    cpu = time.process_time() - start_cpu
    return {
        "status": "automatic",
        "game": "war",
        "game_declaration_sha256": spec.digest,
        "source_sha256": _sources("war"),
        "episodes": deals,
        "protocol": "automatic rules kernel, engine cap, cycle detection disabled",
        "battles": asdict(summarize([float(outcome.battles) for outcome in outcomes])),
        "termination_counts": dict(sorted(Counter(outcome.reason for outcome in outcomes).items())),
        "wall_seconds": elapsed,
        "cpu_seconds": cpu,
        "deals_per_wall_second": deals / elapsed,
        "deals_per_cpu_second": deals / cpu if cpu else None,
        "outcomes_sha256": sha256_digest([outcome.to_dict() for outcome in outcomes]),
    }


def _names(value: str) -> tuple[str, ...]:
    names = tuple(part.strip() for part in value.split(","))
    if any(not name for name in names):
        raise argparse.ArgumentTypeError("strategy lists cannot contain blank names")
    return names


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=_names, default=("all",))
    seats = parser.add_mutually_exclusive_group()
    seats.add_argument("--players", type=int, help="seat count for a single selected game")
    seats.add_argument(
        "--all-seat-counts", action="store_true",
        help="run each selected decision game at every declared player count",
    )
    parser.add_argument("--policies", type=_names, default=DEFAULT_POLICIES)
    parser.add_argument("--opponents", type=_names, default=("rule-stochastic",))
    parser.add_argument("--reference", default="rule-informed")
    parser.add_argument("--deals", type=int, default=16)
    parser.add_argument("--root-seed", type=int, default=7)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--budget-ms", type=float)
    parser.add_argument("--strict-budgets", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    games = tuple(available_games()) if args.games == ("all",) else args.games
    if len(set(games)) != len(games):
        parser.error("select each game once")
    if unknown := set(games) - set(available_games()):
        parser.error(f"unknown games: {sorted(unknown)}")
    if args.players is not None and (
        args.players < 1 or len(games) != 1 or games == ("war",)
    ):
        parser.error("--players requires a positive count and a single decision game")
    rows = []
    for game in games:
        if game == "war":
            rows.append(war_baseline(args.deals, args.root_seed))
            continue
        declaration = read_game_declaration(game)
        minimum, maximum = declaration.player_bounds
        counts = (
            range(minimum, maximum + 1)
            if args.all_seat_counts else (args.players or declaration.n_players,)
        )
        for players in counts:
            peers = args.opponents
            if len(peers) == 1:
                peers = peers * (players - 1)
            config = TournamentConfig(
                game, players, args.policies, peers, args.reference, args.deals,
                args.root_seed, args.resamples, args.confidence,
                args.budget_ms, args.strict_budgets,
            )
            row = run_tournament(config, workers=args.workers)
            print(
                f"{game}/{players}: {row['episodes']} episodes, {row['paired_payoffs_sha256']}",
                flush=True,
            )
            rows.append(row)
    record = {
        "schema": 1,
        "command": ["python", "-m", "gnn_cards.bench.tournament", *argv],
        "environment": environment_manifest().to_dict(),
        "rng": SeedTree(args.root_seed).manifest() | {"domain": _EVALUATION_DOMAIN},
        "games": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
