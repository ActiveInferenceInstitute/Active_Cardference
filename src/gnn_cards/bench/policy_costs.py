"""Measure shipped policies on identical, seeded engine decision trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from gnn_cards.agents import registry
from gnn_cards.agents.rules.decision import DECISION_GAMES
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.aif.gnn_binding import GNNPOMDPAgent
from gnn_cards.api import Action, Agent, GameInfo, LegalActions, Observation
from gnn_cards.bench.policy_cost_inventory import (
    COMPLEXITY_SYMBOLS,
    policy_complexity,
    policy_inventory,
)
from gnn_cards.bench.report import canonical_json, environment_manifest
from gnn_cards.bench.tournament import DEFAULT_POLICIES, war_baseline
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.engine.legal import require_legal
from gnn_cards.games import available_games, load_game, read_game_declaration

_DOMAIN = "matched-decision-costs-v1"
_DRIVER = "rule-stochastic"
_THREAD_ENV = ("ACCELERATE_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS",
               "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@dataclass(frozen=True, slots=True)
class _Timing:
    wall_ms: float
    cpu_ms: float


def _timed[T, **P](
    operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs,
) -> tuple[T, _Timing]:
    cpu = time.thread_time_ns()
    wall = time.perf_counter_ns()
    result = operation(*args, **kwargs)
    elapsed_wall = time.perf_counter_ns() - wall
    elapsed_cpu = time.thread_time_ns() - cpu
    return result, _Timing(elapsed_wall / 1_000_000, elapsed_cpu / 1_000_000)


def _quantiles(values: Sequence[float]) -> dict[str, int | float | None]:
    if not values:
        return {"n": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}
    minimum, p50, p95, maximum = np.quantile(values, (0, 0.5, 0.95, 1), method="linear")
    return {"n": len(values), "min": float(minimum), "p50": float(p50), "p95": float(p95),
            "max": float(maximum), "mean": sum(values) / len(values)}


@dataclass(slots=True)
class _Samples:
    setup: list[_Timing] = field(default_factory=list)
    reset: list[_Timing] = field(default_factory=list)
    decision: list[_Timing] = field(default_factory=list)
    multi_action: list[_Timing] = field(default_factory=list)
    replay_commit: list[_Timing] = field(default_factory=list)
    inventory: dict[str, Any] = field(default_factory=dict)

    def record(self, game: str, name: str) -> dict[str, Any]:
        return {
            "policy": name,
            "inventory": self.inventory,
            "complexity": policy_complexity(game, name),
            "setup_wall_ms": _quantiles([sample.wall_ms for sample in self.setup]),
            "reset_wall_ms": _quantiles([sample.wall_ms for sample in self.reset]),
            "decision_wall_ms": _quantiles([sample.wall_ms for sample in self.decision]),
            "decision_cpu_ms": _quantiles([sample.cpu_ms for sample in self.decision]),
            "multi_action_decision_wall_ms": _quantiles(
                [sample.wall_ms for sample in self.multi_action]
            ),
            "replay_commit_wall_ms": _quantiles([sample.wall_ms for sample in self.replay_commit]),
        }


@dataclass(slots=True)
class _Contexts:
    samples: dict[str, _Samples] = field(
        default_factory=lambda: {name: _Samples() for name in DEFAULT_POLICIES}
    )
    counts: list[int] = field(default_factory=list)
    seat_counts: dict[int, int] = field(default_factory=dict)
    digest: Any = field(default_factory=hashlib.sha256)
    ordinal: int = 0

    def add(self, deal: int, obs: Observation, actions: tuple[Action, ...], move: Action) -> None:
        self.counts.append(len(actions))
        self.seat_counts[obs.player] = self.seat_counts.get(obs.player, 0) + 1
        self.digest.update(canonical_json((deal, obs.player, obs.visible, obs.private,
                                           obs.history, actions, move)).encode())
        self.digest.update(b"\n")


def _build(name: str, game: str, seat: int, players: int) -> Agent | GNNPOMDPAgent:
    if name == "gnn":
        return build_game_gnn_agent(game, seat=seat, players=players)
    return cast(Agent, registry.build(name))


class _SeatProbe(FirstLegalAgent):
    """Run each policy in shadow while a separate stochastic rule chooses the move."""

    def __init__(self, contexts: _Contexts, seeds: SeedTree, deal: int, measured: bool) -> None:
        super().__init__("matched-policy-cost-probe")
        self.contexts = contexts
        self.seeds = seeds
        self.deal = deal
        self.measured = measured
        self.driver = cast(Agent, registry.build(_DRIVER))
        self.policies: dict[str, Agent | GNNPOMDPAgent] = {}

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        self.driver.reset(seat, game_info, cast(np.random.Generator, rng))
        for name, samples in self.contexts.samples.items():
            agent, setup = _timed(_build, name, game_info.name, seat, game_info.n_players)
            stream = self.seeds.generator("shadow-policy", self.deal, seat, name)
            _, reset = _timed(agent.reset, seat, game_info, stream)
            self.policies[name] = agent
            if self.measured:
                samples.setup.append(setup)
                samples.reset.append(reset)
                if not samples.inventory:
                    samples.inventory = policy_inventory(agent, game_info.name)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        actual = self.driver.act(obs, legal)
        actions = legal.enabled_actions()
        offset = self.contexts.ordinal % len(DEFAULT_POLICIES)
        self.contexts.ordinal += 1
        order = DEFAULT_POLICIES[offset:] + DEFAULT_POLICIES[:offset]
        for name in order:
            self._sample(name, obs, legal, actual, len(actions))
        if self.measured:
            self.contexts.add(self.deal, obs, actions, actual)
        return actual

    def _sample(
        self, name: str, obs: Observation, legal: LegalActions, actual: Action, candidates: int,
    ) -> None:
        agent = self.policies[name]
        samples = self.contexts.samples[name]
        if isinstance(agent, GNNPOMDPAgent):
            advice, measured = _timed(agent.advise, obs, legal)
            if advice.action is None:
                raise RuntimeError("GNN did not recommend an action")
            if len(advice.legal) != candidates:
                raise RuntimeError("shipped horizon-one GNN did not score every concrete candidate")
            require_legal(advice.action, legal, seat=obs.player)
            _, commit = _timed(agent.commit_advice, advice, actual)
            if self.measured:
                samples.replay_commit.append(commit)
        else:
            proposed, measured = _timed(agent.act, obs, legal)
            require_legal(proposed, legal, seat=obs.player)
        if self.measured:
            samples.decision.append(measured)
            if candidates > 1:
                samples.multi_action.append(measured)


@dataclass(frozen=True, slots=True)
class CostConfig:
    """Independent warm-up and measured deal counts for every table configuration."""

    deals: int = 12
    warmup_deals: int = 2
    root_seed: int = 7

    def __post_init__(self) -> None:
        if self.deals < 2 or self.warmup_deals < 0 or self.root_seed < 0:
            raise ValueError("use at least two deals and nonnegative warm-up count and root seed")


def measure_game(game: str, players: int, config: CostConfig) -> dict[str, Any]:
    """Use every acting seat in every measured trajectory for one game and seat count."""
    if game not in DECISION_GAMES:
        raise ValueError(f"{game} has no policy decision workload")
    spec = load_game(game, players=players)
    seeds = SeedTree(config.root_seed).child(_DOMAIN, game, players)
    contexts = _Contexts()
    measured_deals = []
    for phase, count in (("warmup", config.warmup_deals), ("measured", config.deals)):
        contexts.ordinal = 0
        for block in range(count):
            episode = seeds.child(phase, block)
            deal = int(episode.generator("deal-key").integers(1 << 31))
            previous_contexts = len(contexts.counts)
            probes = cast(Sequence[Agent], [
                _SeatProbe(contexts, episode, deal, phase == "measured") for _ in range(players)
            ])
            engine = Orchestrator(
                spec, probes, episode, record_log=False, record_seed=False,
                stream_events=False, perfect_recall=False,
            )
            engine.play_episode(deal)
            if phase == "measured":
                measured_deals.append({"block": block, "deal_key": deal,
                                       "contexts": len(contexts.counts) - previous_contexts})
    if not contexts.counts:
        raise RuntimeError(f"{game}/{players} produced zero decision contexts")
    return {
        "game": game, "players": players, "status": "measured", "deals": config.deals,
        "warmup_deals": config.warmup_deals, "contexts": len(contexts.counts),
        "contexts_per_seat": [contexts.seat_counts.get(seat, 0) for seat in range(players)],
        "measured_deals": measured_deals,
        "context_sha256": contexts.digest.hexdigest(),
        "game_declaration_sha256": spec.digest,
        "candidate_counts": _quantiles(contexts.counts) | {
            "histogram": dict(sorted(Counter(contexts.counts).items())),
        },
        "policies": [sample.record(game, name) for name, sample in contexts.samples.items()],
    }


def _source_hashes(games: Sequence[str]) -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    paths = [package / "api.py", package / "games/__init__.py"]
    paths.extend(
        package / f"bench/{name}.py"
        for name in ("policy_costs", "policy_cost_inventory", "tournament", "report")
    )
    for folder in ("aif", "agents", "agents/rules", "engine", "core", "eval", "gnn",
                   *(f"games/{game}" for game in games)):
        paths.extend(sorted((package / folder).glob("*.py")))
    return {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def _environment() -> dict[str, Any]:
    dependencies = np.show_config(mode="dicts")["Build Dependencies"]
    return environment_manifest().to_dict() | {
        "numpy_build": {
            "blas": {key: dependencies["blas"].get(key) for key in ("name", "version")},
            "lapack": {key: dependencies["lapack"].get(key) for key in ("name", "version")},
        },
        "thread_environment": {name: os.environ.get(name) for name in _THREAD_ENV},
        "benchmark_workers": 1,
        "wall_clock": time.get_clock_info("perf_counter").implementation,
        "cpu_clock": time.get_clock_info("thread_time").implementation,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", default="all", help="comma-separated names, or all")
    seats = parser.add_mutually_exclusive_group()
    seats.add_argument("--players", type=int, help="seat count for one selected decision game")
    seats.add_argument("--all-seat-counts", action="store_true")
    parser.add_argument("--deals", type=int, default=12)
    parser.add_argument("--warmup-deals", type=int, default=2)
    parser.add_argument("--root-seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(args_list)
    available = tuple(available_games())
    games = available if args.games == "all" else tuple(
        name.strip() for name in args.games.split(",")
    )
    if len(games) != len(set(games)) or set(games) - set(available):
        parser.error("select distinct games from the installed game catalog")
    if args.players is not None and (len(games) != 1 or games == ("war",) or args.players < 1):
        parser.error("--players requires a positive count and one decision game")
    config = CostConfig(args.deals, args.warmup_deals, args.root_seed)
    rows = []
    for game in games:
        declaration = read_game_declaration(game)
        if game == "war":
            rows.append(war_baseline(config.deals, config.root_seed) | {
                "players": declaration.n_players, "contexts": 0, "policies": [],
                "candidate_counts": _quantiles([]) | {"histogram": {}},
                "automatic_complexity": "O(N + DN) worst-case time and O(N) storage for N cards "
                                        "and D front removals from lists, with cycle checks off.",
            })
            continue
        low, high = declaration.player_bounds
        counts = range(low, high + 1) if args.all_seat_counts else (
            args.players if args.players is not None else declaration.n_players,
        )
        for players in counts:
            row = measure_game(game, players, config)
            rows.append(row)
            print(f"{game}/{players}: {row['contexts']} matched decision contexts", flush=True)
    calibration = [_timed(lambda: None)[1] for _ in range(512)]
    receipt = {
        "schema": 1, "status": "ran",
        "command": ["python", "-m", "gnn_cards.bench.policy_costs", *args_list],
        "config": {"games": games, "players": args.players, "all_seat_counts": args.all_seat_counts,
                   "deals": config.deals, "warmup_deals": config.warmup_deals,
                   "root_seed": config.root_seed, "policies": DEFAULT_POLICIES, "driver": _DRIVER},
        "rng": SeedTree(config.root_seed).manifest() | {"domain": _DOMAIN},
        "environment": _environment(),
        "source_sha256": _source_hashes(games),
        "complexity_symbols": COMPLEXITY_SYMBOLS,
        "protocol": {
            "contexts": "One eager engine trajectory per deal, driven by the stochastic rule. "
                        "Every policy sees identical projections at every acting seat. "
                        "Policy timing order rotates at every decision.",
            "decision": "Time per projected decision after the independent warm-up deals. "
                        "GNN uses advise and times the forced driver-action commit separately. "
                        "Other policies use act. Shadow recommendations do not drive play.",
            "setup": "Time to construct a new policy and reset it separately per deal and seat. "
                     "Startup, seed derivation, engine, event streaming and I/O are excluded.",
            "statistics": "Empirical quantiles with linear interpolation across contexts. "
                          "Decision CPU time is for the calling thread. War uses process CPU time. "
                          "Timing is excluded from the context hash.",
            "clock_overhead": "The same timing wrapper around a no-op, without subtraction.",
        },
        "clock_overhead_wall_ms": _quantiles([sample.wall_ms for sample in calibration]),
        "clock_overhead_cpu_ms": _quantiles([sample.cpu_ms for sample in calibration]),
        "games": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
