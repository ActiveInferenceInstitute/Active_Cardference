"""Match GNN learning and neural RL checkpoints on independent engine deals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np

from gnn_cards.agents.neural import (
    FEATURE_VERSION,
    HIDDEN,
    WEIGHT_COUNT,
    NeuralPolicyAgent,
    initial_weights,
)
from gnn_cards.agents.rules.decision import DECISION_GAMES, RuleInformedAgent
from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.aif.gnn_binding import GNNPOMDPAgent
from gnn_cards.aif.learning import LearningMode
from gnn_cards.aif.model import FloatArray
from gnn_cards.api import Agent
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.robustness import crossed_interval
from gnn_cards.bench.stats import paired_bootstrap_ci
from gnn_cards.bench.study import _write_receipt
from gnn_cards.bench.tournament import _UNITS
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine import Orchestrator
from gnn_cards.games import load_game, read_game_declaration
from gnn_cards.games.loader import LoadedGame
from gnn_cards.gnn.play_documents import read_play_document

SCHEMA_VERSION = "cardference-gnn-learning-study-v1"
GENERATED_BY = "python -m gnn_cards.bench.learning_study"
FIXED = "gnn"
NEURAL = "neural-rl"
GNN_MODES: dict[str, LearningMode] = {"gnn-learn-a": "a", "gnn-learn-b": "b", "gnn-learn-ab": "ab"}
LEARNERS = (*GNN_MODES, NEURAL)
POLICIES = (FIXED, *LEARNERS)
TRAIN_DOMAIN = "gnn-learning-train-v1"
EVAL_DOMAIN = "gnn-learning-heldout-v1"
BOOTSTRAP_DOMAIN = "gnn-learning-bootstrap-v1"
PEER_TEMPERATURE = 0.22
DEFAULT_TRAINING_SEEDS = (202611091801, 202611091802, 202611091803)
DEFAULT_ROOT_SEED = 202611091900
DEFAULT_CHECKPOINTS = (0, 16, 32, 64)


@dataclass(frozen=True, slots=True)
class LearningStudyConfig:
    game: str
    training_seeds: tuple[int, ...] = DEFAULT_TRAINING_SEEDS
    checkpoints: tuple[int, ...] = DEFAULT_CHECKPOINTS
    deals: int = 32
    root_seed: int = DEFAULT_ROOT_SEED
    players: int | None = None
    resamples: int = 1000
    confidence: float = 0.95

    def __post_init__(self) -> None:
        if self.game not in DECISION_GAMES:
            raise ValueError(f"{self.game} has no player-decision learning study")
        roots = (self.root_seed, *self.training_seeds)
        if (len(roots) < 3 or len(set(roots)) != len(roots)
                or any(not 0 <= seed < 1 << 256 for seed in roots)):
            raise ValueError("choose distinct held-out and at least two 256-bit training roots")
        if (len(self.checkpoints) < 2 or self.checkpoints[0] != 0
                or tuple(sorted(set(self.checkpoints))) != self.checkpoints):
            raise ValueError("use increasing checkpoints from zero through a positive budget")
        if min(self.deals, self.resamples) < 2 or not 0 < self.confidence < 1:
            raise ValueError("use at least two deals, two resamples and a confidence in (0, 1)")
        self.player_counts()

    def player_counts(self) -> tuple[int, ...]:
        low, high = read_game_declaration(self.game).player_bounds
        if self.players is None:
            return tuple(range(low, high + 1))
        if not low <= self.players <= high:
            raise ValueError(f"{self.game} requires {low} to {high} seats")
        return (self.players,)


@dataclass(frozen=True, slots=True)
class _TrainingJob:
    config: LearningStudyConfig
    players: int
    seed: int


def _episode(game: LoadedGame, focal: Agent, seat: int, tree: SeedTree, deal: int) -> float:
    agents = [
        focal if index == seat else cast(Agent, RuleInformedAgent(temperature=PEER_TEMPERATURE))
        for index in range(game.n_players)
    ]
    result = Orchestrator(
        game, agents, tree, record_log=False, record_seed=False, stream_events=False,
        perfect_recall=False,
    ).play_episode(deal)
    if result.payoffs.keys() != set(range(game.n_players)) or not all(
        map(math.isfinite, result.payoffs.values())
    ):
        raise ValueError(f"{game.name} returned invalid payoffs for deal {deal}")
    return float(result.payoffs[seat])


def _gnn_arrays(agent: GNNPOMDPAgent) -> dict[str, Any]:
    return {name: [tensor.tolist() for tensor in getattr(agent.model, name)] for name in ("A", "B")}


def _gnn_state(agent: GNNPOMDPAgent) -> dict[str, Any]:
    return {
        **_gnn_arrays(agent),
        "C": [tensor.tolist() for tensor in agent.model.C],
        "D": [tensor.tolist() for tensor in agent.model.D],
        "E": agent.model.E.tolist(),
        "checkpoint": agent.learning_checkpoint(),
    }


def _distance(tensors: Sequence[Any], baseline: Sequence[Any]) -> float:
    return float(sum(
        np.abs(np.asarray(tensor) - np.asarray(reference)).sum()
        for tensor, reference in zip(tensors, baseline, strict=True)
    ))


def _snapshot(
    agent: GNNPOMDPAgent | NeuralPolicyAgent, baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(agent, NeuralPolicyAgent):
        weights = agent.weights.tolist()
        payload = {"weights": weights, "updates": {"neural": agent.updates}}
        initial = weights if baseline is None else baseline["snapshot"]["weights"]
        return {
            "snapshot": payload,
            "checkpoint_sha256": sha256_digest(payload),
            "inference_sha256": sha256_digest(weights),
            "updates": payload["updates"],
            "a_l1_change": None, "b_l1_change": None,
            "weight_l1_change": _distance([weights], [initial]),
        }

    checkpoint = agent.learning_checkpoint()
    if checkpoint is None:
        raise ValueError("adaptive GNN did not produce a checkpoint")
    arrays = _gnn_arrays(agent)
    initial = arrays if baseline is None else baseline["snapshot"]
    return {
        "snapshot": checkpoint,
        "checkpoint_sha256": sha256_digest(checkpoint),
        "inference_sha256": sha256_digest(arrays),
        "updates": checkpoint["updates"],
        "a_l1_change": _distance(arrays["A"], initial["A"]),
        "b_l1_change": _distance(arrays["B"], initial["B"]),
        "weight_l1_change": None,
    }


def _train(job: _TrainingJob) -> dict[str, Any]:
    config, players, seed = job.config, job.players, job.seed
    game = load_game(config.game, players=players)
    tree = SeedTree(seed).child(TRAIN_DOMAIN, config.game, players)
    agents: dict[str, GNNPOMDPAgent | NeuralPolicyAgent] = {
        key: build_game_gnn_agent(config.game, seat=0, players=players, learning=mode)
        for key, mode in GNN_MODES.items()
    }
    agents[NEURAL] = NeuralPolicyAgent(training_weights=initial_weights(tree.generator("weights")))
    initial = {key: _snapshot(agent, None) for key, agent in agents.items()}
    snapshots = [{"training_episodes": 0, "policies": initial}]
    episodes = []
    for index in range(config.checkpoints[-1]):
        seat = index % players
        episode_tree = tree.child("episode", index)
        deal = int(episode_tree.generator("deal-key").integers(1 << 31))
        episodes.append({
            "episode": index, "seat": seat, "deal_key": deal,
            "payoffs": {
                key: _episode(game, cast(Agent, agent), seat, episode_tree, deal)
                for key, agent in agents.items()
            },
        })
        if index + 1 in config.checkpoints:
            snapshots.append({
                "training_episodes": index + 1,
                "policies": {key: _snapshot(agent, initial[key]) for key, agent in agents.items()},
            })
    return {"training_seed": seed, "episodes": episodes, "checkpoints": snapshots}


@dataclass(frozen=True, slots=True)
class _EvaluationJob:
    config: LearningStudyConfig
    players: int
    block: int
    trained: tuple[dict[str, Any], ...]


def _frozen_agent(
    game: str, players: int, policy: str, record: dict[str, Any] | None = None,
) -> GNNPOMDPAgent | NeuralPolicyAgent:
    if policy == FIXED:
        return build_game_gnn_agent(game, seat=0, players=players)
    if record is None:
        raise ValueError(f"missing {policy} checkpoint")
    payload = record["snapshot"]
    if policy == NEURAL:
        return NeuralPolicyAgent(evaluation_weights=payload["weights"])
    return build_game_gnn_agent(
        game, seat=0, players=players, learning=GNN_MODES[policy], checkpoint=payload,
    )


def _frozen_state(agent: GNNPOMDPAgent | NeuralPolicyAgent) -> dict[str, Any]:
    if isinstance(agent, NeuralPolicyAgent):
        if agent.weights.flags.writeable:
            raise ValueError("neural evaluation weights must be read-only")
        return {"weights": agent.weights.tolist(), "updates": agent.updates}
    if agent.parameter_inventory()["runtime_learnable_cells"] != 0:
        raise ValueError("GNN evaluation must use a frozen checkpoint")
    return _gnn_state(agent)


def _validate_imports(
    config: LearningStudyConfig, players: int, trained: tuple[dict[str, Any], ...],
) -> None:
    """Check that frozen imports expose the exact trained A/B or weight payload."""
    for run in trained:
        for checkpoint in run["checkpoints"]:
            for policy, record in checkpoint["policies"].items():
                agent = _frozen_agent(config.game, players, policy, record)
                _frozen_state(agent)
                arrays = (agent.weights.tolist() if isinstance(agent, NeuralPolicyAgent)
                          else _gnn_arrays(agent))
                if sha256_digest(arrays) != record["inference_sha256"]:
                    raise ValueError(f"{policy} frozen import changed fitted tensors")


def _heldout(job: _EvaluationJob) -> dict[str, Any]:
    config, players = job.config, job.players
    game = load_game(config.game, players=players)
    tree = SeedTree(config.root_seed).child(EVAL_DOMAIN, config.game, players, job.block)
    deal = int(tree.generator("deal-key").integers(1 << 31))
    cache: dict[tuple[str, str], list[float]] = {}
    freezes = []

    def run(
        family: str, key: str, agent_factory: Callable[[], GNNPOMDPAgent | NeuralPolicyAgent],
    ) -> list[float]:
        # Equal tensors in one family induce identical seat policies with the
        # same deal and agent streams. Replay once and retain each logical row.
        identity = (family, key)
        if identity not in cache:
            agent = agent_factory()
            before = sha256_digest(_frozen_state(agent))
            scores = [_episode(game, cast(Agent, agent), seat, tree, deal)
                      for seat in range(players)]
            after = sha256_digest(_frozen_state(agent))
            if before != after:
                raise ValueError(f"{family} checkpoint changed during held-out evaluation")
            freezes.append({"family": family, "inference_sha256": key, "before": before,
                            "after": after})
            cache[identity] = scores
        return cache[identity]

    fixed = build_game_gnn_agent(config.game, seat=0, players=players)
    scores = run("gnn", sha256_digest(_gnn_arrays(fixed)), lambda: fixed)
    payoffs = []
    for training_run in job.trained:
        rows = []
        for checkpoint in training_run["checkpoints"]:
            arms = []
            for policy in LEARNERS:
                record = checkpoint["policies"][policy]
                arms.append(run(
                    NEURAL if policy == NEURAL else "gnn", record["inference_sha256"],
                    partial(_frozen_agent, config.game, players, policy, record),
                ))
            rows.append(arms)
        payoffs.append(rows)

    return {
        "block": job.block, "deal_key": deal, "fixed": scores, "checkpoint_payoffs": payoffs,
        "engine_episodes": len(cache) * players, "freeze_checks": freezes,
    }


def _curves(
    config: LearningStudyConfig, players: int, trained: tuple[dict[str, Any], ...],
    blocks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    tree = SeedTree(config.root_seed).child(BOOTSTRAP_DOMAIN, config.game, players)
    fixed = np.asarray([block["fixed"] for block in blocks], dtype=np.float64).mean(axis=-1)
    # Raw [deal, seed, checkpoint, learner, seat] becomes [seed, deal, checkpoint, learner].
    learned = np.asarray(
        [block["checkpoint_payoffs"] for block in blocks], dtype=np.float64,
    ).mean(axis=-1).swapaxes(0, 1)

    def deal_interval(values: FloatArray, *key: str | int) -> dict[str, Any]:
        return asdict(paired_bootstrap_ci(
            values.tolist(), rng=tree.generator(*key), resamples=config.resamples,
            confidence=config.confidence,
        ))

    def crossed(values: FloatArray, *key: str | int) -> dict[str, Any]:
        return asdict(crossed_interval(
            values, rng=tree.generator(*key), resamples=config.resamples,
            confidence=config.confidence,
        ))

    baseline = deal_interval(fixed, FIXED, "score")
    zero = deal_interval(np.zeros_like(fixed), FIXED, "contrast")
    points = []
    for index, budget in enumerate(config.checkpoints):
        points.append({
            "policy": FIXED, "training_episodes": budget, "score": baseline,
            "vs_fixed": zero, "vs_initial": zero, "replicates": [],
        })
        for arm, policy in enumerate(LEARNERS):
            values = learned[:, :, index, arm]
            contrasts = {
                "score": values, "vs_fixed": values - fixed,
                "vs_initial": values - learned[:, :, 0, arm],
            }
            replicates = []
            for row, run in enumerate(trained):
                seed = run["training_seed"]
                snapshot = run["checkpoints"][index]["policies"][policy]
                replicates.append({
                    "training_seed": seed,
                    **{name: deal_interval(data[row], policy, budget, seed, name)
                       for name, data in contrasts.items()},
                    **{name: value for name, value in snapshot.items() if name != "snapshot"},
                })
            points.append({
                "policy": policy, "training_episodes": budget,
                **{name: crossed(data, policy, budget, name) for name, data in contrasts.items()},
                "replicates": replicates,
            })
    return points


def _inventory(config: LearningStudyConfig, players: int) -> list[dict[str, Any]]:
    gnn_source = hashlib.sha256(read_play_document(config.game)).hexdigest()
    model_rows = []
    for policy in (FIXED, *GNN_MODES):
        agent = build_game_gnn_agent(
            config.game, seat=0, players=players, learning=GNN_MODES.get(policy, "fixed"),
        )
        inventory = agent.parameter_inventory()
        arrays = {
            "A": agent.model.A, "B": agent.model.B, "C": agent.model.C,
            "D": agent.model.D, "E": (agent.model.E,),
        }
        model_rows.append({
            "policy": policy, "stored_tensor_cells": inventory["stored_tensor_cells"],
            "fixed_tensor_cells": inventory["fixed_tensor_cells"],
            "learnable_tensor_cells": inventory["learnable_tensor_cells"],
            "learnable_degrees_of_freedom": inventory["learnable_dof"],
            "trainable_parameters": inventory["learnable_tensor_cells"],
            "training_runtime_trainable_parameters": inventory["runtime_learnable_cells"],
            "runtime_trainable_parameters": 0,
            "parameters": [
                {"name": family, "shapes": [list(tensor.shape) for tensor in arrays[family]],
                 "elements": counts["stored_tensor_cells"], "dtype": "float64",
                 "bytes": 8 * counts["stored_tensor_cells"], **counts}
                for family, counts in inventory["families"].items()
            ],
            "provenance": {"type": "GNN play document", "document_sha256": gnn_source},
        })
    width = WEIGHT_COUNT // HIDDEN - 2
    model_rows.append({
        "policy": NEURAL, "stored_tensor_cells": WEIGHT_COUNT, "fixed_tensor_cells": 0,
        "learnable_tensor_cells": WEIGHT_COUNT, "learnable_degrees_of_freedom": WEIGHT_COUNT,
        "trainable_parameters": WEIGHT_COUNT,
        "training_runtime_trainable_parameters": WEIGHT_COUNT, "runtime_trainable_parameters": 0,
        "parameters": [
            {"name": name, "shapes": [shape], "elements": cells, "dtype": "float64",
             "bytes": 8 * cells, "stored_tensor_cells": cells, "fixed_tensor_cells": 0,
             "learnable_tensor_cells": cells, "learnable_dof": cells,
             "runtime_learnable_cells": cells}
            for name, shape, cells in (
                ("input weights", [width, HIDDEN], width * HIDDEN),
                ("hidden bias", [HIDDEN], HIDDEN), ("output weights", [HIDDEN], HIDDEN),
            )
        ],
        "provenance": {"type": "episodic REINFORCE", "feature_version": FEATURE_VERSION},
    })
    return [{"game": config.game, "players": players, **row} for row in model_rows]


def _verify_fit(
    config: LearningStudyConfig, players: int, trained: tuple[dict[str, Any], ...],
    blocks: list[dict[str, Any]],
) -> None:
    fixed = build_game_gnn_agent(config.game, seat=0, players=players)
    baseline = sha256_digest(_gnn_arrays(fixed))
    training_roots = {
        SeedTree(run["training_seed"]).child(
            TRAIN_DOMAIN, config.game, players, "episode", episode["episode"],
        ).root_seed
        for run in trained for episode in run["episodes"]
    }
    evaluation_roots = {
        SeedTree(config.root_seed).child(
            EVAL_DOMAIN, config.game, players, block["block"],
        ).root_seed
        for block in blocks
    }
    if training_roots & evaluation_roots or len(evaluation_roots) != config.deals:
        raise ValueError("training and held-out streams must be distinct")
    if len(training_roots) != len(trained) * config.checkpoints[-1]:
        raise ValueError("training replicates must use distinct engine streams")
    for run in trained:
        first, *later = run["checkpoints"]
        if any(first["policies"][policy]["inference_sha256"] != baseline for policy in GNN_MODES):
            raise ValueError("an adaptive GNN changed the fixed prior before training")
        for checkpoint in later:
            for policy, record in checkpoint["policies"].items():
                if policy != NEURAL and (
                    ("a" not in GNN_MODES[policy] and record["a_l1_change"] != 0)
                    or ("b" not in GNN_MODES[policy] and record["b_l1_change"] != 0)
                ):
                    raise ValueError(f"{policy} changed an unselected parameter family")
        final = later[-1]["policies"]
        for policy, mode in GNN_MODES.items():
            if any(final[policy][f"{family}_l1_change"] <= 0 for family in mode):
                raise ValueError(
                    f"{config.game} ({players} seats), seed {run['training_seed']}: "
                    f"{policy} did not move every selected family"
                )
        if final[NEURAL]["weight_l1_change"] <= 0:
            raise ValueError(
                f"{config.game} ({players} seats), seed {run['training_seed']}: "
                "neural weights did not move"
            )


def _verify_matching(
    config: LearningStudyConfig, players: int, trained: Sequence[dict[str, Any]],
    blocks: Sequence[dict[str, Any]],
) -> None:
    """Recompute what makes two held-out rows comparable, from the evidence alone.

    Every block must carry the deal its own seed address derives, one payoff per
    focal seat for the fixed profile and for each training seed, checkpoint and
    learner, and equal payoffs wherever two rows name the same frozen policy.
    """
    shape = (len(config.training_seeds), len(config.checkpoints), len(LEARNERS), players)
    fixed_identity = None
    for block in blocks:
        tree = SeedTree(config.root_seed).child(EVAL_DOMAIN, config.game, players, block["block"])
        if block["deal_key"] != int(tree.generator("deal-key").integers(1 << 31)):
            raise ValueError("a held-out block does not carry its addressed deal")
        fixed = block["fixed"]
        payoffs = np.asarray(block["checkpoint_payoffs"], dtype=np.float64)
        if len(fixed) != players or payoffs.shape != shape or not np.isfinite(payoffs).all():
            raise ValueError("a held-out block lacks a payoff for a focal seat or comparison")
        seen: dict[tuple[str, str], list[float]] = {}
        for run, by_checkpoint in zip(trained, block["checkpoint_payoffs"], strict=True):
            for checkpoint, by_learner in zip(run["checkpoints"], by_checkpoint, strict=True):
                for policy, row in zip(LEARNERS, by_learner, strict=True):
                    record = checkpoint["policies"][policy]
                    family = NEURAL if policy == NEURAL else FIXED
                    identity = (family, record["inference_sha256"])
                    if seen.setdefault(identity, row) != row:
                        raise ValueError("one frozen policy has two payoffs on the same deal")
                    if policy != NEURAL and checkpoint["training_episodes"] == 0:
                        fixed_identity = identity
        if fixed_identity is None or seen[fixed_identity] != fixed:
            raise ValueError("the untrained GNN variants and the fixed profile differ on a deal")


_SOURCE_FILES = (
    "agents/neural.py", "agents/trivial.py", "api.py", "spec.py",
    "bench/learning_study.py", "bench/report.py", "bench/robustness.py", "bench/stats.py",
    "bench/study.py", "bench/tournament.py",
)
_SOURCE_PACKAGES = ("agents/rules", "aif", "core", "decks", "engine", "eval", "gnn")


def _sources(game: str) -> dict[str, str]:
    """Hash every packaged file that can change a training or held-out payoff.

    Whole packages are bound instead of a hand-kept module list, so a module
    added to one of them is covered without editing this function. Bind the
    shared game modules and the focal game's own directory.
    """
    package = Path(__file__).resolve().parents[1]
    paths = {package / name for name in _SOURCE_FILES}
    paths.update((package / "games").glob("*.py"))
    for directory in (*_SOURCE_PACKAGES, f"games/{game}"):
        paths.update(
            path for path in (package / directory).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
            and path.suffix not in {".pyc", ".md"}
        )
    return {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def _config_payload(config: LearningStudyConfig) -> dict[str, Any]:
    return {
        **asdict(config), "training_seeds": list(config.training_seeds),
        "checkpoints": list(config.checkpoints), "policies": list(POLICIES),
        "peer": "rule-stochastic", "peer_temperature": PEER_TEMPERATURE,
        "train_domain": TRAIN_DOMAIN, "heldout_domain": EVAL_DOMAIN,
        "bootstrap_domain": BOOTSTRAP_DOMAIN,
        "seat_rotation": "training cycles focal seats; held-out deals replay all focal seats",
    }


def _summary(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    n_configs = len(rows)
    n_seeds = len(config["training_seeds"])
    n_checkpoints = len(config["checkpoints"])
    blocks = [block for row in rows for block in row["blocks"]]
    return {
        "games": len({row["game"] for row in rows}), "configurations": n_configs,
        "training_replicates": n_seeds, "checkpoint_count": n_checkpoints,
        "training_episodes": n_configs * n_seeds * config["checkpoints"][-1] * len(LEARNERS),
        "heldout_deals_per_configuration": config["deals"], "heldout_blocks": len(blocks),
        "heldout_episodes": sum(block["engine_episodes"] for block in blocks),
        "heldout_logical_episodes": sum(
            len(row["blocks"]) * row["players"] * (1 + n_seeds * n_checkpoints * len(LEARNERS))
            for row in rows
        ),
        "heldout_freeze_checks": sum(len(block["freeze_checks"]) for block in blocks),
    }


def _raw(
    config: dict[str, Any], rows: list[dict[str, Any]], provenance: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION, "generated_by": GENERATED_BY, "config": config,
        "provenance": provenance,
        "checkpoint_payoff_axes": ["training_seed", "training_episodes", "learner", "focal_seat"],
        "learner_order": list(LEARNERS), "configurations": rows,
    }


def _receipt(
    raw: dict[str, Any], curves: list[dict[str, Any]], models: list[dict[str, Any]],
) -> dict[str, Any]:
    config = raw["config"]
    checks = (
        "distinct training roots and held-out streams",
        "equal real-engine training budgets for the four learners",
        "GNN checkpoint zero matches the fixed declared A and B",
        "every selected GNN parameter family and neural weight vector moved",
        "unselected GNN parameter families remained fixed",
        "frozen imports preserved fitted tensors and held-out play did not update parameters",
        "focal seats and held-out deals are matched across comparisons",
    )
    return {
        "schema_version": SCHEMA_VERSION, "generated_by": GENERATED_BY,
        "root_seed": config["root_seed"], "bit_generator": "PCG64DXSM",
        "config": config, "summary": _summary(raw["configurations"], config),
        "provenance": raw["provenance"], "ordered_blocks_sha256": sha256_digest(raw),
        "checks": {"acceptance": [{"rule": rule, "passed": True} for rule in checks]},
        "curves": curves, "models": models,
    }


def run_learning_study(
    config: LearningStudyConfig, *, workers: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a compact learning receipt and ordered training/evaluation evidence."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        return _run(config, None)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return _run(config, pool)


def _run(
    config: LearningStudyConfig, pool: ProcessPoolExecutor | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    curves, models, raw_rows = [], [], []
    for players in config.player_counts():
        jobs = [_TrainingJob(config, players, seed) for seed in config.training_seeds]
        trained = tuple(map(_train, jobs) if pool is None else pool.map(_train, jobs))
        _validate_imports(config, players, trained)
        eval_jobs = [
            _EvaluationJob(config, players, block, trained) for block in range(config.deals)
        ]
        blocks = list(map(_heldout, eval_jobs) if pool is None else pool.map(_heldout, eval_jobs))
        _verify_fit(config, players, trained, blocks)
        _verify_matching(config, players, trained, blocks)
        curves.append({
            "game": config.game, "players": players, "outcome_units": _UNITS[config.game],
            "heldout_deals": config.deals, "points": _curves(config, players, trained, blocks),
        })
        models.extend(_inventory(config, players))
        raw_rows.append({
            "game": config.game, "players": players, "training": list(trained), "blocks": blocks,
        })
    document_sha = hashlib.sha256(read_play_document(config.game)).hexdigest()
    provenance = {
        "engine_sources": {config.game: _sources(config.game)},
        "play_documents": {config.game: document_sha},
        "numpy": np.__version__,
    }
    raw = _raw(_config_payload(config), raw_rows, provenance)
    return _receipt(raw, curves, models), raw


def combine_shards(
    shards: Sequence[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify ordered evidence bindings and merge disjoint matching shards."""
    if not shards:
        raise ValueError("at least one shard is required")
    config = {key: value for key, value in shards[0][0]["config"].items()
              if key not in {"game", "players"}}
    numpy_version = shards[0][0]["provenance"]["numpy"]
    sources: dict[str, Any] = {}
    documents: dict[str, Any] = {}
    configurations: dict[tuple[str, int], dict[str, Any]] = {}
    curves, models = [], []
    for compact, raw in shards:
        if compact["schema_version"] != SCHEMA_VERSION or raw["schema_version"] != SCHEMA_VERSION:
            raise ValueError("learning shard schema does not match")
        if sha256_digest(raw) != compact["ordered_blocks_sha256"]:
            raise ValueError("learning shard raw evidence digest does not match")
        if compact["config"] != raw["config"] or compact["provenance"] != raw["provenance"]:
            raise ValueError("learning shard metadata does not match its raw evidence")
        if config != {key: value for key, value in compact["config"].items()
                      if key not in {"game", "players"}}:
            raise ValueError("learning shard configurations differ")
        if compact["provenance"]["numpy"] != numpy_version:
            raise ValueError("learning shard NumPy versions differ")
        if not all(item["passed"] for item in compact["checks"]["acceptance"]):
            raise ValueError("learning shard failed an acceptance check")
        for destination, key in ((sources, "engine_sources"), (documents, "play_documents")):
            for game, identity in compact["provenance"][key].items():
                if destination.setdefault(game, identity) != identity:
                    raise ValueError(f"learning shard {game} {key} differ")
        for row in raw["configurations"]:
            identity = (row["game"], row["players"])
            if identity in configurations:
                raise ValueError(f"duplicate learning shard configuration {identity}")
            configurations[identity] = row
        curves.extend(compact["curves"])
        models.extend(compact["models"])

    provenance = {"engine_sources": sources, "play_documents": documents, "numpy": numpy_version}
    identities = sorted(configurations)
    curves.sort(key=lambda row: (row["game"], row["players"]))
    if [(row["game"], row["players"]) for row in curves] != identities:
        raise ValueError("learning shard curves do not cover the raw configurations exactly once")
    policy_rank = {policy: index for index, policy in enumerate(POLICIES)}
    models.sort(key=lambda row: (row["game"], row["players"], policy_rank[row["policy"]]))
    expected_models = [
        (game, players, policy) for game, players in identities for policy in POLICIES
    ]
    if [(row["game"], row["players"], row["policy"]) for row in models] != expected_models:
        raise ValueError("learning shard inventory does not cover all configuration policies")
    raw = _raw(config, [configurations[identity] for identity in identities], provenance)
    return _receipt(raw, curves, models), raw


def _ints(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("provide comma-separated integers") from exc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--game", choices=sorted(DECISION_GAMES))
    selection.add_argument("--combine", nargs="+", type=Path, metavar="RECEIPT")
    parser.add_argument("--raw-shards", nargs="+", type=Path, metavar="RAW")
    parser.add_argument("--players", type=int)
    parser.add_argument("--training-seeds", type=_ints, default=DEFAULT_TRAINING_SEEDS)
    parser.add_argument("--checkpoints", type=_ints, default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--deals", type=int, default=32)
    parser.add_argument("--root-seed", type=int, default=DEFAULT_ROOT_SEED)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw-out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.resolve() == args.raw_out.resolve():
        parser.error("--out and --raw-out must be different files")
    if args.combine:
        if not args.raw_shards or len(args.combine) != len(args.raw_shards):
            parser.error("provide one --raw-shards path for each --combine receipt")
        shards = [(json.loads(receipt.read_text()), json.loads(raw.read_text()))
                  for receipt, raw in zip(args.combine, args.raw_shards, strict=True)]
        compact, raw = combine_shards(shards)
    else:
        config = LearningStudyConfig(
            args.game, training_seeds=args.training_seeds, checkpoints=args.checkpoints,
            deals=args.deals, root_seed=args.root_seed, players=args.players,
            resamples=args.resamples,
        )
        compact, raw = run_learning_study(config, workers=args.workers)
    _write_receipt(args.raw_out, raw)
    _write_receipt(args.out, compact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
