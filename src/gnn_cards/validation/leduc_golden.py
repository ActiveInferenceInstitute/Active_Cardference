"""The Leduc golden record (handoff §11.9).

Two independent numbers are recorded here:

- the game value and exploitability of the average strategy that the validation
  oracle in :mod:`gnn_cards.validation.reference_solvers` reaches with CFR+,
  which builds its own tree and never imports the engine;
- a Monte Carlo estimate of the same value, produced by playing that average
  strategy through the game's *rule core* over ``samples`` deals from the
  record's seed, plus an exact engine-versus-rule-core comparison over
  deterministic profiles on the first deals of that seed.

Leduc's solve is the expensive half (about 25 s at 2000 iterations), so the
record is committed and ``--check`` reproduces it; the test that rebuilds it is
marked ``slow`` while the estimate and the comparison halves stay cheap.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import decode, load_game
from gnn_cards.games.leduc import rules as leduc
from gnn_cards.games.leduc.rules import Policy
from gnn_cards.validation.golden import GOLDEN_DIR, parse_record_args, write_record
from gnn_cards.validation.reference_solvers import SolverResult, leduc_solution

__all__ = [
    "DEFAULT_ITERATIONS",
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "ENGINE_DEALS",
    "GOLDEN_PATH",
    "RECORD_NAME",
    "build_record",
    "main",
    "summarise",
]

RECORD_NAME: Final[str] = "leduc-exploitability"
GOLDEN_PATH: Final[Path] = GOLDEN_DIR / "leduc.json"
DEFAULT_SEED: Final[int] = 20261102
DEFAULT_SAMPLES: Final[int] = 20_000
DEFAULT_ITERATIONS: Final[int] = 2_000
ENGINE_DEALS: Final[int] = 8

#: CFR+ at 2000 iterations is comfortably inside this; the bound is a regression
#: bound on the oracle, not a claim about the game.
_MAX_EXPLOITABILITY: Final[float] = 1e-3
#: The Monte Carlo bound is three standard errors of the estimate.
_ESTIMATE_SIGMAS: Final[float] = 3.0
#: A flat tail in the per-iteration value trace is the convergence witness.
_MAX_TAIL_SPAN: Final[float] = 0.05


def _sample(weights: Sequence[float], rng: np.random.Generator) -> int:
    """Draw one index from a probability vector using the deal's own stream."""
    draw = float(rng.random())
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += float(weight)
        if draw < cumulative:
            return index
    return len(weights) - 1


def _deal(deck: DeckSpec, registry: CRNRegistry, deal_id: int) -> tuple[int, int, int]:
    """Return ``(seat 0 card, seat 1 card, board)`` as the engine deals them.

    Setup shuffles the deck zone and deals from its top, and a stack's top is its
    *last* element: seat 0 takes the last card, seat 1 the one before it, and the
    board the one before that.
    """
    shuffled = list(fisher_yates([int(card) for card in deck.instances()], registry.deck(deal_id)))
    return shuffled[5], shuffled[4], shuffled[3]


class _FixedProfile:
    """A deterministic seat policy: a preferred action, else the first legal one."""

    def __init__(self, preferred: str | None) -> None:
        self.preferred = preferred

    def __call__(self, node_id: int, history: tuple[str, ...]) -> str:
        del history
        names = leduc.actions(node_id)
        if self.preferred is not None and self.preferred in names:
            return self.preferred
        return names[0]


def _folds_in_round_two(node_id: int, history: tuple[str, ...]) -> str:
    """Fold a bet in round 2, check or call in round 1: a late fold, reachable."""
    del history
    names = leduc.actions(node_id)
    if leduc.FOLD in names and leduc.round_of(node_id) == 2:
        return leduc.FOLD
    if leduc.CHECK in names:
        return leduc.CHECK
    return leduc.CALL


def _policy(spec: Policy | str | None) -> Policy:
    """Return the rule-core policy a profile's seat plays."""
    return _FixedProfile(spec) if spec is None or isinstance(spec, str) else spec


def _policy_name(spec: Policy | str | None) -> str:
    """Return the name a profile's seat is reported under."""
    if spec is None:
        return "first-legal"
    if isinstance(spec, str):
        return spec
    return getattr(spec, "__name__", repr(spec)).lstrip("_")


class _PolicyAgent:
    """Drives the engine with the very policy object the rule core plays.

    The rule core calls a policy with ``(node id, the current round's history)``;
    this agent reproduces exactly that call from its observation, so the two
    paths run the identical decision rule instead of two implementations of it.
    """

    compute_budget = ComputeBudget(wall_ms=None)

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        del game_info, rng
        self.seat = seat

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        del legal
        node = int(obs.visible["node"])
        return self.policy(node, leduc.history(node))

    def observe(self, event: PublicOrPrivateEvent) -> None:
        del event

    def end_episode(self, payoff: float) -> None:
        del payoff

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        """The engine check decides one seat at a time; there is no batch path."""
        del obs, legal_mask
        raise NotImplementedError("_PolicyAgent has no batch_act; call act per observation")


#: One deterministic profile per line the engine check should reach. ``None`` is
#: "first legal action"; a name is a preferred action with the first legal action
#: as the fallback; a callable is a policy the rule core can also play.
_PROFILES: Final[tuple[tuple[str, Policy | str | None, Policy | str | None], ...]] = (
    ("check-check", None, None),
    ("bet-fold", "bet", "fold"),
    ("bet-raise-fold", "bet", "raise"),
    ("bet-call", "bet", "call"),
    ("check-bet-call", "call", "bet"),
    ("bet-call-fold-round-2", "bet", _folds_in_round_two),
)


def _equilibrium_policy(
    strategy: Mapping[tuple[object, ...], tuple[float, ...]],
    seat: int,
    own: str,
    board: str | None,
    rng: np.random.Generator,
) -> leduc.Policy:
    """Return one seat's policy: sample the oracle's average strategy."""

    def policy(node_id: int, history: tuple[str, ...]) -> str:
        del history
        node = leduc.NODES[node_id]
        key = (
            seat,
            own,
            board if node.round == 2 else None,
            node.round,
            leduc.symbols(node.path),
            leduc.symbols(node.history),
        )
        weights = strategy[key]
        names = leduc.actions(node_id)
        if len(weights) != len(names):
            raise ValueError(
                f"the oracle offers {len(weights)} actions at {key}, "
                f"the game's table has {len(names)}"
            )
        return names[_sample(weights, rng)]

    return policy


def summarise(
    lines: Sequence[leduc.Line],
    payoffs: Sequence[float],
    *,
    cards: Sequence[tuple[int, int, int]],
    oracle_value: float,
    ranks: Mapping[int, int],
) -> dict[str, Any]:
    """Return the estimate, its error, and how the sample ended."""
    if not payoffs:
        raise ValueError("payoffs must not be empty")
    if not (len(payoffs) == len(lines) == len(cards)):
        raise ValueError("one payoff and one deal per line is required")
    count = len(payoffs)
    mean = sum(payoffs) / count
    if count > 1:
        variance = sum((value - mean) ** 2 for value in payoffs) / (count - 1)
        standard_error = (variance / count) ** 0.5
    else:
        standard_error = 0.0
    fold_rounds = {1: 0, 2: 0}
    showdowns = 0
    paired = 0
    ties = 0
    for line, deal in zip(lines, cards, strict=True):
        node = leduc.NODES[line.node]
        if node.kind == "fold":
            fold_rounds[node.round] += 1
            continue
        showdowns += 1
        board_rank = ranks[deal[2]]
        if ranks[deal[0]] == board_rank or ranks[deal[1]] == board_rank:
            paired += 1
        if line.seat_zero_payoff == 0.0:
            ties += 1
    return {
        "samples": count,
        "mean_payoff_seat_zero": round(mean, 6),
        "standard_error": round(standard_error, 6),
        "oracle_value": oracle_value,
        "estimate_error": round(mean - oracle_value, 6),
        "z_score": round((mean - oracle_value) / standard_error, 4) if standard_error else None,
        "endings": {
            "fold": fold_rounds[1] + fold_rounds[2],
            "showdown": showdowns,
        },
        "fold_rounds": {"1": fold_rounds[1], "2": fold_rounds[2]},
        "paired_showdowns": paired,
        "ties": ties,
        "seat_zero_win_rate": round(sum(1 for value in payoffs if value > 0) / count, 6),
    }


def _example(
    deck: DeckSpec,
    deal: tuple[int, int, int],
    line: leduc.Line,
) -> dict[str, Any]:
    """Return the first deal of the sample with symbolic cards."""
    node = leduc.NODES[line.node]
    return {
        "deal_id": 0,
        "cards": {
            "seat_0": decode.card_attributes(deck, deal[0]),
            "seat_1": decode.card_attributes(deck, deal[1]),
        },
        "board": decode.card_attributes(deck, deal[2]),
        "line": list(line.history),
        "node": line.node,
        "ending": node.kind,
        "round": node.round,
        "contributions": list(node.contributions),
        "seat_zero_payoff": line.seat_zero_payoff,
    }


def _engine_check(seed: int, deals: int) -> dict[str, Any]:
    """Play ``deals`` hands through the engine and the rule core, same seed."""
    if deals < 1:
        raise ValueError("deals must be positive")
    game = load_game("leduc")
    deck = load_deck(game.deck)
    ranks = leduc.rank_keys(deck)
    registry = CRNRegistry(SeedTree(seed))
    profiles: dict[str, Any] = {}
    for name, seat_zero, seat_one in _PROFILES:
        engine_payoffs: list[dict[str, float]] = []
        core_payoffs: list[dict[str, float]] = []
        engine_nodes: list[int] = []
        core_nodes: list[int] = []
        rounds: list[int] = []
        revealed: list[bool] = []
        policy_zero = _policy(seat_zero)
        policy_one = _policy(seat_one)
        for deal_id in range(deals):
            deal = _deal(deck, registry, deal_id)
            cards, board = deal[:2], deal[2]
            line = leduc.play_out(cards, board, policy_zero, policy_one, ranks)
            orchestrator = Orchestrator(
                game,
                [_PolicyAgent(policy_zero), _PolicyAgent(policy_one)],
                SeedTree(seed),
                stream_events=False,
            )
            result, state, _ = orchestrator.run_episode(deal_id)
            engine = {
                f"seat_{seat}": float(value) for seat, value in sorted(result.payoffs.items())
            }
            core = {
                "seat_0": line.seat_zero_payoff,
                "seat_1": -line.seat_zero_payoff,
            }
            engine_payoffs.append(engine)
            core_payoffs.append(core)
            engine_nodes.append(int(state.counters.get("node", -1)))
            core_nodes.append(line.node)
            rounds.append(leduc.round_of(line.node))
            revealed.append(board in state.face_up)
        profiles[name] = {
            "policy": {"seat_0": _policy_name(seat_zero), "seat_1": _policy_name(seat_one)},
            "terminal_nodes": sorted(set(engine_nodes)),
            "terminal_rounds": rounds,
            "engine_payoffs": engine_payoffs,
            "rule_core_payoffs": core_payoffs,
            "board_revealed": revealed,
            "reveal_matches_round": all(
                shown == (round_ == 2)
                for shown, round_ in zip(revealed, rounds, strict=True)
            ),
            "agree": all(
                engine == core and node == core_node
                for engine, core, node, core_node in zip(
                    engine_payoffs, core_payoffs, engine_nodes, core_nodes, strict=True
                )
            ),
        }
    return {
        "deals": deals,
        "profiles": profiles,
        "terminals": sorted(
            {node for profile in profiles.values() for node in profile["terminal_nodes"]}
        ),
        "agree": all(profile["agree"] for profile in profiles.values()),
    }


def _oracle(iterations: int) -> SolverResult:
    """Solve Leduc with the independent oracle."""
    return leduc_solution(iterations)


def build_record(
    *,
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    iterations: int = DEFAULT_ITERATIONS,
) -> dict[str, Any]:
    """Play ``samples`` deals of the equilibrium strategy and return the record."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if iterations < 1:
        raise ValueError("iterations must be positive")
    deck = load_deck("leduc6")
    ranks = leduc.rank_keys(deck)
    registry = CRNRegistry(SeedTree(seed))
    solution = _oracle(iterations)
    lines: list[leduc.Line] = []
    payoffs: list[float] = []
    deals: list[tuple[int, int, int]] = []
    for deal_id in range(samples):
        deal = _deal(deck, registry, deal_id)
        labels = tuple(str(decode.card_attributes(deck, card)["rank"]) for card in deal)
        line = leduc.play_out(
            deal[:2],
            deal[2],
            _equilibrium_policy(
                solution.strategy, 0, labels[0], labels[2], registry.agent(deal_id, 0)
            ),
            _equilibrium_policy(
                solution.strategy, 1, labels[1], labels[2], registry.agent(deal_id, 1)
            ),
            ranks,
        )
        lines.append(line)
        payoffs.append(line.seat_zero_payoff)
        deals.append(deal)
    summary = summarise(
        lines, payoffs, cards=deals, oracle_value=solution.game_value, ranks=ranks
    )
    engine_check = _engine_check(seed, ENGINE_DEALS)
    tail = solution.history[-max(1, len(solution.history) // 10) :]
    return {
        "record": RECORD_NAME,
        "spec": "handoff §11.9 (Leduc exploitability under CFR+)",
        "game": "leduc",
        "deck": "leduc6",
        "generated_by": (
            "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.leduc_golden "
            f"--seed {seed} --samples {samples} --iterations {iterations}"
        ),
        "root_seed": seed,
        "bit_generator": SeedTree(seed).manifest()["bit_generator"],
        "rules": dict(leduc.LEDUC_RULES)
        | {
            "action_tables": {
                "opening": list(leduc.actions(0)),
                "facing_bet": list(leduc.actions(leduc.NODE_INDEX[(1, (), ("bet",))])),
                "facing_bet_capped": list(
                    leduc.actions(leduc.NODE_INDEX[(1, (), ("bet", "raise"))])
                ),
            },
            "oracle_symbols": dict(leduc.ORACLE_SYMBOL),
            "nodes": len(leduc.NODES),
            "terminals": len(leduc.TERMINAL),
        },
        "oracle": {
            "source": "gnn_cards.validation.reference_solvers.leduc_solution",
            "algorithm": "alternating CFR+ with linear averaging, exact chance enumeration",
            "iterations": solution.iterations,
            "game_value": solution.game_value,
            "exploitability": solution.exploitability,
            "value_trace": {
                "first": solution.history[0],
                "last": solution.history[-1],
                "tail_mean": sum(tail) / len(tail),
                "tail_span": max(tail) - min(tail),
            },
        },
        "strategy": {
            "description": "average strategy of the oracle, sampled per deal",
            "entries": len(solution.strategy),
        },
        "summary": summary,
        "checks": _checks(solution, summary, engine_check),
        "example": _example(deck, deals[0], lines[0]),
        "engine_check": engine_check,
        "references": [
            "Southey et al. (2005), Bayes' bluff: opponent modelling in poker, "
            "UAI 2005 (the Leduc benchmark)",
            "Neller & Lanctot (2013), An introduction to counterfactual regret "
            "minimization, Proc. of the 2013 Summer Computer Simulation Conference",
        ],
        "notes": [
            "The game value is player 1's expected payoff under the average "
            "strategy, not an exact game value: Leduc has no published closed "
            "form, so the record reports the oracle's value with its "
            "exploitability, and the estimate is compared against that value.",
            "The estimate plays the oracle's average strategy through the rule "
            "core with per-deal CRN streams, so it is reproducible from the seed "
            "alone; the bound is three standard errors, a regression bound.",
            "The engine check is exact: one policy object drives both paths (the "
            "engine side calls it with the same node and current-round history "
            "the rule core does), so payoffs and terminal nodes must agree hand "
            "for hand. The six profiles reach round-1 folds, a round-1 raise, "
            "round-2 showdowns and a round-2 fold, and the board is face up "
            "exactly when the hand reached round 2.",
        ],
    }


def _checks(
    solution: SolverResult, summary: dict[str, Any], engine: dict[str, Any]
) -> dict[str, Any]:
    """Return the acceptance rules with their observed outcome."""
    estimate = float(summary["mean_payoff_seat_zero"])
    standard_error = float(summary["standard_error"])
    bound = _ESTIMATE_SIGMAS * standard_error
    estimate_error = abs(estimate - float(summary["oracle_value"]))
    tail = solution.history[-max(1, len(solution.history) // 10) :]
    tail_span = max(tail) - min(tail)
    return {
        "acceptance": [
            {
                "rule": f"oracle exploitability <= {_MAX_EXPLOITABILITY}",
                "observed": solution.exploitability,
                "passed": solution.exploitability <= _MAX_EXPLOITABILITY,
            },
            {
                "rule": f"the oracle's value trace is flat over its last tenth "
                f"(span <= {_MAX_TAIL_SPAN})",
                "observed": tail_span,
                "passed": tail_span <= _MAX_TAIL_SPAN,
            },
            {
                "rule": f"|estimate - oracle value| <= {_ESTIMATE_SIGMAS} standard errors "
                "(regression bound, not a hypothesis test)",
                "observed": estimate_error,
                "passed": estimate_error <= bound,
            },
            {
                "rule": "engine and rule core agree on every hand of every profile",
                "observed": engine["agree"],
                "passed": bool(engine["agree"]),
            },
            {
                "rule": "the board is face up exactly when the hand reached round 2",
                "observed": all(
                    profile["reveal_matches_round"] for profile in engine["profiles"].values()
                ),
                "passed": all(
                    profile["reveal_matches_round"] for profile in engine["profiles"].values()
                ),
            },
        ]
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(description="Build the Leduc golden record (§11.9).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    args = parse_record_args(parser, argv, GOLDEN_PATH)

    record = build_record(seed=args.seed, samples=args.samples, iterations=args.iterations)
    if args.check:
        committed = json.loads(args.out.read_text(encoding="utf-8"))
        same = {
            key: committed.get(key) == record[key]
            for key in ("summary", "example", "oracle", "engine_check")
        }
        print(
            f"{args.out}: "
            + ", ".join(f"{key} {'matches' if ok else 'DIFFERS'}" for key, ok in same.items())
        )
        return 0 if all(same.values()) else 1

    write_record(args.out, record)
    summary = record["summary"]
    print(
        f"wrote {args.out}: {summary['samples']} deals from seed {args.seed}; "
        f"value {record['oracle']['game_value']:.10f} "
        f"(exploitability {record['oracle']['exploitability']:.3e}); "
        f"estimate {summary['mean_payoff_seat_zero']} "
        f"(error {summary['estimate_error']}, z {summary['z_score']})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
