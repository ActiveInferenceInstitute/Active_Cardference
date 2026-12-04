"""The Kuhn equilibrium golden record (handoff §11.9).

Two independent numbers are recorded here:

- the exact game value for the first player, ``-1/18``, together with the
  exploitability of the average strategy, both from the validation oracle in
  :mod:`gnn_cards.validation.reference_solvers`, which builds its own tree and
  never imports the engine;
- a Monte Carlo estimate of the same value, produced by playing the oracle's
  average strategy through the game's *rule core* over ``samples`` deals from
  the record's seed, plus an exact engine-versus-rule-core comparison on the
  first deals of that seed.

The oracle is the source of truth; the estimate and the comparison are the
engine's receipt that it agrees. No number here is hand-written: the module
writes the record and ``--check`` reproduces it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from gnn_cards.agents.trivial import FirstLegalAgent, FixedActionAgent
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import decode, load_game
from gnn_cards.games.kuhn import rules as kuhn
from gnn_cards.validation.golden import GOLDEN_DIR, parse_record_args, write_record
from gnn_cards.validation.reference_solvers import SolverResult, kuhn_solution

__all__ = [
    "DEFAULT_ITERATIONS",
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "ENGINE_DEALS",
    "EXACT_VALUE",
    "GOLDEN_PATH",
    "RECORD_NAME",
    "build_record",
    "main",
    "summarise",
]

RECORD_NAME: Final[str] = "kuhn-equilibrium-value"
GOLDEN_PATH: Final[Path] = GOLDEN_DIR / "kuhn.json"
DEFAULT_SEED: Final[int] = 20261102
DEFAULT_SAMPLES: Final[int] = 20_000
DEFAULT_ITERATIONS: Final[int] = 5_000
ENGINE_DEALS: Final[int] = 10

#: The exact value of Kuhn poker for the first player (Kuhn 1950, handoff §11.9).
EXACT_VALUE: Final[float] = -1.0 / 18.0
_MAX_VALUE_ERROR: Final[float] = 1e-4
_MAX_EXPLOITABILITY: Final[float] = 1e-4
#: The Monte Carlo bound is a regression bound, not a hypothesis test: three
#: standard errors of the estimate, measured against the oracle's exact value.
_ESTIMATE_SIGMAS: Final[float] = 3.0

#: The oracle's histories and action order mapped onto this game's nodes.
#: ``tests/games/test_kuhn.py`` checks the vocabularies agree; the value check
#: below is what catches a mis-ordered mapping, because a wrong mapping shifts
#: the estimate away from ``-1/18``.
_ORACLE_NODE: Final[dict[str, int]] = {"": 0, "c": 1, "b": 2, "cb": 4}
_ORACLE_ACTIONS: Final[dict[int, tuple[str, ...]]] = {
    0: ("pass", "bet"),
    1: ("pass", "bet"),
    2: ("call", "fold"),
    4: ("call", "fold"),
}
_ORACLE_HISTORY: Final[dict[int, str]] = {node: key for key, node in _ORACLE_NODE.items()}


def _sample(weights: Sequence[float], rng: np.random.Generator) -> int:
    """Draw one index from a probability vector using the deal's own stream."""
    draw = float(rng.random())
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += float(weight)
        if draw < cumulative:
            return index
    return len(weights) - 1


def _deal_cards(deck: DeckSpec, registry: CRNRegistry, deal_id: int) -> tuple[int, int]:
    """Return ``(seat 0 card, seat 1 card)`` exactly as the engine deals them.

    Setup shuffles the deck zone and deals from its top, and a stack's top is
    its *last* element, so the third element goes to seat 0 and the second to
    seat 1.
    """
    shuffled = list(fisher_yates([int(card) for card in deck.instances()], registry.deck(deal_id)))
    return shuffled[2], shuffled[1]


def _equilibrium_policy(
    strategy: Mapping[tuple[object, ...], tuple[float, ...]],
    seat: int,
    label: str,
    rng: np.random.Generator,
) -> kuhn.Policy:
    """Return one seat's policy: sample the oracle's average strategy."""

    def policy(node: int, history: tuple[str, ...]) -> str:
        del history  # the node names the information set; the history is its label
        weights = strategy[(seat, label, _ORACLE_HISTORY[node])]
        return _ORACLE_ACTIONS[node][_sample(weights, rng)]

    return policy


class _FixedProfile:
    """A deterministic seat policy: a preferred action, else the first legal one.

    This is the rule core's twin of :class:`~gnn_cards.agents.trivial.FixedActionAgent`
    (with its default ``fallback="first"``), so a profile names the same policy on
    both paths.
    """

    def __init__(self, preferred: str | None) -> None:
        self.preferred = preferred

    def __call__(self, node: int, history: tuple[str, ...]) -> str:
        del history
        names = kuhn.actions(node)
        if self.preferred is not None and self.preferred in names:
            return self.preferred
        return names[0]


def _agent(preferred: str | None) -> Any:
    """Return the engine-side twin of :class:`_FixedProfile`."""
    if preferred is None:
        return FirstLegalAgent()
    return FixedActionAgent(preferred)


#: One deterministic profile per terminal line, named for the line it reaches.
#: ``None`` is "first legal action" on both sides; the other names are preferred
#: actions with the first legal action as the fallback.
_PROFILES: Final[tuple[tuple[str, str | None, str | None], ...]] = (
    ("first-vs-first", None, None),
    ("bet-vs-fold", "bet", "fold"),
    ("bet-vs-call", "bet", "call"),
    ("pass-bet-fold", "fold", "bet"),
    ("pass-bet-call", "call", "bet"),
)


def _seat_payoffs(payoffs: Mapping[int, float]) -> dict[str, float]:
    """Return one payoff per seat, keyed by seat name so JSON keys are stable."""
    return {f"seat_{seat}": float(value) for seat, value in sorted(payoffs.items())}


def _engine_check(seed: int, deals: int) -> dict[str, Any]:
    """Play ``deals`` hands through the engine and the rule core, same seed.

    Each profile is deterministic, so this is an exact comparison rather than a
    statistical one, and the five profiles reach the five terminal lines.
    """
    if deals < 1:
        raise ValueError("deals must be positive")
    game = load_game("kuhn")
    deck = load_deck(game.deck)
    ranks = kuhn.rank_keys(deck)
    registry = CRNRegistry(SeedTree(seed))
    profiles: dict[str, Any] = {}
    for name, seat_zero, seat_one in _PROFILES:
        engine_payoffs: list[dict[str, float]] = []
        core_payoffs: list[dict[str, float]] = []
        engine_nodes: list[int] = []
        core_nodes: list[int] = []
        for deal_id in range(deals):
            cards = _deal_cards(deck, registry, deal_id)
            line = kuhn.play_out(
                cards, _FixedProfile(seat_zero), _FixedProfile(seat_one), ranks
            )
            orchestrator = Orchestrator(
                game,
                [_agent(seat_zero), _agent(seat_one)],
                SeedTree(seed),
                stream_events=False,
            )
            result, state, _ = orchestrator.run_episode(deal_id)
            engine = _seat_payoffs(result.payoffs)
            core = _seat_payoffs({0: line.seat_zero_payoff, 1: -line.seat_zero_payoff})
            engine_payoffs.append(engine)
            core_payoffs.append(core)
            engine_nodes.append(int(state.counters.get("node", -1)))
            core_nodes.append(line.node)
        profiles[name] = {
            "policy": {"seat_0": seat_zero or "first", "seat_1": seat_one or "first"},
            "terminal_nodes": sorted(set(engine_nodes)),
            "engine_payoffs": engine_payoffs,
            "rule_core_payoffs": core_payoffs,
            "agree": all(
                engine == core and node == core_node
                for engine, core, node, core_node in zip(
                    engine_payoffs, core_payoffs, engine_nodes, core_nodes, strict=True
                )
            ),
        }
    covered = sorted({node for profile in profiles.values() for node in profile["terminal_nodes"]})
    return {
        "deals": deals,
        "profiles": profiles,
        "lines_covered": covered,
        "all_lines_covered": covered == sorted(kuhn.TERMINAL_NODES),
        "agree": all(profile["agree"] for profile in profiles.values()),
    }


def _lines(lines: Sequence[kuhn.Line]) -> dict[str, int]:
    """Count the terminal lines taken over the sample."""
    counts: dict[str, int] = {}
    for line in lines:
        name = "-".join(line.history)
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def summarise(lines: Sequence[kuhn.Line], payoffs: Sequence[float]) -> dict[str, Any]:
    """Return the sample's value estimate, its error, and the line distribution."""
    if not payoffs:
        raise ValueError("payoffs must not be empty")
    if len(payoffs) != len(lines):
        raise ValueError("one payoff per line is required")
    count = len(payoffs)
    mean = sum(payoffs) / count
    if count > 1:
        variance = sum((value - mean) ** 2 for value in payoffs) / (count - 1)
        standard_error = (variance / count) ** 0.5
    else:
        standard_error = 0.0
    return {
        "samples": count,
        "mean_payoff_seat_zero": round(mean, 6),
        "standard_error": round(standard_error, 6),
        "estimate_error": round(mean - EXACT_VALUE, 6),
        "z_score": round((mean - EXACT_VALUE) / standard_error, 4) if standard_error else None,
        "lines": _lines(lines),
        "seat_zero_win_rate": round(
            sum(1 for value in payoffs if value > 0) / count, 6
        ),
    }


def _example(deck: DeckSpec, cards: tuple[int, int], line: kuhn.Line) -> dict[str, Any]:
    """Return the first deal of the sample with symbolic cards."""
    return {
        "deal_id": 0,
        "cards": {
            "seat_0": decode.card_attributes(deck, cards[0]),
            "seat_1": decode.card_attributes(deck, cards[1]),
        },
        "line": list(line.history),
        "node": line.node,
        "seat_zero_payoff": line.seat_zero_payoff,
    }


def _oracle(iterations: int) -> SolverResult:
    """Solve Kuhn with the independent oracle."""
    return kuhn_solution(iterations)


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
    deck = load_deck("kuhn3")
    registry = CRNRegistry(SeedTree(seed))
    solution = _oracle(iterations)
    lines: list[kuhn.Line] = []
    payoffs: list[float] = []
    first: tuple[tuple[int, int], kuhn.Line] | None = None
    for deal_id in range(samples):
        cards = _deal_cards(deck, registry, deal_id)
        labels = tuple(str(decode.card_attributes(deck, card)["rank"]) for card in cards)
        line = kuhn.play_out(
            cards,
            _equilibrium_policy(solution.strategy, 0, labels[0], registry.agent(deal_id, 0)),
            _equilibrium_policy(solution.strategy, 1, labels[1], registry.agent(deal_id, 1)),
            kuhn.rank_keys(deck),
        )
        lines.append(line)
        payoffs.append(line.seat_zero_payoff)
        if first is None:
            first = (cards, line)
    summary = summarise(lines, payoffs)
    engine_check = _engine_check(seed, ENGINE_DEALS)
    assert first is not None
    record: dict[str, Any] = {
        "record": RECORD_NAME,
        "spec": "handoff §11.9 (Kuhn poker equilibrium and exploitability)",
        "game": "kuhn",
        "deck": "kuhn3",
        "generated_by": (
            "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.kuhn_golden "
            f"--seed {seed} --samples {samples} --iterations {iterations}"
        ),
        "root_seed": seed,
        "bit_generator": SeedTree(seed).manifest()["bit_generator"],
        "rules": dict(kuhn.KUHN_RULES)
        | {
            # lists, not tuples: the committed record is JSON and a rebuild must
            # compare equal to it without a conversion step
            "lines": list(kuhn.KUHN_RULES["lines"]),
            "action_order": {
                label: list(kuhn.actions(node))
                for label, node in (
                    ("opening", 0),
                    ("answer_check", 1),
                    ("answer_bet", 2),
                    ("answer_check_bet", 4),
                )
            },
            "outcome_order": list(kuhn.OUTCOME_ORDER),
        },
        "oracle": {
            "source": "gnn_cards.validation.reference_solvers.kuhn_solution",
            "algorithm": "alternating CFR+ with linear averaging, exact chance enumeration",
            "iterations": solution.iterations,
            "game_value": solution.game_value,
            "exact_value": "-1/18",
            "exploitability": solution.exploitability,
        },
        "strategy": {
            "description": "average strategy of the oracle, sampled per deal",
            "entries": len(solution.strategy),
        },
        "summary": summary,
        "checks": _checks(solution, summary, engine_check),
        "example": _example(deck, first[0], first[1]),
        "engine_check": engine_check,
        "references": [
            "Kuhn (1950), A simplified two-person poker, Contributions to the "
            "Theory of Games 1, 97-103",
            "Neller & Lanctot (2013), An introduction to counterfactual regret "
            "minimization, Proc. of the 2013 Summer Computer Simulation Conference",
        ],
        "notes": [
            "The game value is player 1's expected payoff at equilibrium; -1/18 "
            "is exact for this rule set (ante 1, single bet of 1, third card "
            "never seen).",
            "The estimate plays the oracle's average strategy through the rule "
            "core with per-deal CRN streams, so it is reproducible from the seed "
            "alone; the bound is three standard errors, a regression bound.",
            "The engine check is exact: both paths take the first legal action, "
            "so their payoffs and terminal nodes must agree hand for hand.",
        ],
    }
    return record


def _checks(
    solution: SolverResult, summary: dict[str, Any], engine: dict[str, Any]
) -> dict[str, Any]:
    """Return the acceptance rules with their observed outcome."""
    value_error = abs(solution.game_value - EXACT_VALUE)
    estimate = float(summary["mean_payoff_seat_zero"])
    standard_error = float(summary["standard_error"])
    bound = _ESTIMATE_SIGMAS * standard_error
    estimate_error = abs(estimate - EXACT_VALUE)
    return {
        "acceptance": [
            {
                "rule": f"|oracle value - (-1/18)| <= {_MAX_VALUE_ERROR}",
                "observed": value_error,
                "passed": value_error <= _MAX_VALUE_ERROR,
            },
            {
                "rule": f"oracle exploitability <= {_MAX_EXPLOITABILITY}",
                "observed": solution.exploitability,
                "passed": solution.exploitability <= _MAX_EXPLOITABILITY,
            },
            {
                "rule": f"|estimate - (-1/18)| <= {_ESTIMATE_SIGMAS} standard errors "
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
                "rule": "the engine check reaches all five terminal lines",
                "observed": engine["lines_covered"],
                "passed": bool(engine["all_lines_covered"]),
            },
        ]
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(description="Build the Kuhn golden record (§11.9).")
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
        f"(exact {EXACT_VALUE:.10f}, exploitability {record['oracle']['exploitability']:.3e}); "
        f"estimate {summary['mean_payoff_seat_zero']} "
        f"(error {summary['estimate_error']}, z {summary['z_score']})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
