"""Generate and verify the War golden record (handoff §11.6).

The record is produced by this module and committed under ``golden/war.json``;
its ``generated_by`` field carries the exact command that produced it. Nothing
here is a literature claim: these are this rule set's own numbers, reproducible
from the recorded root seed and sample size, and ``checks`` states the
acceptance rules the record must satisfy — including that a rebuild from the
seed reproduces every summary number exactly.

Run it:

    PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.war_golden \
        --seed 20261102 --samples 5000 \
        --out src/gnn_cards/validation/golden/war.json

``--check`` compares a rebuild against the committed file instead of writing it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree
from gnn_cards.games.war.rules import (
    DEFAULT_MAX_BATTLES,
    RULES,
    WAR_FACE_DOWN,
    WarOutcome,
    card_faces,
    deal_piles,
    play_out,
    rank_keys,
)
from gnn_cards.validation.golden import parse_record_args, write_record

__all__ = [
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "EXAMPLE_BATTLES",
    "GOLDEN_PATH",
    "RECORD_NAME",
    "build_record",
    "main",
    "summarise",
]

RECORD_NAME = "war-length-distribution"
GOLDEN_PATH = Path(__file__).parent / "golden" / "war.json"
DEFAULT_SEED = 20_261_102
DEFAULT_SAMPLES = 5_000
EXAMPLE_BATTLES = 6

_MIN_MEAN_BATTLES = 100.0
_MAX_MEAN_BATTLES = 5_000.0
_MAX_CYCLE_RATE = 0.5
_MIN_SEAT_WIN_RATE = 0.40
_MAX_SEAT_WIN_RATE = 0.60


def _quantile(values: Sequence[int], probability: float) -> int:
    """Return the nearest-rank quantile of an ascending sequence."""
    if not values:
        raise ValueError("no values to summarise")
    index = min(len(values) - 1, int(probability * len(values)))
    return int(values[index])


def _battle_summary(battles: Sequence[int]) -> dict[str, float | int]:
    ordered = sorted(int(value) for value in battles)
    return {
        "count": len(ordered),
        "min": ordered[0] if ordered else 0,
        "mean": round(sum(ordered) / len(ordered), 4) if ordered else 0.0,
        "median": _quantile(ordered, 0.5) if ordered else 0,
        "p90": _quantile(ordered, 0.9) if ordered else 0,
        "p99": _quantile(ordered, 0.99) if ordered else 0,
        "max": ordered[-1] if ordered else 0,
    }


def summarise(outcomes: Sequence[WarOutcome]) -> dict[str, Any]:
    """Summarise one sample of simulated games."""
    reasons = Counter(outcome.reason for outcome in outcomes)
    terminated = [outcome for outcome in outcomes if not outcome.stopped]
    cycles = [outcome for outcome in outcomes if outcome.reason == "cycle"]
    wins = Counter(outcome.winner for outcome in terminated if outcome.winner is not None)
    sample = len(outcomes)
    seat_zero_rate = (
        round(wins[0] / (wins[0] + wins[1]), 6) if (wins[0] + wins[1]) else None
    )
    return {
        "sample_size": sample,
        "reasons": {reason: int(count) for reason, count in sorted(reasons.items())},
        "terminated": len(terminated),
        "stopped": sample - len(terminated),
        "draws": sum(1 for outcome in terminated if outcome.draw),
        "cycle_rate": round(len(cycles) / sample, 6) if sample else 0.0,
        "battles": _battle_summary([outcome.battles for outcome in terminated]),
        "flips_mean": round(
            sum(outcome.flips for outcome in terminated) / len(terminated), 4
        )
        if terminated
        else 0.0,
        "wars_mean": round(sum(outcome.wars for outcome in terminated) / len(terminated), 4)
        if terminated
        else 0.0,
        "cycle": {
            "count": len(cycles),
            "battles_min": min((outcome.battles for outcome in cycles), default=0),
            "battles_max": max((outcome.battles for outcome in cycles), default=0),
            "lengths": sorted({int(outcome.cycle_length or 0) for outcome in cycles}),
        },
        "seat_zero_win_rate": seat_zero_rate,
    }


def _example(deck: DeckSpec, deal_id: int, outcome: WarOutcome) -> dict[str, Any]:
    """Return the first battles of one deal with symbolic (rank, suit) cards."""
    return {
        "deal_id": deal_id,
        "winner": outcome.winner,
        "battles": outcome.battles,
        "reason": outcome.reason,
        "battles_symbolic": [
            [faces for faces in card_faces(deck, pair)] for pair in outcome.battle_log
        ],
    }


def build_record(
    *,
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    max_battles: int = DEFAULT_MAX_BATTLES,
    face_down: int = WAR_FACE_DOWN,
    detect_cycles: bool = True,
) -> dict[str, Any]:
    """Simulate ``samples`` deals from ``seed`` and return the golden record."""
    if samples < 1:
        raise ValueError("samples must be positive")
    if max_battles < 1:
        raise ValueError("max_battles must be positive")
    deck = load_deck("french52")
    ranks = rank_keys(deck)
    registry = CRNRegistry(SeedTree(seed))
    outcomes: list[WarOutcome] = []
    for deal_id in range(samples):
        piles = deal_piles(deck, registry.deck(deal_id))
        outcomes.append(
            play_out(
                piles,
                ranks,
                max_battles=max_battles,
                face_down=face_down,
                detect_cycles=detect_cycles,
                record_battles=EXAMPLE_BATTLES if deal_id == 0 else 0,
            )
        )
    summary = summarise(outcomes)
    return {
        "record": RECORD_NAME,
        "spec": "handoff §11.6 (War length distribution and non-termination)",
        "game": "war",
        "deck": "french52",
        "generated_by": (
            "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.war_golden "
            f"--seed {seed} --samples {samples}"
        ),
        "root_seed": seed,
        "bit_generator": SeedTree(seed).manifest()["bit_generator"],
        "rules": dict(RULES)
        | {"max_battles": max_battles, "face_down": face_down, "detect_cycles": detect_cycles},
        "summary": summary,
        "checks": _checks(summary),
        "example": _example(deck, 0, outcomes[0]),
        "references": [
            "Ben-Naim & Krapivsky (2010), Parity and ruin in a stochastic game "
            "(the card game War), Eur. Phys. J. B 25, 239-243",
            "Lakshtanov & Roshchina (2010), On finiteness in the card game of war, "
            "arXiv:1007.1371",
        ],
        "notes": [
            "Battles counts top-level battles of games that terminated; a cycle is "
            "detected at a repeated pre-battle position and is an exact "
            "non-termination proof for this deterministic pickup order.",
            "The engine path is capped at max_battles and settles a stopped game as "
            "0/0; it cannot detect cycles, which is why the simulator owns this record.",
        ],
    }


def _checks(summary: dict[str, Any]) -> dict[str, Any]:
    """Return the acceptance rules with their observed outcome."""
    mean = float(summary["battles"]["mean"])
    cycle_rate = float(summary["cycle_rate"])
    seat_rate = summary["seat_zero_win_rate"]
    partition = summary["terminated"] + summary["stopped"] == summary["sample_size"]
    return {
        "acceptance": [
            {
                "rule": "terminated + stopped == sample_size",
                "observed": partition,
                "passed": partition,
            },
            {
                "rule": f"{_MIN_MEAN_BATTLES} <= mean battles <= {_MAX_MEAN_BATTLES} "
                "(regression bound, not a hypothesis test)",
                "observed": mean,
                "passed": _MIN_MEAN_BATTLES <= mean <= _MAX_MEAN_BATTLES,
            },
            {
                "rule": f"0 < cycle rate < {_MAX_CYCLE_RATE} (regression bound)",
                "observed": cycle_rate,
                "passed": 0.0 < cycle_rate < _MAX_CYCLE_RATE,
            },
            {
                "rule": f"{_MIN_SEAT_WIN_RATE} <= seat 0 win rate <= {_MAX_SEAT_WIN_RATE} "
                "(loose symmetry bound over terminated games)",
                "observed": seat_rate,
                "passed": seat_rate is not None
                and _MIN_SEAT_WIN_RATE <= float(seat_rate) <= _MAX_SEAT_WIN_RATE,
            },
        ]
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(description="Build the War golden record (§11.6).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    args = parse_record_args(parser, argv, GOLDEN_PATH)

    record = build_record(seed=args.seed, samples=args.samples)
    if args.check:
        committed = json.loads(args.out.read_text(encoding="utf-8"))
        same_summary = committed.get("summary") == record["summary"]
        same_example = committed.get("example") == record["example"]
        print(f"{args.out}: summary {'matches' if same_summary else 'DIFFERS'}, "
              f"example {'matches' if same_example else 'DIFFERS'}")
        return 0 if (same_summary and same_example) else 1

    write_record(args.out, record)
    summary = record["summary"]
    print(
        f"wrote {args.out}: {summary['sample_size']} deals from seed {args.seed}; "
        f"reasons {summary['reasons']}; mean battles {summary['battles']['mean']}; "
        f"cycle rate {summary['cycle_rate']}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
