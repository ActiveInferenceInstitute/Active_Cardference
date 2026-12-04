"""The §11.1 and §11.2 exact hand-frequency record.

The frequencies are computed, not sampled: :mod:`gnn_cards.eval.poker_counts`
walks every rank pattern of a hand and multiplies it by its exact suit
assignments, so the whole hand space is accounted for by integer products.
Alongside the exact counts the record carries the published tables it is
checked against, a full C(52, 5) enumeration by the shipped brute-force route,
a bounded classifier-agreement sample, and a bounded Monte Carlo chi-square as
a sampler sanity check.

Build:

    PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.poker_frequencies_golden

Check a rebuild against the committed record (nothing host-dependent is
stored, so a rebuild reproduces it as data):

    PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.poker_frequencies_golden --check

Measured cost on an unloaded Apple M4 Pro with Python 3.14.9: the five-card
pattern sweep about 0.02 s, the seven-card pattern sweep about 0.4 s (1.2 s
under load), the full five-card enumeration about 6 s, and 200,000 sampled
hands about 0.9 s.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from gnn_cards.core.rng import SeedTree
from gnn_cards.eval.evaluators import (
    HAND_CLASS_NAMES,
    combinatorial_five_card_counts,
    enumerate_five_card_counts,
    evaluate_seven,
    monte_carlo_five_card_counts,
)
from gnn_cards.eval.poker_counts import (
    FIVE_CARDS,
    SEVEN_CARDS,
    five_card_class_counts,
    hand_class,
    seven_card_class_counts,
    starting_hand_totals,
)
from gnn_cards.validation.golden import GOLDEN_DIR, parse_record_args, write_record

__all__ = [
    "ALPHA",
    "CLASSIFIER_SAMPLE",
    "DEFAULT_SEED",
    "FIVE_CARD_SETS",
    "FULL_SCALE_DEALS",
    "GOLDEN_PATH",
    "MONTE_CARLO_DEALS",
    "PUBLISHED_FIVE_CARD",
    "PUBLISHED_SEVEN_CARD",
    "RECORD_NAME",
    "SEVEN_CARD_SETS",
    "build_record",
    "comparable",
    "main",
]

RECORD_NAME: Final[str] = "poker-frequencies-exact"
GOLDEN_PATH: Final[Path] = GOLDEN_DIR / "poker_frequencies.json"
DEFAULT_SEED: Final[int] = 20261102
CLASSIFIER_SAMPLE: Final[int] = 2_000
MONTE_CARLO_DEALS: Final[int] = 200_000
FULL_SCALE_DEALS: Final[int] = 100_000_000
ALPHA: Final[float] = 0.001
"""Handoff §11's acceptance level: two-sided z / chi-square at alpha = 0.001."""

FIVE_CARD_SETS: Final[int] = math.comb(52, FIVE_CARDS)
SEVEN_CARD_SETS: Final[int] = math.comb(52, SEVEN_CARDS)

PUBLISHED_FIVE_CARD: Final[dict[str, int]] = {
    "straight_flush": 40,
    "four_of_a_kind": 624,
    "full_house": 3_744,
    "flush": 5_108,
    "straight": 10_200,
    "three_of_a_kind": 54_912,
    "two_pair": 123_552,
    "one_pair": 1_098_240,
    "high_card": 1_302_540,
}
"""Handoff §11.1's table, out of C(52, 5) = 2,598,960."""

PUBLISHED_SEVEN_CARD: Final[dict[str, int]] = {
    "straight_flush": 41_584,
    "four_of_a_kind": 224_848,
    "full_house": 3_473_184,
    "flush": 4_047_644,
    "straight": 6_180_020,
    "three_of_a_kind": 6_461_620,
    "two_pair": 31_433_400,
    "one_pair": 58_627_800,
    "high_card": 23_294_460,
}
"""The published seven-card best-five table, out of C(52, 7) = 133,784,560."""

_FREQUENCY_DIGITS: Final[int] = 12


def _frequencies(counts: Mapping[str, int], total: int) -> dict[str, float]:
    return {name: round(count / total, _FREQUENCY_DIGITS) for name, count in counts.items()}


def _chi_square(observed: Mapping[str, int], expected: Mapping[str, float]) -> float:
    if set(observed) != set(expected):
        raise ValueError("observed and expected classes differ")
    return sum(
        (observed[name] - expected[name]) ** 2 / expected[name] for name in sorted(observed)
    )


def _chi_square_upper_tail(statistic: float, dof: int) -> float:
    """Return the exact upper-tail probability for an even number of degrees of freedom.

    :math:`P(X > x)` for :math:`X \\sim \\chi^2_{2m}` is
    :math:`e^{-x/2} \\sum_{k<m} (x/2)^k / k!`, which avoids a special-function
    dependency for the nine-class table's eight degrees of freedom.
    """
    if dof <= 0 or dof % 2:
        raise ValueError(f"the closed form needs a positive even dof, got {dof}")
    half = statistic / 2
    return math.exp(-half) * sum(half**k / math.factorial(k) for k in range(dof // 2))


def _classifier_sample(seed: int, hands_to_classify: int) -> dict[str, Any]:
    """Classify random hands both ways: the decomposition's rules and the shipped key."""
    rng = SeedTree(root_seed=seed).child("poker", "classifier-sample").generator("deck")
    classes_seen: dict[str, int] = {}
    disagreements: list[dict[str, Any]] = []
    for _ in range(hands_to_classify):
        hand = rng.choice(52, size=SEVEN_CARDS, replace=False).tolist()
        expected = HAND_CLASS_NAMES[evaluate_seven(hand)]
        got = hand_class(hand)
        classes_seen[expected] = classes_seen.get(expected, 0) + 1
        if got != expected and len(disagreements) < 5:
            disagreements.append({"hand": hand, "rules": got, "classifier": expected})
    return {
        "hands": hands_to_classify,
        "seed": seed,
        "stream": "poker/classifier-sample/deck",
        "classes_seen": dict(sorted(classes_seen.items())),
        "disagreements": disagreements,
        "agree": not disagreements,
    }


def _monte_carlo(seed: int, deals: int, exact: Mapping[str, int]) -> dict[str, Any]:
    """Sample five-card hands and score them against the exact table."""
    rng = SeedTree(root_seed=seed).child("poker", "monte-carlo").generator("deck")
    observed = monte_carlo_five_card_counts(deals, rng)
    expected = {name: deals * count / FIVE_CARD_SETS for name, count in exact.items()}
    statistic = _chi_square(observed, expected)
    dof = len(exact) - 1
    upper_tail = _chi_square_upper_tail(statistic, dof)
    return {
        "deals": deals,
        "seed": seed,
        "stream": "poker/monte-carlo/deck",
        "observed": observed,
        "statistic": round(statistic, 6),
        "dof": dof,
        "alpha": ALPHA,
        "upper_tail_probability": round(upper_tail, 9),
        "passed": upper_tail > ALPHA,
        "full_scale": {
            "deals": FULL_SCALE_DEALS,
            "status": "not_run",
            "command": (
                "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation."
                f"poker_frequencies_golden --deals {FULL_SCALE_DEALS}"
            ),
            "reason": (
                "handoff §11 accepts an exact enumeration match as the acceptance route, "
                "and the exact table with the full C(52, 5) enumeration is this record's "
                "evidence. The shipped sampler runs at the measured 4.65 us per hand "
                "(200,000 deals in 0.93 s), so the full-scale run is about eight minutes "
                "of CPU; nothing full-scale runs on push because Actions minutes are "
                "metered."
            ),
        },
    }


def _checks(
    five: Mapping[str, Any],
    seven: Mapping[str, Any],
    closed_form: Mapping[str, int],
    classifier: Mapping[str, Any],
    monte_carlo: Mapping[str, Any],
    starting: Mapping[str, int],
) -> dict[str, Any]:
    """Return the acceptance rules with their observed outcome."""
    five_differences = {
        name: (five["counts"][name], PUBLISHED_FIVE_CARD[name])
        for name in PUBLISHED_FIVE_CARD
        if five["counts"][name] != PUBLISHED_FIVE_CARD[name]
    }
    seven_differences = {
        name: (seven["counts"][name], PUBLISHED_SEVEN_CARD[name])
        for name in PUBLISHED_SEVEN_CARD
        if seven["counts"][name] != PUBLISHED_SEVEN_CARD[name]
    }
    acceptance: list[dict[str, Any]] = [
        {
            "rule": "every five-card class count equals handoff §11.1's table",
            "observed": five_differences,
            "passed": not five_differences,
        },
        {
            "rule": "the five-card counts sum to C(52, 5) = 2,598,960",
            "observed": sum(five["counts"].values()),
            "passed": sum(five["counts"].values()) == FIVE_CARD_SETS,
        },
        {
            "rule": "the shipped closed-form product formula agrees with the decomposition",
            "observed": {name: (closed_form[name], five["counts"][name]) for name in closed_form},
            "passed": dict(closed_form) == dict(five["counts"]),
        },
        {
            "rule": "the full C(52, 5) enumeration by the shipped brute-force route agrees",
            "observed": five["enumeration"]["counts"],
            "passed": dict(five["enumeration"]["counts"]) == dict(five["counts"]),
        },
        {
            "rule": "every seven-card class count equals the published best-five table",
            "observed": seven_differences,
            "passed": not seven_differences,
        },
        {
            "rule": "the seven-card counts sum to C(52, 7) = 133,784,560",
            "observed": sum(seven["counts"].values()),
            "passed": sum(seven["counts"].values()) == SEVEN_CARD_SETS,
        },
        {
            "rule": "the decomposition's rules agree with evaluate_seven on every sampled hand",
            "observed": classifier["disagreements"],
            "target": classifier["hands"],
            "passed": bool(classifier["agree"]),
        },
        {
            "rule": "the sampled five-card counts pass the chi-square at alpha = 0.001",
            "observed": monte_carlo["statistic"],
            "dof": monte_carlo["dof"],
            "upper_tail_probability": monte_carlo["upper_tail_probability"],
            "passed": bool(monte_carlo["passed"]),
        },
        {
            "rule": "the starting-hand classes cover every two-card combo",
            "observed": dict(starting),
            "passed": starting["classes"] == 169 and starting["combos"] == 1_326,
        },
    ]
    return {"acceptance": acceptance, "passed": all(rule["passed"] for rule in acceptance)}


def build_record(
    *,
    seed: int = DEFAULT_SEED,
    sample: int = CLASSIFIER_SAMPLE,
    deals: int = MONTE_CARLO_DEALS,
) -> dict[str, Any]:
    """Return the §11.1/§11.2 record with every acceptance rule applied."""
    five_counts = five_card_class_counts()
    seven_counts = seven_card_class_counts()
    enumerated = enumerate_five_card_counts()
    closed_form = combinatorial_five_card_counts()
    classifier = _classifier_sample(seed, sample)
    monte_carlo = _monte_carlo(seed, deals, five_counts)
    starting = starting_hand_totals()
    five_section = {
        "sets": FIVE_CARD_SETS,
        "counts": five_counts,
        "frequencies": _frequencies(five_counts, FIVE_CARD_SETS),
        "published": dict(PUBLISHED_FIVE_CARD),
        "enumeration": {
            "sets": FIVE_CARD_SETS,
            "counts": enumerated,
            "route": "gnn_cards.eval.evaluators.enumerate_five_card_counts",
        },
    }
    seven_section = {
        "sets": SEVEN_CARD_SETS,
        "counts": seven_counts,
        "frequencies": _frequencies(seven_counts, SEVEN_CARD_SETS),
        "published": dict(PUBLISHED_SEVEN_CARD),
    }
    return {
        "record": RECORD_NAME,
        "spec": (
            "handoff §11.1 (five-card frequencies) and §11.2 (seven-card best-five "
            "frequencies); §11's acceptance is an exact enumeration match"
        ),
        "deck": "french52",
        "method": (
            "exact rank-pattern decomposition: every rank pattern of the hand is weighted "
            "by its exact suit-assignment count, so all C(52, 5) and C(52, 7) hand sets are "
            "accounted for by integer products"
        ),
        "generated_by": (
            "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation."
            f"poker_frequencies_golden --seed {seed} --sample {sample} --deals {deals}"
        ),
        "root_seed": seed,
        "bit_generator": SeedTree(seed).manifest()["bit_generator"],
        "five_card": five_section,
        "seven_card": seven_section,
        "starting_hands": dict(starting),
        "classifier_sample": classifier,
        "monte_carlo": monte_carlo,
        "checks": _checks(
            five_section, seven_section, closed_form, classifier, monte_carlo, starting
        ),
        "references": [
            "Handoff §11.1 (five-card poker hand frequencies, exact)",
            "Handoff §11.2 (seven-card Hold'em hand-class frequencies; 1,326 starting "
            "combos and 169 strategic classes)",
            "Published best-five seven-card table (Wikipedia, 'Poker probability'), used "
            "as the target the decomposition is checked against",
        ],
        "notes": [
            "Nothing in the frequencies is sampled. A rank pattern with m cards of a rank "
            "has C(4, m) suit assignments; the flush assignments split off by which ranks "
            "one suit covers, and at most one suit can cover five of seven cards, so the "
            "four suits' assignments are disjoint.",
            "The five-card table stands on three independent routes that agree exactly: "
            "this decomposition, the shipped closed-form product formula, and the shipped "
            "full C(52, 5) enumeration. The enumeration stays in the record because it is "
            "measured and bounded -- about six seconds -- rather than slow enough to hide "
            "behind a marker.",
            "The seven-card table's credibility rests on the five-card one. The first "
            "version of the flush decomposition missed that the ranks a suit does not "
            "cover must also avoid it (C(3, m), not C(4, m)); checking the five-card "
            "table against handoff §11.1 caught that before any seven-card number was "
            "believed.",
            "The seven-card space is not brute-forced. Its exact counterpart is a bounded "
            "sample classified per hand against evaluate_seven -- 2,000 hands, no "
            "disagreement -- plus the sampled chi-square on the five-card table.",
            "The chi-square upper tail is the closed form for an even number of degrees "
            "of freedom; nine classes give eight. The full-scale 10^8-deal run is recorded "
            "as not_run with its command and its measured rate: it would only re-confirm "
            "what the exact routes already fix, so the decision is recorded rather than "
            "the run.",
            "A pattern's class is its best five cards: quads and a full house cannot hold "
            "five cards of one suit, so a flush never has to outrank them.",
        ],
    }


def comparable(record: Mapping[str, Any]) -> Any:
    """Return the record as plain JSON data, for comparing a rebuild with the file.

    Nothing host-dependent is stored, so a rebuild reproduces the committed
    record exactly as data; round-tripping through JSON normalizes the tuples
    the checks record for differences into lists.
    """
    return json.loads(json.dumps(record))


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(description="Build the §11.1/§11.2 poker record.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample", type=int, default=CLASSIFIER_SAMPLE)
    parser.add_argument("--deals", type=int, default=MONTE_CARLO_DEALS)
    args = parse_record_args(parser, argv, GOLDEN_PATH)

    record = build_record(seed=args.seed, sample=args.sample, deals=args.deals)
    if args.check:
        committed = json.loads(args.out.read_text(encoding="utf-8"))
        rebuilt, stored = comparable(record), comparable(committed)
        differing = sorted(
            key for key in set(rebuilt) | set(stored) if rebuilt.get(key) != stored.get(key)
        )
        print(f"{args.out}: " + ("matches" if not differing else f"DIFFERS in {differing}"))
        return 0 if not differing else 1

    write_record(args.out, record)
    five = record["five_card"]["counts"]
    seven = record["seven_card"]["counts"]
    print(
        f"wrote {args.out}: five-card flush {five['flush']:,} straight flush "
        f"{five['straight_flush']:,}; seven-card flush {seven['flush']:,} straight flush "
        f"{seven['straight_flush']:,}; chi-square {record['monte_carlo']['statistic']} "
        f"(p {record['monte_carlo']['upper_tail_probability']})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
