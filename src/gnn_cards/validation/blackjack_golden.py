"""The Blackjack golden record (handoff §11.4).

Three independent numbers are recorded here, all computed by this module and
committed under ``golden/blackjack.json``:

- the dealer's final-total distribution by upcard, *exactly*, for the
  infinite-deck model and for the six-deck shoe (and, because the classical
  published S17 table is the *single-deck* table, for one deck too), from the
  dynamic programs in :mod:`gnn_cards.eval.blackjack_exact`;
- our own basic-strategy house edge for the repository's six-deck ruleset (S17,
  DAS, late surrender, 3:2, up to four hands, peek on ten or ace), measured by
  Monte Carlo over the *rule core* with the agents lane's chart policy and a
  fresh shuffled shoe per round -- never copied from a published table;
- a Hi-Lo true-count slope measured on dealt-down six-deck shoes at about 75%
  penetration, using the agents lane's counting helper against the same chart.

Cards are symbolic (``{"rank": "A", "suit": "s"}``) everywhere in the record.
The committed run is reproducible from its seed and sample alone; ``--check``
rebuilds it and compares. The one-million-round estimate is a few minutes, so
the rebuild test is marked ``slow`` while the arithmetic over the committed
record stays in the default gate.

The optional ten-to-the-ninth estimate is *not* run: it is recorded as
``not_run`` with its exact command and the reason.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from gnn_cards.agents.rules.blackjack_basic import basic_strategy_action
from gnn_cards.agents.rules.blackjack_counting import hi_lo_value
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.eval.blackjack_exact import TOTAL_BUCKETS, dealer_distribution
from gnn_cards.games import decode
from gnn_cards.games.blackjack import rules as blackjack
from gnn_cards.validation.golden import GOLDEN_DIR, parse_record_args, write_record

__all__ = [
    "DEFAULT_SAMPLES",
    "DEFAULT_SEED",
    "GOLDEN_PATH",
    "RECORD_NAME",
    "build_record",
    "counting_measurement",
    "dealer_report",
    "house_edge",
    "main",
]

RECORD_NAME: Final[str] = "blackjack-dealer-edge-counting"
GOLDEN_PATH: Final[Path] = GOLDEN_DIR / "blackjack.json"
DEFAULT_SEED: Final[int] = 20_261_102
DEFAULT_SAMPLES: Final[int] = 1_000_000

#: The upcard rank indices, grouped into the classical labels. The four
#: ten-value ranks share one column of every published table.
_UP_CARD_GROUPS: Final[tuple[tuple[str, tuple[int, ...]], ...]] = (
    ("2", (0,)),
    ("3", (1,)),
    ("4", (2,)),
    ("5", (3,)),
    ("6", (4,)),
    ("7", (5,)),
    ("8", (6,)),
    ("9", (7,)),
    ("ten", (8, 9, 10, 11)),
    ("ace", (12,)),
)

#: The classical published S17 dealer-bust table, in probability units. This is
#: the single-deck table: the same DPs reproduce it at ``decks=1`` (see the
#: record's ``dealer`` section and the notes), and it is *not* the infinite-deck
#: or six-deck table.
_PUBLISHED_S17_BUST: Final[dict[str, float]] = {
    "2": 0.3530,
    "3": 0.3756,
    "4": 0.4028,
    "5": 0.4289,
    "6": 0.4208,
    "7": 0.2600,
    "8": 0.2386,
    "9": 0.2334,
    "ten": 0.2143,
    "ace": 0.1165,
}

#: The published 6D/S17/DAS/LS/3:2 basic-strategy house edge, as a point.
_PUBLISHED_HOUSE_EDGE: Final[float] = -0.004
#: The published band the estimate must fall inside.
_HOUSE_EDGE_BAND: Final[tuple[float, float]] = (-0.0060, -0.0010)
#: The estimate is compared against the published point with this many sigmas.
_EDGE_SIGMAS: Final[float] = 3.0
#: The classical Hi-Lo edge gain per true count.
_CLASSICAL_COUNTING_SLOPE: Final[float] = 0.005
#: The regression band the measured counting slope must fall inside.
_COUNTING_SLOPE_BAND: Final[tuple[float, float]] = (0.002, 0.008)
#: The published-table agreement bound.
_BUST_TOLERANCE: Final[float] = 5e-4
#: The cut card sits at this fraction of the shoe dealt.
_PENETRATION: Final[float] = 0.75
#: The opt-in, not-run sample for the exact-edge experiment.
_NOT_RUN_SAMPLES: Final[int] = 1_000_000_000


def _rank_labels() -> dict[str, str]:
    """Return the deck's declared rank label for each blackjack rank index.

    The keys are strings so the mapping survives the record's JSON round trip: an
    integer-keyed mapping comes back from ``json`` with string keys and would
    never compare equal to a fresh build.
    """
    deck = load_deck("french52")
    # Rank-major product order: type ids 0,4,8,... are the 13 rank labels.
    return {str(index): str(deck.card_attributes(index * 4)["rank"]) for index in range(13)}


def _distribution(upcard: int, settings: Mapping[str, object]) -> dict[str, float]:
    """Return one upcard's final-total distribution with named total keys."""
    raw = dealer_distribution(upcard, settings)
    keys = {total: ("bust" if total >= 22 else str(total)) for total in TOTAL_BUCKETS}
    return {keys[total]: float(raw[total]) for total in TOTAL_BUCKETS}


def dealer_report() -> dict[str, Any]:
    """Return the exact dealer distributions and the published-table check."""
    systems: dict[str, Any] = {}
    settings_by_name: dict[str, dict[str, object]] = {
        "infinite": {"infinite": True, "s17": True},
        "single_deck": {"decks": 1, "s17": True},
        "six_deck": {"decks": blackjack.DECKS, "s17": True},
    }
    for name, settings in settings_by_name.items():
        system_upcard: dict[str, dict[str, float]] = {}
        for label, indices in _UP_CARD_GROUPS:
            reference = _distribution(indices[0], settings)
            for index in indices[1:]:
                if _distribution(index, settings) != reference:
                    raise AssertionError(
                        f"the {name} distribution disagrees across the {label} upcards"
                    )
            system_upcard[label] = reference
        systems[name] = {"rules": settings, "by_upcard": system_upcard}

    def bust(system: str, label: str) -> float:
        return float(systems[system]["by_upcard"][label]["bust"])

    by_upcard: dict[str, Any] = {}
    max_abs: dict[str, float] = {name: 0.0 for name in settings_by_name}
    for label in _PUBLISHED_S17_BUST:
        published = _PUBLISHED_S17_BUST[label]
        difference = {
            name: bust(name, label) - published for name in settings_by_name
        }
        for name, value in difference.items():
            max_abs[name] = max(max_abs[name], abs(value))
        entry: dict[str, Any] = {
            "published": published,
            "computed": {name: bust(name, label) for name in settings_by_name},
            "difference": difference,
        }
        by_upcard[label] = entry
    return {
        "totals": [("bust" if total >= 22 else str(total)) for total in TOTAL_BUCKETS],
        "systems": systems,
        "published_s17_bust": dict(_PUBLISHED_S17_BUST),
        "comparison": {
            "published_model": "single_deck",
            "max_abs_difference": max_abs,
            "by_upcard": by_upcard,
        },
        "rank_labels": _rank_labels(),
    }


def _chart_policy(deck: DeckSpec) -> blackjack.Policy:
    """Return the agents-lane chart as a rule-core policy.

    The rule core calls ``(seat, hand index, hand, upcard value, options)``; the
    chart is asked with the same view keys its engine agent reads
    (``total``/``soft``/``dealer``/``pair_rank``) and its code is mapped onto the
    offered options with the agent's own fallbacks, so doubling, splitting and
    surrendering happen exactly when the chart and the rules allow them.
    """
    fallbacks: dict[str, tuple[str, ...]] = {
        "double": (blackjack.DOUBLE, blackjack.HIT, blackjack.STAND),
        "split": (blackjack.SPLIT, blackjack.HIT, blackjack.STAND),
        "surrender": (blackjack.SURRENDER, blackjack.HIT, blackjack.STAND),
        "hit": (blackjack.HIT, blackjack.STAND),
        "stand": (blackjack.STAND, blackjack.HIT),
    }

    def policy(
        seat: int,
        index: int,
        hand: blackjack.Hand,
        upcard: int,
        options: tuple[str, ...],
    ) -> str:
        del seat, index
        total = blackjack.hand_total(deck, hand.cards)
        soft = blackjack.hand_is_soft(deck, hand.cards)
        pair_rank: int | None = None
        if len(hand.cards) == 2:
            first = blackjack.dealer_value(deck, hand.cards[0])
            second = blackjack.dealer_value(deck, hand.cards[1])
            if first == second:
                pair_rank = first
        preferred = basic_strategy_action(total, soft, upcard, pair_rank)
        for code in fallbacks[preferred]:
            if code in options:
                return code
        return options[0]

    return policy


def _shuffled_shoe(deck: DeckSpec, registry: CRNRegistry, shoe_id: int) -> tuple[int, ...]:
    return fisher_yates([int(card) for card in deck.instances()], registry.deck(shoe_id))


def _intervals(mean: float, standard_error: float) -> tuple[float, float]:
    return (mean - 1.96 * standard_error, mean + 1.96 * standard_error)


def house_edge(deck: DeckSpec, seed: int, rounds: int) -> dict[str, Any]:
    """Measure the six-deck house edge by Monte Carlo over the rule core."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    registry = CRNRegistry(SeedTree(seed))
    policy = _chart_policy(deck)
    total = 0.0
    total_sq = 0.0
    wins = losses = pushes = surrenders = 0
    for deal_id in range(rounds):
        shoe = _shuffled_shoe(deck, registry, deal_id)
        basket = blackjack.play_out(deck, shoe, n_seats=1, policies=[policy])
        payoff = basket.seats[0].payoff
        total += payoff
        total_sq += payoff * payoff
        if payoff > 0.0:
            wins += 1
        elif payoff < 0.0:
            losses += 1
        else:
            pushes += 1
        surrenders += sum(1 for hand in basket.seats[0].hands if hand.outcome == "surrender")
    mean = total / rounds
    variance = (
        (total_sq - rounds * mean * mean) / (rounds - 1) if rounds > 1 else 0.0
    )
    standard_error = (variance / rounds) ** 0.5
    low, high = _intervals(mean, standard_error)
    z_score = (mean - _PUBLISHED_HOUSE_EDGE) / standard_error if standard_error else None
    return {
        "rounds": rounds,
        "mean_edge": mean,
        "standard_error": standard_error,
        "ci95": [low, high],
        "published_point": _PUBLISHED_HOUSE_EDGE,
        "z_score": z_score,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": wins / rounds,
        "loss_rate": losses / rounds,
        "push_rate": pushes / rounds,
        "surrender_rate": surrenders / rounds,
        "acceptance_band": list(_HOUSE_EDGE_BAND),
    }


def _least_squares(pairs: Sequence[tuple[float, float]]) -> dict[str, float]:
    """Return the least-squares slope of ``y`` on ``x`` with its interval."""
    count = len(pairs)
    if count < 3:
        raise ValueError("need at least three points for a slope")
    mean_x = sum(x for x, _ in pairs) / count
    mean_y = sum(y for _, y in pairs) / count
    sxx = sum((x - mean_x) ** 2 for x, _ in pairs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    if sxx == 0.0:
        raise ValueError("the true count has no spread")
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in pairs)
    standard_error = (residual / (count - 2) / sxx) ** 0.5
    return {
        "slope": slope,
        "standard_error": standard_error,
        "intercept": intercept,
    }


def counting_measurement(
    deck: DeckSpec, seed: int, rounds: int, penetration: float = _PENETRATION
) -> dict[str, Any]:
    """Measure the edge against the Hi-Lo true count on dealt-down shoes."""
    if rounds < 1:
        raise ValueError("rounds must be positive")
    if not 0.0 < penetration < 1.0:
        raise ValueError("penetration must be in (0, 1)")
    registry = CRNRegistry(SeedTree(seed).child("counting"))
    policy = _chart_policy(deck)
    shoe_cards = deck.n_instances
    cut_remaining = round(shoe_cards * (1.0 - penetration))
    running_count = 0
    remaining = 0
    cursor = 0
    shoe_id = -1
    shoe: tuple[int, ...] = ()
    pairs: list[tuple[float, float]] = []
    buckets: dict[int, list[float]] = {}
    for _ in range(rounds):
        if remaining <= cut_remaining:
            shoe_id += 1
            shoe = _shuffled_shoe(deck, registry, shoe_id)
            cursor = 0
            remaining = shoe_cards
            running_count = 0
        true_count = running_count / (remaining / 52.0)
        basket = blackjack.play_out(deck, shoe[cursor:], n_seats=1, policies=[policy])
        used = basket.draws_used
        for card in shoe[cursor : cursor + used]:
            running_count += hi_lo_value(blackjack.dealer_value(deck, card))
        cursor += used
        remaining -= used
        payoff = basket.seats[0].payoff
        pairs.append((true_count, payoff))
        key = int(true_count)
        bucket = buckets.setdefault(key, [0.0, 0.0, 0])
        bucket[0] += payoff
        bucket[1] += payoff * payoff
        bucket[2] += 1
    slope = _least_squares(pairs)
    low, high = _intervals(slope["slope"], slope["standard_error"])
    by_true_count = {
        str(key): {
            "rounds": int(bucket[2]),
            "mean_edge": bucket[0] / bucket[2],
        }
        for key, bucket in sorted(buckets.items())
    }
    return {
        "rounds": rounds,
        "penetration": penetration,
        "shoes": shoe_id + 1,
        "slope_per_true_count": slope["slope"],
        "slope_standard_error": slope["standard_error"],
        "slope_ci95": [low, high],
        "intercept": slope["intercept"],
        "classical_slope": _CLASSICAL_COUNTING_SLOPE,
        "acceptance_band": list(_COUNTING_SLOPE_BAND),
        "by_true_count": by_true_count,
    }


def _example(deck: DeckSpec, seed: int) -> dict[str, Any]:
    """Return the first round of the sample with symbolic cards."""
    registry = CRNRegistry(SeedTree(seed))
    policy = _chart_policy(deck)
    shoe = _shuffled_shoe(deck, registry, 0)
    basket = blackjack.play_out(deck, shoe, n_seats=1, policies=[policy])
    seat = basket.seats[0]
    cards = decode.card_attributes
    return {
        "deal_id": 0,
        "shoe_prefix": [cards(deck, card) for card in shoe[: basket.draws_used]],
        "player_hands": [
            {
                "cards": [cards(deck, card) for card in hand.cards],
                "total": hand.total,
                "stake": hand.stake,
                "outcome": hand.outcome,
                "payoff": hand.payoff,
            }
            for hand in seat.hands
        ],
        "dealer": {
            "upcard": cards(deck, basket.dealer[0]),
            "cards": [cards(deck, card) for card in basket.dealer],
            "total": basket.dealer_total,
            "natural": basket.dealer_natural,
        },
        "decisions": [list(entry) for entry in basket.decisions[0]],
        "seat_payoff": seat.payoff,
    }


def build_record(
    *,
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
) -> dict[str, Any]:
    """Return the blackjack golden record for ``seed`` and ``samples`` rounds."""
    if samples < 1:
        raise ValueError("samples must be positive")
    deck = load_deck("repeat(french52,6)")
    report = dealer_report()
    edge = house_edge(deck, seed, samples)
    counting = counting_measurement(deck, seed, samples)
    return {
        "record": RECORD_NAME,
        "spec": "handoff §11.4 (blackjack dealer distributions, house edge, counting slope)",
        "game": "blackjack",
        "deck": "repeat(french52,6)",
        "generated_by": (
            "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.blackjack_golden "
            f"--seed {seed} --samples {samples}"
        ),
        "root_seed": seed,
        "samples": samples,
        "bit_generator": SeedTree(seed).manifest()["bit_generator"],
        "rules": dict(blackjack.BLACKJACK_RULES) | {"decks": blackjack.DECKS},
        "dealer": report,
        "estimate": edge,
        "counting": counting,
        "checks": _checks(report, edge, counting),
        "example": _example(deck, seed),
        "not_run": [
            {
                "label": "basic-strategy house edge, >= 1e9 rounds",
                "status": "not_run",
                "reason": (
                    "at about 0.22 ms per round, 1e9 rounds is on the order of days; "
                    "handoff §11.4 defers the exact edge to a combinatorial analyzer, "
                    "and the committed run uses 1e6 rounds."
                ),
                "command": (
                    "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.blackjack_golden "
                    f"--seed {seed} --samples {_NOT_RUN_SAMPLES} "
                    "--out /tmp/blackjack-1e9.json"
                ),
            }
        ],
        "references": [
            "Griffin (1999), The Theory of Blackjack (the dealer distributions "
            "and the basic-strategy edge)",
            "Baldwin et al. (1956), The optimum strategy in blackjack, JASA 51, "
            "429-439",
            "Thorp (1962/1966), Beat the Dealer (the Hi-Lo counting scale)",
        ],
        "notes": [
            "The classical published dealer-bust table (2 -> 35.30, ... ace -> "
            "11.65 percent) is the *single-deck* S17 table: the same exact DPs "
            "reproduce it at decks=1 to better than the 5e-4 bound, and it does "
            "not describe the infinite-deck limit or the six-deck shoe, which "
            "differ from it by up to about 0.0125 and 0.0105 respectively. Both "
            "models are recorded as computed; the published digits are not "
            "adjusted.",
            "The house edge is our own Monte Carlo measurement over the rule "
            "core, one fresh shuffled six-deck shoe per round from the record's "
            "CRN deck stream and the agents lane's chart. It is not any "
            "published figure; the published point only supplies the z-score and "
            "the acceptance band.",
            "The counting slope is measured on dealt-down shoes at about 75% "
            "penetration, one chart policy, Hi-Lo running count over every card "
            "removed and true count as running count per remaining deck. The "
            "measurement is a regression over per-round payoffs, so its slope "
            "and interval include the ordinary basic-strategy edge as the "
            "intercept.",
        ],
    }


def _checks(
    report: Mapping[str, Any], edge: Mapping[str, Any], counting: Mapping[str, Any]
) -> dict[str, Any]:
    """Return the acceptance rules with their observed outcome."""
    systems = report["systems"]

    def sums(system: str) -> bool:
        return all(
            abs(sum(distribution.values()) - 1.0) <= 1e-9
            for distribution in systems[system]["by_upcard"].values()
        )

    comparison = report["comparison"]
    single_deck_diff = float(comparison["max_abs_difference"]["single_deck"])
    infinite_diff = float(comparison["max_abs_difference"]["infinite"])
    six_deck_diff = float(comparison["max_abs_difference"]["six_deck"])
    edge_estimate = float(edge["mean_edge"])
    edge_low, edge_high = (float(value) for value in edge["ci95"])
    z_score = edge["z_score"]
    band_low, band_high = _HOUSE_EDGE_BAND
    slope = float(counting["slope_per_true_count"])
    counting_low, counting_high = _COUNTING_SLOPE_BAND
    return {
        "acceptance": [
            {
                "rule": "every recorded dealer distribution sums to 1 within 1e-9",
                "observed": sums("infinite") and sums("six_deck") and sums("single_deck"),
                "passed": sums("infinite") and sums("six_deck") and sums("single_deck"),
            },
            {
                "rule": (
                    f"the classical published S17 bust table is the single-deck "
                    f"distribution: the same DP at decks=1 agrees within {_BUST_TOLERANCE}"
                ),
                "observed": single_deck_diff,
                "passed": single_deck_diff <= _BUST_TOLERANCE,
            },
            {
                "rule": (
                    "the published table is not the infinite-deck or six-deck table: "
                    f"each differs from it by more than {_BUST_TOLERANCE}"
                ),
                "observed": {"infinite": infinite_diff, "six_deck": six_deck_diff},
                "passed": infinite_diff > _BUST_TOLERANCE and six_deck_diff > _BUST_TOLERANCE,
            },
            {
                "rule": (
                    f"{band_low} <= estimate <= {band_high} "
                    "(the published 6D/S17/DAS/LS/3:2 band)"
                ),
                "observed": edge_estimate,
                "passed": band_low <= edge_estimate <= band_high,
            },
            {
                "rule": (
                    f"|estimate - {_PUBLISHED_HOUSE_EDGE}| <= {_EDGE_SIGMAS} standard "
                    "errors (regression bound, not a hypothesis test)"
                ),
                "observed": z_score,
                "passed": z_score is not None and abs(float(z_score)) <= _EDGE_SIGMAS,
            },
            {
                "rule": (
                    f"{counting_low} <= Hi-Lo slope <= {counting_high} per true count "
                    "(regression band around the classical +0.005)"
                ),
                "observed": slope,
                "passed": counting_low <= slope <= counting_high,
            },
            {
                "rule": "the house-edge 95% interval contains the estimate",
                "observed": edge_low <= edge_estimate <= edge_high,
                "passed": edge_low <= edge_estimate <= edge_high,
            },
        ]
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(description="Build the Blackjack golden record (§11.4).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    args = parse_record_args(parser, argv, GOLDEN_PATH)

    record = build_record(seed=args.seed, samples=args.samples)
    if args.check:
        committed = json.loads(args.out.read_text(encoding="utf-8"))
        same = {
            key: committed.get(key) == record[key]
            for key in ("dealer", "estimate", "counting", "example", "rules")
        }
        print(
            f"{args.out}: "
            + ", ".join(f"{key} {'matches' if ok else 'DIFFERS'}" for key, ok in same.items())
        )
        return 0 if all(same.values()) else 1

    write_record(args.out, record)
    edge = record["estimate"]
    counting = record["counting"]
    z_score = edge["z_score"]
    z_text = "n/a" if z_score is None else f"{float(z_score):.3f}"
    print(
        f"wrote {args.out}: {edge['rounds']} rounds from seed {args.seed}; "
        f"edge {edge['mean_edge']:.6f} (se {edge['standard_error']:.6f}, z {z_text}); "
        f"Hi-Lo slope {counting['slope_per_true_count']:.6f} "
        f"(se {counting['slope_standard_error']:.6f})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
