"""The baccarat golden record: the exact eight-deck edges, enumerated.

Handoff §11.5. Baccarat's bet is the only decision the game offers, so the
classical validation for it is the *exact* per-bet house edge, not an estimate:
this module enumerates the coup over the shoe's ten value classes with
falling-factorial weights, resolves the draws through the rules' own tableau
(:func:`gnn_cards.games.baccarat.rules.player_draws` / ``banker_draws`` /
``outcome``), and compares the result both to §11.5's published targets and to
the independent analyzer in :mod:`gnn_cards.eval.baccarat_exact`. There is no
Monte Carlo in this record, and its rebuild is cheap enough not to need a
``slow`` marker: the enumeration costs about one second.

The value classes are counted from the committed shoe through the shared view
(:func:`gnn_cards.decks.views.baccarat_value`), never by arithmetic on ranks, so
a wrong value table moves this record rather than hiding behind it.

The record also carries the engine's own receipt: two fixed-bet seats play
``ENGINE_DEALS`` deals through the L3 orchestrator, and every deal is resolved
again through the rule core, so the two paths must agree card for card, payoff
for payoff, and settlement index for settlement index.
"""

from __future__ import annotations

import argparse
import hashlib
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
from gnn_cards.decks import views
from gnn_cards.engine.hooks import IllegalActionError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.eval.baccarat_exact import _banker_draws as _analyzer_banker_draws
from gnn_cards.eval.baccarat_exact import edges as _analyzer_edges
from gnn_cards.eval.baccarat_exact import outcome_probabilities as _analyzer_probabilities
from gnn_cards.games import load_game
from gnn_cards.games.baccarat import hooks as baccarat_hooks
from gnn_cards.games.baccarat import rules
from gnn_cards.games.decode import card_attributes
from gnn_cards.validation.golden import GOLDEN_DIR, parse_record_args, write_record

__all__ = [
    "DEFAULT_DECKS",
    "DEFAULT_SEED",
    "ENGINE_DEALS",
    "GOLDEN_PATH",
    "RECORD_NAME",
    "SHOE",
    "TARGETS",
    "build_record",
    "exact_edges",
    "exact_probabilities",
    "main",
    "value_counts",
]

RECORD_NAME: Final[str] = "baccarat-exact-edges"
GOLDEN_PATH: Final[Path] = GOLDEN_DIR / "baccarat.json"
SHOE: Final[str] = "repeat(french52,8)"
DEFAULT_DECKS: Final[int] = 8
DEFAULT_SEED: Final[int] = 20261102
ENGINE_DEALS: Final[int] = 24

#: §11.5's published targets and the tolerance each is checked at. The banker and
#: player edges are published to four decimals; the tie edge is published as
#: 14.4 %, one decimal, so its tolerance is 5e-4 rather than 1e-4.
TARGETS: Final[tuple[tuple[str, float, float], ...]] = (
    ("banker", 0.0106, 1e-4),
    ("player", 0.0124, 1e-4),
    ("tie", 0.1440, 5e-4),
)

#: The rules-driven enumeration and the independent analyzer must agree to here.
_ANALYZER_TOLERANCE: Final[float] = 1e-12


def value_counts(decks: int = DEFAULT_DECKS, *, shoe: str = SHOE) -> dict[int, int]:
    """Return the shoe's ten value-class counts, read from the deck's own view."""
    if decks <= 0:
        raise ValueError("decks must be positive")
    if decks != DEFAULT_DECKS:
        raise ValueError(
            f"the committed shoe is {DEFAULT_DECKS} decks; {decks} needs its own shoe file"
        )
    deck = load_deck(shoe)
    values = views.baccarat_value(deck)
    counts = [0] * 10
    for instance in deck.instances():
        counts[int(values[deck.type_of(int(instance))])] += 1
    return dict(enumerate(counts))


def exact_probabilities(decks: int = DEFAULT_DECKS) -> dict[str, float]:
    """Return the exact player/banker/tie probabilities by enumeration.

    The walk visits every ordered sequence of card *values* the opening four
    cards can form, weighting each by the product of the remaining-count ratios,
    and then follows the tableau: a two-card 8 or 9 ends the coup, the player
    draws on 0..5, and the banker draws under :func:`rules.banker_draws` (or, when
    the player stood, on 0..5). No sample is drawn and no card order is fixed:
    every coup the shoe can deal is counted with its exact probability.
    """
    counts = value_counts(decks)
    remaining_all = sum(counts.values())
    wins = {rules.PLAYER: 0.0, rules.BANKER: 0.0, rules.TIE: 0.0}

    def settle(player_total: int, banker_total: int, weight: float) -> None:
        wins[rules.outcome(player_total, banker_total)] += weight

    def finish(
        counts: dict[int, int],
        remaining: int,
        weight: float,
        player_total: int,
        banker_total: int,
    ) -> None:
        """Deal the third cards the tableau calls for, then settle."""
        if views.baccarat_natural(player_total, n_cards=2) or views.baccarat_natural(
            banker_total, n_cards=2
        ):
            settle(player_total, banker_total, weight)
            return
        if rules.player_draws(player_total, natural=False):
            for third in range(10):
                available = counts[third]
                if available == 0:
                    continue
                counts[third] = available - 1
                chance = weight * available / remaining
                drawn = (player_total + third) % 10
                if rules.banker_draws(banker_total, third):
                    for banker_third in range(10):
                        spare = counts[banker_third]
                        if spare == 0:
                            continue
                        settle(
                            drawn,
                            (banker_total + banker_third) % 10,
                            chance * spare / (remaining - 1),
                        )
                else:
                    settle(drawn, banker_total, chance)
                counts[third] = available
            return
        if banker_total <= rules.BANKER_DRAWS_THROUGH:
            for third in range(10):
                available = counts[third]
                if available == 0:
                    continue
                counts[third] = available - 1
                settle(
                    player_total,
                    (banker_total + third) % 10,
                    weight * available / remaining,
                )
                counts[third] = available
            return
        settle(player_total, banker_total, weight)

    def walk(
        counts: dict[int, int],
        remaining: int,
        weight: float,
        player: tuple[int, ...],
        banker: tuple[int, ...],
    ) -> None:
        """Deal the opening four cards, player first, then let the tableau finish."""
        dealt = len(player) + len(banker)
        if dealt == 4:
            finish(
                counts,
                remaining,
                weight,
                sum(player) % 10,
                sum(banker) % 10,
            )
            return
        for value in range(10):
            available = counts[value]
            if available == 0:
                continue
            counts[value] = available - 1
            chance = weight * available / remaining
            if dealt % 2 == 0:
                walk(counts, remaining - 1, chance, (*player, value), banker)
            else:
                walk(counts, remaining - 1, chance, player, (*banker, value))
            counts[value] = available

    walk(dict(counts), remaining_all, 1.0, (), ())
    return wins


def exact_edges(
    *,
    decks: int = DEFAULT_DECKS,
    commission: float = rules.BANKER_COMMISSION,
    tie_payout: float = rules.TIE_PAYOUT,
    probabilities: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Return the exact house edge per bet unit (``-EV``, positive is the house's)."""
    probs = exact_probabilities(decks) if probabilities is None else dict(probabilities)
    player_ev = probs[rules.PLAYER] - probs[rules.BANKER]
    banker_ev = (1.0 - commission) * probs[rules.BANKER] - probs[rules.PLAYER]
    tie_ev = (tie_payout + 1.0) * probs[rules.TIE] - 1.0
    return {rules.BANKER: -banker_ev, rules.PLAYER: -player_ev, rules.TIE: -tie_ev}


def _tableau() -> dict[str, list[bool]]:
    """The banker's draw decision cell by cell: one row per two-card banker total."""
    return {
        str(banker_total): [rules.banker_draws(banker_total, third) for third in range(10)]
        for banker_total in range(10)
    }


def _analyzer_check(
    probabilities: Mapping[str, float], edges: Mapping[str, float]
) -> dict[str, Any]:
    """Compare the rules-driven enumeration with the independent analyzer."""
    analyzer_probabilities = dict(_analyzer_probabilities(DEFAULT_DECKS))
    analyzer_edges = dict(_analyzer_edges())
    difference = max(
        abs(probabilities[bet] - analyzer_probabilities[bet])
        for bet in (rules.PLAYER, rules.BANKER, rules.TIE)
    )
    edge_difference = max(
        abs(edges[bet] - analyzer_edges[bet]) for bet in (rules.PLAYER, rules.BANKER, rules.TIE)
    )
    differences = sum(
        1
        for banker_total in range(10)
        for third in range(10)
        if rules.banker_draws(banker_total, third) != _analyzer_banker_draws(banker_total, third)
    )
    return {
        "source": "gnn_cards.eval.baccarat_exact",
        "probabilities": analyzer_probabilities,
        "edges": analyzer_edges,
        "max_probability_difference": difference,
        "max_edge_difference": edge_difference,
        "tableau_cells": 100,
        "tableau_differences": differences,
    }


class _FixedBetAgent:
    """An agent that always places the bet it was built with."""

    compute_budget = ComputeBudget()

    def __init__(self, bet: str) -> None:
        self.bet = bet

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        del game_info, rng
        self.seat = seat

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        del obs
        if self.bet not in legal.actions:
            raise IllegalActionError(f"{self.bet} is not one of {legal.actions}")
        return self.bet

    def observe(self, event: PublicOrPrivateEvent) -> None:
        del event

    def end_episode(self, payoff: float) -> None:
        del payoff

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        """The engine receipt decides one seat at a time; there is no batch path."""
        del obs, legal_mask
        raise NotImplementedError("_FixedBetAgent has no batch_act; call act per observation")


def _engine_check(seed: int, deals: int) -> dict[str, Any]:
    """Play engine episodes and resolve every shoe again through the rule core."""
    if deals < 1:
        raise ValueError("deals must be positive")
    game = load_game("baccarat")
    registry = CRNRegistry(SeedTree(seed))
    bets = (rules.BANKER, rules.TIE)
    orchestrator = Orchestrator(
        game,
        [_FixedBetAgent(bets[0]), _FixedBetAgent(bets[1])],
        SeedTree(seed),
        stream_events=False,
    )
    outcomes = {rules.PLAYER: 0, rules.BANKER: 0, rules.TIE: 0}
    card_counts: dict[str, int] = {}
    mismatches: list[int] = []
    digest = hashlib.sha256()
    for deal_id in range(deals):
        result, state, _ = orchestrator.run_episode(deal_id)
        shuffled = [
            int(card)
            for card in fisher_yates(
                [int(card) for card in game.spec.instances()], registry.deck(deal_id)
            )
        ]
        coup = rules.resolve_coup(game.spec, tuple(shuffled))
        expected_payoffs = {seat: rules.payoff(bets[seat], coup.outcome) for seat in range(2)}
        observation = game.hooks.observation(state, 0)
        agreed = (
            state.zones["player"].cards == coup.player
            and state.zones["banker"].cards == coup.banker
            and dict(result.payoffs) == expected_payoffs
            and observation.private["model_observation_indices"]
            == [baccarat_hooks.settlement_index(bets[0], coup.outcome)]
            and observation.private["payout"] == expected_payoffs[0]
        )
        if not agreed:
            mismatches.append(deal_id)
        outcomes[coup.outcome] += 1
        card_counts[str(coup.cards_used)] = card_counts.get(str(coup.cards_used), 0) + 1
        digest.update(
            f"{deal_id}:{coup.outcome}:{coup.cards_used}:"
            f"{result.payoffs[0]}:{result.payoffs[1]}".encode()
        )
    return {
        "deals": deals,
        "bets": list(bets),
        "agree": not mismatches and len(outcomes) == 3,
        "mismatches": mismatches,
        "outcomes": outcomes,
        "card_counts": card_counts,
        "digest": digest.hexdigest(),
    }


def _instance(deck: DeckSpec, rank: str, suit: str) -> int:
    """Return the instance whose declared attributes are ``rank`` and ``suit``."""
    for instance in deck.instances():
        attributes = deck.card_attributes(int(instance))
        if str(attributes["rank"]) == rank and str(attributes["suit"]) == suit:
            return int(instance)
    raise ValueError(f"{deck.name} has no {rank}{suit}")


def _example() -> dict[str, Any]:
    """One worked coup, in symbolic cards, resolved through the rule core."""
    deck = load_deck(SHOE)
    cards = (
        _instance(deck, "4", "c"),
        _instance(deck, "2", "d"),
        _instance(deck, "4", "h"),
        _instance(deck, "3", "s"),
    )
    coup = rules.resolve_coup(deck, cards)
    return {
        "deal_order": [card_attributes(deck, card) for card in cards],
        "player_total": coup.player_total,
        "banker_total": coup.banker_total,
        "natural": coup.natural,
        "outcome": coup.outcome,
        "cards_used": coup.cards_used,
        # The o_m0 value each bet would observe, and what it would be paid.
        "settlement": {
            bet: baccarat_hooks.settlement_index(bet, coup.outcome) for bet in rules.BETS
        },
        "payouts": {bet: rules.payoff(bet, coup.outcome) for bet in rules.BETS},
    }


def _checks(
    probabilities: Mapping[str, float],
    edges: Mapping[str, float],
    analyzer: Mapping[str, Any],
    engine: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the acceptance rules with their observed outcome."""
    acceptance: list[dict[str, Any]] = [
        {
            "rule": "the exact probabilities sum to one",
            "observed": sum(probabilities.values()),
            "passed": abs(sum(probabilities.values()) - 1.0) <= _ANALYZER_TOLERANCE,
        }
    ]
    for bet, target, tolerance in TARGETS:
        acceptance.append(
            {
                "rule": f"the {bet} edge matches handoff §11.5's target to tolerance "
                f"{tolerance:g}",
                "observed": edges[bet],
                "target": target,
                "passed": abs(edges[bet] - target) <= tolerance,
            }
        )
    acceptance.append(
        {
            "rule": f"the rules-driven enumeration equals the independent analyzer to "
            f"{_ANALYZER_TOLERANCE:g}",
            "observed": max(
                float(analyzer["max_probability_difference"]),
                float(analyzer["max_edge_difference"]),
            ),
            "passed": float(analyzer["max_probability_difference"]) <= _ANALYZER_TOLERANCE
            and float(analyzer["max_edge_difference"]) <= _ANALYZER_TOLERANCE,
        }
    )
    acceptance.append(
        {
            "rule": "every banker tableau cell equals the analyzer's",
            "observed": analyzer["tableau_differences"],
            "passed": analyzer["tableau_differences"] == 0,
        }
    )
    acceptance.append(
        {
            "rule": "the engine path and the rule core agree on every deal, settlement "
            "indices included",
            "observed": engine["agree"],
            "passed": bool(engine["agree"]),
        }
    )
    return {"acceptance": acceptance}


def build_record(*, seed: int = DEFAULT_SEED, deals: int = ENGINE_DEALS) -> dict[str, Any]:
    """Enumerate the exact edges and return the §11.5 record."""
    probabilities = exact_probabilities(DEFAULT_DECKS)
    edges = exact_edges(probabilities=probabilities)
    analyzer = _analyzer_check(probabilities, edges)
    engine = _engine_check(seed, deals)
    deck = load_deck(SHOE)
    return {
        "record": RECORD_NAME,
        "spec": "handoff §11.5 (fixed-rule baccarat; exact edges by enumeration)",
        "game": "baccarat",
        "deck": SHOE,
        "method": "exact enumeration over the ten value classes, no Monte Carlo",
        "generated_by": (
            "PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.baccarat_golden "
            f"--seed {seed} --deals {deals}"
        ),
        "root_seed": seed,
        "bit_generator": SeedTree(seed).manifest()["bit_generator"],
        "rules": dict(rules.BACCARAT_RULES)
        | {
            "bets": list(rules.BETS),
            "shoe_instances": deck.n_instances,
            "value_counts": {str(value): count for value, count in value_counts().items()},
        },
        "enumeration": {
            "value_classes": 10,
            "opening_sequences": 10**4,
            # Stored rounded, so the record stays readable and its rebuild stable;
            # the unrounded values are what `analyzer` and `checks` compare.
            "rounded_to": 12,
            "probabilities": {
                bet: round(probabilities[bet], 12)
                for bet in (rules.PLAYER, rules.BANKER, rules.TIE)
            },
            "edges": {
                bet: round(edges[bet], 12) for bet in (rules.BANKER, rules.PLAYER, rules.TIE)
            },
            "targets": {bet: target for bet, target, _ in TARGETS},
            "tableau": _tableau(),
        },
        "analyzer": analyzer,
        "engine_check": engine,
        "checks": _checks(probabilities, edges, analyzer, engine),
        "example": _example(),
        "references": [
            "Handoff §11.5 (baccarat: fixed rules, exact edges to four decimals by "
            "enumeration)",
            "The eight-deck Punto Banco tableau as published (banker draws on 0..2 "
            "always, and against the player's third card as tabled)",
        ],
        "notes": [
            "The numbers are enumerated, not sampled: every ordered opening sequence "
            "of card values is weighted by its exact falling-factorial probability, "
            "and the third cards follow the tableau. Nothing here depends on a seed; "
            "the seed is recorded for the engine receipt only.",
            "The tie edge is checked at 5e-4 because §11.5 publishes it to one "
            "decimal (14.4 %), while the banker and player edges are published to "
            "four and checked at 1e-4.",
            "The engine receipt plays two fixed-bet seats (banker and tie) so both a "
            "paid and a pushed bet appear; it compares the dealt cards, the payoffs "
            "and the settlement index of seat 0 with the rule core on the same shoe.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Check the bundled record, or write a new record to an explicit path."""
    parser = argparse.ArgumentParser(description="Build the baccarat golden record (§11.5).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--deals", type=int, default=ENGINE_DEALS)
    args = parse_record_args(parser, argv, GOLDEN_PATH)

    record = build_record(seed=args.seed, deals=args.deals)
    if args.check:
        committed = json.loads(args.out.read_text(encoding="utf-8"))
        same = {
            key: committed.get(key) == record[key]
            for key in ("enumeration", "analyzer", "engine_check", "checks", "example")
        }
        print(
            f"{args.out}: "
            + ", ".join(f"{key} {'matches' if ok else 'DIFFERS'}" for key, ok in same.items())
        )
        return 0 if all(same.values()) else 1

    write_record(args.out, record)
    edges = record["enumeration"]["edges"]
    print(
        f"wrote {args.out}: exact edges banker {edges['banker']:.6%}, "
        f"player {edges['player']:.6%}, tie {edges['tie']:.6%}; "
        f"engine receipt {record['engine_check']['deals']} deals "
        f"({record['engine_check']['digest'][:16]})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    sys.exit(main())
