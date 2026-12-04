"""The Blackjack golden record: its metadata, its acceptance rules, and its rebuild.

Handoff §11.4. The record holds three computed numbers -- the exact dealer
final-total distributions by upcard (infinite-deck and six-deck, plus the
single-deck model the classical published table describes), our own
basic-strategy house edge for the repository's six-deck ruleset measured on the
rule core with the agents lane's chart, and a Hi-Lo true-count slope measured on
dealt-down shoes. Everything here is cheap arithmetic over the committed record
plus a one-round replay of its worked example through the rule core; the
million-round rebuild is marked ``slow``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gnn_cards.agents.rules.blackjack_basic import basic_strategy_action
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree
from gnn_cards.games import decode
from gnn_cards.games.blackjack import rules as blackjack
from gnn_cards.validation import blackjack_golden
from gnn_cards.validation.golden import load_record

_RANKS = {*"23456789", "T", "J", "Q", "K", "A"}
_SUITS = {"s", "h", "d", "c"}


def _card(deck: DeckSpec, value: int) -> int:
    """Return one instance of ``value`` (2..11) from the deck's rank-major order."""
    index = 12 if value == 11 else value - 2
    return index * 4


def test_the_record_names_its_seed_sample_and_command() -> None:
    record = load_record("blackjack")
    assert record["record"] == blackjack_golden.RECORD_NAME == "blackjack-dealer-edge-counting"
    assert record["game"] == "blackjack"
    assert record["deck"] == "repeat(french52,6)"
    assert record["spec"].startswith("handoff §11.4")
    assert record["root_seed"] == blackjack_golden.DEFAULT_SEED
    assert record["samples"] == blackjack_golden.DEFAULT_SAMPLES >= 1_000_000
    assert f"--seed {record['root_seed']} --samples {record['samples']}" in record["generated_by"]
    assert record["bit_generator"] == "PCG64DXSM"
    assert record["rules"]["decks"] == blackjack.DECKS == 6
    assert record["rules"]["blackjack_pays"] == 1.5
    assert record["rules"]["surrender"].startswith("late")


def test_the_dealer_distributions_are_exact_and_sum_to_one() -> None:
    dealer = load_record("blackjack")["dealer"]
    assert dealer["totals"] == ["17", "18", "19", "20", "21", "bust"]
    assert set(dealer["systems"]) == {"infinite", "single_deck", "six_deck"}
    for name, system in dealer["systems"].items():
        assert set(system["by_upcard"]) == {"2", "3", "4", "5", "6", "7", "8", "9", "ten", "ace"}
        for label, distribution in system["by_upcard"].items():
            assert set(distribution) == set(dealer["totals"])
            assert sum(distribution.values()) == pytest.approx(1.0, abs=1e-9), (name, label)
            assert all(0.0 <= probability <= 1.0 for probability in distribution.values())
    # The same DP that produced the record still reproduces the dealer section.
    assert blackjack_golden.dealer_report() == dealer


def test_the_published_table_is_the_single_deck_distribution() -> None:
    comparison = load_record("blackjack")["dealer"]["comparison"]
    assert comparison["published_model"] == "single_deck"
    limits = comparison["max_abs_difference"]
    tolerance = blackjack_golden._BUST_TOLERANCE
    assert limits["single_deck"] <= tolerance
    # The published digits are neither the infinite-deck limit nor the six-deck
    # shoe, and the record keeps them as published rather than adjusting them.
    assert limits["infinite"] > tolerance
    assert limits["six_deck"] > tolerance
    published = load_record("blackjack")["dealer"]["published_s17_bust"]
    assert published == blackjack_golden._PUBLISHED_S17_BUST
    by_upcard = comparison["by_upcard"]
    assert set(by_upcard) == set(published)
    for label, entry in by_upcard.items():
        assert entry["published"] == published[label]
        for name in ("infinite", "single_deck", "six_deck"):
            computed = entry["computed"][name]
            assert entry["difference"][name] == pytest.approx(computed - published[label])
            if name == "single_deck":
                assert abs(entry["difference"][name]) <= tolerance


def test_the_house_edge_estimate_is_internally_consistent() -> None:
    record = load_record("blackjack")
    edge = record["estimate"]
    assert edge["rounds"] == record["samples"]
    assert edge["published_point"] == blackjack_golden._PUBLISHED_HOUSE_EDGE
    assert edge["acceptance_band"] == list(blackjack_golden._HOUSE_EDGE_BAND)
    low, high = edge["ci95"]
    error = 1.96 * edge["standard_error"]
    assert low == pytest.approx(edge["mean_edge"] - error)
    assert high == pytest.approx(edge["mean_edge"] + error)
    assert low <= edge["mean_edge"] <= high
    assert edge["z_score"] == pytest.approx(
        (edge["mean_edge"] - edge["published_point"]) / edge["standard_error"]
    )
    assert edge["wins"] + edge["losses"] + edge["pushes"] == edge["rounds"]
    assert edge["win_rate"] + edge["loss_rate"] + edge["push_rate"] == pytest.approx(1.0)
    assert edge["win_rate"] == pytest.approx(edge["wins"] / edge["rounds"])
    assert edge["loss_rate"] == pytest.approx(edge["losses"] / edge["rounds"])
    assert 0.0 <= edge["surrender_rate"] <= 1.0


def test_the_counting_slope_is_internally_consistent() -> None:
    record = load_record("blackjack")
    counting = record["counting"]
    assert counting["rounds"] == record["samples"]
    assert counting["penetration"] == blackjack_golden._PENETRATION
    assert counting["classical_slope"] == blackjack_golden._CLASSICAL_COUNTING_SLOPE
    assert counting["acceptance_band"] == list(blackjack_golden._COUNTING_SLOPE_BAND)
    low, high = counting["slope_ci95"]
    error = 1.96 * counting["slope_standard_error"]
    assert low == pytest.approx(counting["slope_per_true_count"] - error)
    assert high == pytest.approx(counting["slope_per_true_count"] + error)
    assert low <= counting["slope_per_true_count"] <= high
    assert counting["shoes"] >= 1
    buckets = counting["by_true_count"]
    assert sum(bucket["rounds"] for bucket in buckets.values()) == counting["rounds"]
    assert all(bucket["rounds"] >= 1 for bucket in buckets.values())


def test_the_acceptance_rules_are_recorded_and_consistent() -> None:
    record = load_record("blackjack")
    checks = record["checks"]["acceptance"]
    assert len(checks) == 7
    for check in checks:
        assert set(check) == {"rule", "observed", "passed"}
        assert isinstance(check["rule"], str) and check["rule"]
        assert isinstance(check["passed"], bool)

    def find(fragment: str) -> dict:
        matches = [check for check in checks if fragment in check["rule"]]
        assert len(matches) == 1, (fragment, [check["rule"] for check in checks])
        return matches[0]

    dealer = record["dealer"]
    limits = dealer["comparison"]["max_abs_difference"]
    tolerance = blackjack_golden._BUST_TOLERANCE
    edge = record["estimate"]
    counting = record["counting"]

    sums = find("sums to 1")
    assert sums["passed"] == all(
        sum(distribution.values()) == pytest.approx(1.0, abs=1e-9)
        for system in dealer["systems"].values()
        for distribution in system["by_upcard"].values()
    )
    single = find("single-deck distribution")
    assert single["observed"] == limits["single_deck"]
    assert single["passed"] == (limits["single_deck"] <= tolerance)
    not_published = find("not the infinite-deck")
    assert not_published["observed"] == {
        "infinite": limits["infinite"],
        "six_deck": limits["six_deck"],
    }
    assert not_published["passed"] == (
        limits["infinite"] > tolerance and limits["six_deck"] > tolerance
    )
    band = find("published 6D/S17/DAS/LS/3:2 band")
    assert band["observed"] == edge["mean_edge"]
    band_low, band_high = blackjack_golden._HOUSE_EDGE_BAND
    assert band["passed"] == (band_low <= edge["mean_edge"] <= band_high)
    regression = find("standard errors")
    assert regression["passed"] == (
        edge["z_score"] is not None
        and abs(edge["z_score"]) <= blackjack_golden._EDGE_SIGMAS
    )
    slope = find("Hi-Lo slope")
    assert slope["observed"] == counting["slope_per_true_count"]
    slope_low, slope_high = blackjack_golden._COUNTING_SLOPE_BAND
    assert slope["passed"] == (
        slope_low <= counting["slope_per_true_count"] <= slope_high
    )
    interval = find("95% interval contains the estimate")
    assert interval["passed"] is True


def test_the_worked_example_replays_through_the_rule_core() -> None:
    record = load_record("blackjack")
    example = record["example"]
    assert example["deal_id"] == 0
    deck = load_deck(record["deck"])
    registry = CRNRegistry(SeedTree(record["root_seed"]))
    shoe = blackjack_golden._shuffled_shoe(deck, registry, example["deal_id"])
    policy = blackjack_golden._chart_policy(deck)
    basket = blackjack.play_out(deck, shoe, n_seats=1, policies=[policy])
    assert example["shoe_prefix"] == [
        decode.card_attributes(deck, card) for card in shoe[: basket.draws_used]
    ]
    seat = basket.seats[0]
    assert len(example["player_hands"]) == len(seat.hands)
    for shown, hand in zip(example["player_hands"], seat.hands, strict=True):
        assert shown["cards"] == [decode.card_attributes(deck, card) for card in hand.cards]
        assert shown["total"] == hand.total
        assert shown["stake"] == hand.stake
        assert shown["outcome"] == hand.outcome
        assert shown["payoff"] == hand.payoff
    assert example["dealer"]["upcard"] == decode.card_attributes(deck, basket.dealer[0])
    assert example["dealer"]["cards"] == [
        decode.card_attributes(deck, card) for card in basket.dealer
    ]
    assert example["dealer"]["total"] == basket.dealer_total
    assert example["dealer"]["natural"] == basket.dealer_natural
    assert example["decisions"] == [list(entry) for entry in basket.decisions[0]]
    assert example["seat_payoff"] == seat.payoff
    for face in example["shoe_prefix"]:
        assert set(face) == {"rank", "suit"}
        assert face["rank"] in _RANKS
        assert face["suit"] in _SUITS


def test_the_chart_policy_maps_the_chart_onto_the_offered_options() -> None:
    assert load_record("blackjack")["deck"] == "repeat(french52,6)"
    deck = load_deck("repeat(french52,6)")
    policy = blackjack_golden._chart_policy(deck)

    def decide(values: tuple[int, ...], upcard: int, options: tuple[str, ...]) -> str:
        hand = blackjack.Hand(cards=tuple(_card(deck, value) for value in values))
        return policy(0, 0, hand, upcard, options)

    assert decide((10, 10), 6, ("hit", "stand")) == "stand"
    assert decide((11, 6), 4, ("hit", "stand", "double")) == "double"
    assert decide((8, 8), 6, ("hit", "stand", "double", "split")) == "split"
    assert decide((10, 6), 10, ("hit", "stand", "surrender")) == "surrender"
    # The fallbacks: a cell the chart would surrender but the rules do not offer
    # falls back to hit, and a pair that cannot split falls back to hit.
    assert decide((10, 6), 10, ("hit", "stand")) == "hit"
    assert decide((8, 8), 6, ("hit", "stand")) == "hit"
    # The wrapper reads the agents lane's chart rather than a private copy.
    assert blackjack.hand_total(deck, (_card(deck, 10), _card(deck, 6))) == 16
    assert basic_strategy_action(16, False, 10, None) == "surrender"


def test_the_cli_writes_and_checks_a_small_record(tmp_path: Path) -> None:
    out = tmp_path / "blackjack.json"
    assert blackjack_golden.main(["--seed", "7", "--samples", "400", "--out", str(out)]) == 0
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["samples"] == 400
    assert written["root_seed"] == 7
    assert written["estimate"]["rounds"] == 400
    code = blackjack_golden.main(
        ["--seed", "7", "--samples", "400", "--out", str(out), "--check"]
    )
    assert code == 0


def test_the_optional_experiments_are_recorded_as_not_run() -> None:
    not_run = load_record("blackjack")["not_run"]
    assert not_run and all(entry["status"] == "not_run" for entry in not_run)
    entry = not_run[0]
    assert str(blackjack_golden._NOT_RUN_SAMPLES) in entry["command"]
    assert entry["reason"]


@pytest.mark.slow
def test_the_blackjack_record_rebuilds() -> None:
    record = load_record("blackjack")
    rebuilt = blackjack_golden.build_record(
        seed=record["root_seed"],
        samples=record["samples"],
    )
    for key in ("dealer", "estimate", "counting", "example", "rules"):
        assert rebuilt[key] == record[key]
