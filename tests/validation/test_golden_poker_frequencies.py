"""The §11.1/§11.2 golden record: exact frequencies, checked against a rebuild.

The record's claim is the published tables, produced by the exact rank-pattern
decomposition.  This test replays the acceptance rules, re-derives the counts in
process, asserts the famous exact odds, and rebuilds the record to compare it
with the committed file.  The rebuild costs about ten seconds -- the full
C(52, 5) enumeration dominates -- so this is the most expensive record test in
the suite, but it is not marked slow.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from gnn_cards.eval.card_ids import N_FRENCH52
from gnn_cards.eval.poker_counts import (
    FIVE_CARDS,
    SEVEN_CARDS,
    five_card_class_counts,
    seven_card_class_counts,
    starting_hand_totals,
)
from gnn_cards.validation.poker_frequencies_golden import (
    ALPHA,
    CLASSIFIER_SAMPLE,
    FULL_SCALE_DEALS,
    GOLDEN_PATH,
    MONTE_CARLO_DEALS,
    PUBLISHED_FIVE_CARD,
    PUBLISHED_SEVEN_CARD,
    RECORD_NAME,
    build_record,
    comparable,
)

RECORD: dict[str, Any] = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rebuilt() -> dict[str, Any]:
    """Return the record as this tree computes it (about ten seconds)."""
    return build_record()


def test_the_record_names_its_method_and_command() -> None:
    assert RECORD["record"] == RECORD_NAME
    assert "11.1" in RECORD["spec"] and "11.2" in RECORD["spec"]
    assert "decomposition" in RECORD["method"]
    assert "exact" in RECORD["method"]
    assert "gnn_cards.validation.poker_frequencies_golden" in RECORD["generated_by"]
    assert RECORD["five_card"]["sets"] == 2_598_960
    assert RECORD["seven_card"]["sets"] == 133_784_560


def test_every_acceptance_rule_passed() -> None:
    acceptance = RECORD["checks"]["acceptance"]
    assert len(acceptance) == 9, "every rule must be recorded, not just the verdict"
    assert all(rule["passed"] for rule in acceptance), [
        rule["rule"] for rule in acceptance if not rule["passed"]
    ]
    assert RECORD["checks"]["passed"] is True


def test_the_stored_counts_are_the_published_tables_and_a_fresh_computation() -> None:
    assert RECORD["five_card"]["counts"] == PUBLISHED_FIVE_CARD
    assert RECORD["seven_card"]["counts"] == PUBLISHED_SEVEN_CARD
    assert RECORD["five_card"]["counts"] == five_card_class_counts()
    assert RECORD["seven_card"]["counts"] == seven_card_class_counts()
    assert sum(RECORD["five_card"]["counts"].values()) == math.comb(N_FRENCH52, FIVE_CARDS)
    assert sum(RECORD["seven_card"]["counts"].values()) == math.comb(N_FRENCH52, SEVEN_CARDS)


def test_the_stored_frequencies_are_the_counts_over_the_sets() -> None:
    for key, sets in (("five_card", 2_598_960), ("seven_card", 133_784_560)):
        for name, count in RECORD[key]["counts"].items():
            assert RECORD[key]["frequencies"][name] == round(count / sets, 12)


def test_the_famous_exact_odds_hold() -> None:
    """The odds every published table quotes, as exact integer divisions."""
    five = RECORD["five_card"]["counts"]
    assert 2_598_960 / five["straight_flush"] == 64_974
    assert 2_598_960 / five["four_of_a_kind"] == 4_165
    assert five["full_house"] == 13 * math.comb(4, 3) * 12 * math.comb(4, 2)
    assert five["flush"] == 4 * math.comb(13, 5) - 40


def test_the_full_enumeration_agrees_and_is_recorded() -> None:
    enumeration = RECORD["five_card"]["enumeration"]
    assert enumeration["sets"] == 2_598_960
    assert enumeration["counts"] == RECORD["five_card"]["counts"]
    assert enumeration["route"] == "gnn_cards.eval.evaluators.enumerate_five_card_counts"


def test_the_classifier_sample_is_not_vacuous() -> None:
    sample = RECORD["classifier_sample"]
    assert sample["hands"] == CLASSIFIER_SAMPLE
    assert sample["seed"] == RECORD["root_seed"]
    assert sample["agree"] is True
    assert sample["disagreements"] == []
    assert len(sample["classes_seen"]) >= 6, list(sample["classes_seen"])
    assert sum(sample["classes_seen"].values()) == CLASSIFIER_SAMPLE


def test_the_monte_carlo_run_passed_and_the_full_scale_counterpart_is_not_run() -> None:
    monte_carlo = RECORD["monte_carlo"]
    assert monte_carlo["deals"] == MONTE_CARLO_DEALS == 200_000
    assert monte_carlo["dof"] == 8
    assert monte_carlo["alpha"] == ALPHA == 0.001
    assert monte_carlo["passed"] is True
    assert monte_carlo["upper_tail_probability"] > ALPHA
    assert sum(monte_carlo["observed"].values()) == MONTE_CARLO_DEALS
    full_scale = monte_carlo["full_scale"]
    assert full_scale["deals"] == FULL_SCALE_DEALS == 100_000_000
    assert full_scale["status"] == "not_run"
    assert str(FULL_SCALE_DEALS) in full_scale["command"]
    assert "exact enumeration match" in full_scale["reason"]


def test_the_starting_hands_are_the_handoff_numbers() -> None:
    assert RECORD["starting_hands"] == starting_hand_totals()
    assert RECORD["starting_hands"] == {
        "classes": 169,
        "pair": 78,
        "suited": 312,
        "offsuit": 936,
        "combos": 1_326,
    }


def test_the_rebuild_matches_the_committed_record(rebuilt: dict[str, Any]) -> None:
    stored = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert comparable(rebuilt) == comparable(stored)
