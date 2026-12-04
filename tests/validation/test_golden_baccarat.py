"""The baccarat golden record: its enumeration, its rules, and its rebuild.

Handoff §11.5. The record is exact: the enumeration visits every ordered opening
value sequence with its falling-factorial weight, so its rebuild runs unmarked in
about a second rather than behind ``slow``. These tests check the record's shape,
its acceptance rules, its agreement with the independent analyzer, its engine
receipt, and that a rebuild reproduces the committed numbers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.eval.baccarat_exact import edges as analyzer_edges
from gnn_cards.eval.baccarat_exact import outcome_probabilities as analyzer_probabilities
from gnn_cards.games.baccarat import hooks, rules
from gnn_cards.validation import baccarat_golden
from gnn_cards.validation.golden import load_record


def _instance(deck: DeckSpec, rank: str, suit: str) -> int:
    """Return the instance whose declared attributes are ``rank`` and ``suit``."""
    for instance in deck.instances():
        attributes = deck.card_attributes(int(instance))
        if str(attributes["rank"]) == rank and str(attributes["suit"]) == suit:
            return int(instance)
    raise AssertionError(f"{deck.name} has no {rank}{suit}")


def test_the_record_names_its_method_seed_and_command() -> None:
    record = load_record("baccarat")
    assert record["record"] == baccarat_golden.RECORD_NAME == "baccarat-exact-edges"
    assert record["game"] == "baccarat"
    assert record["deck"] == baccarat_golden.SHOE == "repeat(french52,8)"
    assert record["spec"].startswith("handoff §11.5")
    assert "no Monte Carlo" in record["method"]
    assert record["root_seed"] == baccarat_golden.DEFAULT_SEED
    assert f"--seed {record['root_seed']}" in record["generated_by"]
    assert f"--deals {record['engine_check']['deals']}" in record["generated_by"]
    assert record["bit_generator"] == "PCG64DXSM"
    assert record["rules"]["decks"] == 8
    assert record["rules"]["bets"] == ["banker", "player", "tie"]
    assert record["rules"]["shoe_instances"] == 416
    assert record["rules"]["value_counts"] == {"0": 128, **{str(v): 32 for v in range(1, 10)}}
    assert record["rules"]["banker_commission"] == 0.05
    assert record["rules"]["tie_payout"] == 8.0
    assert record["enumeration"]["value_classes"] == 10
    assert record["enumeration"]["opening_sequences"] == 10_000


def test_the_acceptance_rules_pass() -> None:
    record = load_record("baccarat")
    checks = record["checks"]["acceptance"]
    assert len(checks) == 7, checks
    assert all(check["passed"] for check in checks), checks
    assert record["engine_check"]["agree"] is True
    assert record["engine_check"]["mismatches"] == []


def test_the_enumeration_matches_the_handoff_targets() -> None:
    enumeration = load_record("baccarat")["enumeration"]
    # §11.5 publishes the banker and player edges to four decimals and the tie
    # edge to one (14.4 %), which is why its tolerance is 5e-4.
    assert enumeration["edges"]["banker"] == pytest.approx(0.0106, abs=1e-4)
    assert enumeration["edges"]["player"] == pytest.approx(0.0124, abs=1e-4)
    assert enumeration["edges"]["tie"] == pytest.approx(0.1440, abs=5e-4)
    assert enumeration["targets"] == {"banker": 0.0106, "player": 0.0124, "tie": 0.1440}
    assert enumeration["rounded_to"] == 12
    # The stored values are rounded to twelve decimals, so their sum is exact only
    # to a few 1e-12; `checks` asserts the unrounded sum against 1e-12.
    assert sum(enumeration["probabilities"].values()) == pytest.approx(1.0, abs=1e-9)
    # The eight-deck outcome distribution the literature publishes.
    assert enumeration["probabilities"]["banker"] == pytest.approx(0.458597, abs=1e-6)
    assert enumeration["probabilities"]["player"] == pytest.approx(0.446247, abs=1e-6)
    assert enumeration["probabilities"]["tie"] == pytest.approx(0.095156, abs=1e-6)


def test_the_enumeration_equals_the_independent_analyzer() -> None:
    analyzer = load_record("baccarat")["analyzer"]
    assert analyzer["source"] == "gnn_cards.eval.baccarat_exact"
    assert analyzer["max_probability_difference"] <= 1e-12
    assert analyzer["max_edge_difference"] <= 1e-12
    assert analyzer["tableau_cells"] == 100
    assert analyzer["tableau_differences"] == 0
    assert analyzer["probabilities"] == pytest.approx(dict(analyzer_probabilities()), abs=1e-12)
    assert analyzer["edges"] == pytest.approx(dict(analyzer_edges()), abs=1e-12)


def test_the_tableau_is_recorded_cell_by_cell() -> None:
    tableau = load_record("baccarat")["enumeration"]["tableau"]
    assert sorted(tableau, key=int) == [str(total) for total in range(10)]
    for banker_total in range(10):
        assert tableau[str(banker_total)] == [
            rules.banker_draws(banker_total, third) for third in range(10)
        ]


def test_the_engine_receipt_replays_the_rule_core() -> None:
    engine = load_record("baccarat")["engine_check"]
    assert engine["deals"] == baccarat_golden.ENGINE_DEALS
    assert engine["bets"] == ["banker", "tie"]
    assert engine["agree"] is True
    assert sum(engine["outcomes"].values()) == engine["deals"]
    assert sorted(engine["card_counts"], key=int) <= ["4", "5", "6"]
    assert len(engine["digest"]) == 64


def test_the_example_replays_through_the_rule_core() -> None:
    example = load_record("baccarat")["example"]
    deck = load_deck(baccarat_golden.SHOE)
    cards = tuple(
        _instance(deck, face["rank"], face["suit"]) for face in example["deal_order"]
    )
    coup = rules.resolve_coup(deck, cards)
    assert coup.player_total == example["player_total"]
    assert coup.banker_total == example["banker_total"]
    assert coup.natural == example["natural"]
    assert coup.outcome == example["outcome"]
    assert coup.cards_used == example["cards_used"]
    assert example["settlement"] == {
        bet: hooks.settlement_index(bet, coup.outcome) for bet in rules.BETS
    }
    assert example["payouts"] == {bet: rules.payoff(bet, coup.outcome) for bet in rules.BETS}


def test_the_rebuild_matches_the_committed_record() -> None:
    rebuilt = baccarat_golden.build_record()
    committed = load_record("baccarat")
    for key in ("enumeration", "analyzer", "engine_check", "checks", "example"):
        assert rebuilt[key] == committed[key], key
    assert Path(baccarat_golden.GOLDEN_PATH).is_file()
