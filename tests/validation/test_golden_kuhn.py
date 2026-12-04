"""The Kuhn golden record must rebuild exactly from its own seed and sample.

Handoff §11.9. The record has two halves: the validation oracle's exact game
value and exploitability, and the engine's own receipt that it agrees with the
rule core on every terminal line. Rebuilding from the recorded seed, sample size
and iteration count must reproduce both halves exactly.
"""

from __future__ import annotations

from gnn_cards.games.kuhn import CARD_LABELS, TERMINAL_NODES, history, terminal_payoffs
from gnn_cards.validation.golden import load_record
from gnn_cards.validation.kuhn_golden import EXACT_VALUE, build_record


def test_the_record_names_its_seed_sample_and_command() -> None:
    record = load_record("kuhn")
    summary = record["summary"]
    assert record["record"] == "kuhn-equilibrium-value"
    assert record["game"] == "kuhn"
    assert record["deck"] == "kuhn3"
    assert record["spec"].startswith("handoff §11.9")
    assert record["root_seed"] > 0
    assert summary["samples"] >= 1_000
    assert (
        f"--seed {record['root_seed']} --samples {summary['samples']}"
        in record["generated_by"]
    )
    assert f"--iterations {record['oracle']['iterations']}" in record["generated_by"]
    assert record["bit_generator"] == "PCG64DXSM"


def test_the_oracle_value_is_the_exact_kuhn_value() -> None:
    oracle = load_record("kuhn")["oracle"]
    assert oracle["exact_value"] == "-1/18"
    assert abs(oracle["game_value"] - EXACT_VALUE) <= 1e-4
    assert 0.0 < oracle["exploitability"] <= 1e-4
    assert oracle["iterations"] >= 1_000
    assert "CFR+" in oracle["algorithm"]


def test_the_kuhn_record_rebuilds_exactly() -> None:
    record = load_record("kuhn")
    rebuilt = build_record(
        seed=record["root_seed"],
        samples=record["summary"]["samples"],
        iterations=record["oracle"]["iterations"],
    )
    assert rebuilt["summary"] == record["summary"]
    assert rebuilt["example"] == record["example"]
    assert rebuilt["oracle"] == record["oracle"]
    assert rebuilt["engine_check"] == record["engine_check"]
    assert rebuilt["rules"] == record["rules"]


def test_the_acceptance_rules_pass() -> None:
    record = load_record("kuhn")
    checks = record["checks"]["acceptance"]
    assert checks
    assert all(check["passed"] for check in checks), checks
    assert record["engine_check"]["agree"] is True
    assert record["engine_check"]["all_lines_covered"] is True


def test_the_engine_check_reaches_every_terminal_line() -> None:
    engine = load_record("kuhn")["engine_check"]
    assert engine["lines_covered"] == sorted(TERMINAL_NODES)
    assert engine["profiles"]
    for name, profile in engine["profiles"].items():
        assert len(profile["terminal_nodes"]) == 1, (name, profile["terminal_nodes"])
        assert profile["agree"] is True
        assert len(profile["engine_payoffs"]) == engine["deals"]
        assert len(profile["rule_core_payoffs"]) == engine["deals"]


def test_the_sample_and_example_are_internally_consistent() -> None:
    record = load_record("kuhn")
    summary = record["summary"]
    assert sum(summary["lines"].values()) == summary["samples"]
    assert set(summary["lines"]) == {
        "pass-pass",
        "pass-bet-fold",
        "pass-bet-call",
        "bet-fold",
        "bet-call",
    }
    assert summary["estimate_error"] == round(
        summary["mean_payoff_seat_zero"] - EXACT_VALUE, 6
    )
    example = record["example"]
    assert example["deal_id"] == 0
    assert set(example["cards"]) == {"seat_0", "seat_1"}
    for face in example["cards"].values():
        assert set(face) == {"rank"}
        assert face["rank"] in {"J", "Q", "K"}
    assert example["node"] in TERMINAL_NODES
    assert tuple(example["line"]) == history(example["node"])
    ranks = tuple(
        CARD_LABELS.index(example["cards"][seat]["rank"]) for seat in ("seat_0", "seat_1")
    )
    assert example["seat_zero_payoff"] == terminal_payoffs(example["node"], ranks)[0]
