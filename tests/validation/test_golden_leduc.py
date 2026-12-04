"""The Leduc golden record: its metadata, its acceptance rules, and its rebuild.

Handoff §11.9. The record has two halves: the validation oracle's CFR+ value and
exploitability for Leduc, and the engine's own receipt that it agrees with the
rule core on every hand of every deterministic profile. Leduc's solve costs about
25 s, so the exact rebuild and the convergence check are marked ``slow``;
everything else here is cheap arithmetic over the committed record and a replay
of its example through the rule core.
"""

from __future__ import annotations

import pytest

from gnn_cards.core.deck import load_deck
from gnn_cards.games.leduc.rules import (
    NODES,
    TERMINAL,
    contributions,
    rank_keys,
    successor,
    terminal_payoffs,
)
from gnn_cards.validation import leduc_golden
from gnn_cards.validation.golden import load_record
from gnn_cards.validation.reference_solvers import leduc_solution


def _cards(record: dict) -> tuple[int, int, int]:
    """Return the example's cards as instances, in the record's own labels."""
    deck = load_deck(record["deck"])
    labels = {
        "seat_0": record["example"]["cards"]["seat_0"]["rank"],
        "seat_1": record["example"]["cards"]["seat_1"]["rank"],
        "board": record["example"]["board"]["rank"],
    }
    used: set[int] = set()
    chosen: dict[str, int] = {}
    for slot in ("seat_0", "seat_1", "board"):
        for instance in deck.instances():
            card = int(instance)
            if card not in used and deck.card_attributes(card)["rank"] == labels[slot]:
                chosen[slot] = card
                used.add(card)
                break
        else:
            raise AssertionError(f"leduc6 has no spare {labels[slot]}")
    return chosen["seat_0"], chosen["seat_1"], chosen["board"]


def test_the_record_names_its_seed_sample_and_command() -> None:
    record = load_record("leduc")
    summary = record["summary"]
    assert record["record"] == leduc_golden.RECORD_NAME == "leduc-exploitability"
    assert record["game"] == "leduc"
    assert record["deck"] == "leduc6"
    assert record["spec"].startswith("handoff §11.9")
    assert record["root_seed"] == leduc_golden.DEFAULT_SEED
    assert summary["samples"] == leduc_golden.DEFAULT_SAMPLES >= 10_000
    assert (
        f"--seed {record['root_seed']} --samples {summary['samples']}"
        f" --iterations {record['oracle']['iterations']}" in record["generated_by"]
    )
    assert record["bit_generator"] == "PCG64DXSM"
    assert record["rules"]["nodes"] == len(NODES)
    assert record["rules"]["terminals"] == len(TERMINAL)
    assert record["rules"]["action_tables"]["facing_bet_capped"] == ["fold", "call"]
    assert record["strategy"]["entries"] > 100


def test_the_acceptance_rules_pass() -> None:
    record = load_record("leduc")
    checks = record["checks"]["acceptance"]
    assert len(checks) == 5
    assert all(check["passed"] for check in checks), checks
    assert record["engine_check"]["agree"] is True
    assert all(
        profile["reveal_matches_round"] for profile in record["engine_check"]["profiles"].values()
    )


def test_the_oracle_value_sits_where_the_literature_puts_it() -> None:
    oracle = load_record("leduc")["oracle"]
    assert oracle["iterations"] == leduc_golden.DEFAULT_ITERATIONS
    assert "CFR+" in oracle["algorithm"]
    assert oracle["source"].endswith("reference_solvers.leduc_solution")
    # Leduc's first player is at a slight disadvantage: the value is about -0.0856.
    assert -0.09 < oracle["game_value"] < -0.08
    assert 0.0 < oracle["exploitability"] <= leduc_golden._MAX_EXPLOITABILITY
    assert oracle["value_trace"]["tail_span"] <= leduc_golden._MAX_TAIL_SPAN
    assert oracle["value_trace"]["tail_mean"] == pytest.approx(oracle["game_value"], abs=1e-4)


def test_the_estimate_is_internally_consistent() -> None:
    summary = load_record("leduc")["summary"]
    error = summary["mean_payoff_seat_zero"] - summary["oracle_value"]
    assert summary["estimate_error"] == round(error, 6)
    assert summary["z_score"] == round(error / summary["standard_error"], 4)
    assert abs(error) <= leduc_golden._ESTIMATE_SIGMAS * summary["standard_error"]
    assert sum(summary["endings"].values()) == summary["samples"]
    assert summary["fold_rounds"]["1"] + summary["fold_rounds"]["2"] == summary["endings"]["fold"]
    assert summary["ties"] <= summary["endings"]["showdown"]
    assert summary["paired_showdowns"] <= summary["endings"]["showdown"]
    assert 0.0 <= summary["seat_zero_win_rate"] <= 1.0


def test_the_example_line_replays_through_the_rule_core() -> None:
    record = load_record("leduc")
    example = record["example"]
    assert example["deal_id"] == 0
    assert set(example["cards"]) == {"seat_0", "seat_1"}
    for face in (*example["cards"].values(), example["board"]):
        assert set(face) == {"rank"}
        assert face["rank"] in {"J", "Q", "K"}
    node = 0
    for name in example["line"]:
        node = successor(node, name)
    assert node == example["node"]
    terminal = NODES[node]
    assert example["ending"] == terminal.kind
    assert example["round"] == terminal.round
    assert tuple(example["contributions"]) == contributions(node)
    card_zero, card_one, board = _cards(record)
    ranks = rank_keys(load_deck(record["deck"]))
    payoffs = terminal_payoffs(node, (card_zero, card_one), board, ranks)
    assert example["seat_zero_payoff"] == payoffs[0]
    if terminal.kind == "fold":
        assert terminal.folder is not None
        assert example["seat_zero_payoff"] == (
            -float(contributions(node)[0])
            if terminal.folder == 0
            else float(contributions(node)[1])
        )


def test_the_engine_check_agrees_and_covers_the_endings() -> None:
    engine = load_record("leduc")["engine_check"]
    assert engine["agree"] is True
    assert engine["profiles"]
    endings = set()
    for name, profile in engine["profiles"].items():
        assert profile["agree"] is True, name
        assert profile["reveal_matches_round"] is True, name
        assert len(profile["terminal_nodes"]) == 1, (name, profile["terminal_nodes"])
        assert profile["engine_payoffs"] == profile["rule_core_payoffs"], name
        assert len(profile["engine_payoffs"]) == engine["deals"]
        terminal = NODES[profile["terminal_nodes"][0]]
        endings.add(f"{terminal.kind}-round-{terminal.round}")
        assert all(
            shown == (round_ == 2)
            for shown, round_ in zip(
                profile["board_revealed"], profile["terminal_rounds"], strict=True
            )
        )
    assert {"fold-round-1", "fold-round-2", "showdown-round-2"} <= endings
    assert engine["terminals"] == sorted(
        {node for profile in engine["profiles"].values() for node in profile["terminal_nodes"]}
    )


@pytest.mark.slow
def test_the_leduc_record_rebuilds_exactly() -> None:
    record = load_record("leduc")
    rebuilt = leduc_golden.build_record(
        seed=record["root_seed"],
        samples=record["summary"]["samples"],
        iterations=record["oracle"]["iterations"],
    )
    assert rebuilt["summary"] == record["summary"]
    assert rebuilt["example"] == record["example"]
    assert rebuilt["oracle"] == record["oracle"]
    assert rebuilt["engine_check"] == record["engine_check"]
    assert rebuilt["rules"] == record["rules"]


@pytest.mark.slow
def test_exploitability_falls_as_cfr_iterates() -> None:
    record = load_record("leduc")
    oracle = record["oracle"]
    coarse = leduc_solution(50)
    fine = leduc_solution(500)
    assert fine.exploitability <= coarse.exploitability / 10
    assert oracle["exploitability"] <= fine.exploitability
    assert abs(fine.game_value - oracle["game_value"]) <= 0.01
    assert abs(coarse.game_value - oracle["game_value"]) <= 0.01
    assert len(coarse.strategy) == len(fine.strategy)
