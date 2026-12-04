"""The War golden record must rebuild exactly from its own seed and sample.

Handoff §11.6. The record's numbers are this rule set's own, so the strongest
check is exact reproduction: rebuilding from ``root_seed`` and ``sample_size``
must reproduce every summary number and the worked example, character for
character. Nothing here is compared against a literature figure; the record
names its references and reports what our rules do.
"""

from __future__ import annotations

from gnn_cards.validation.golden import load_record
from gnn_cards.validation.war_golden import build_record


def test_the_record_names_its_seed_sample_and_command() -> None:
    record = load_record("war")
    summary = record["summary"]
    assert record["record"] == "war-length-distribution"
    assert record["game"] == "war"
    assert record["spec"].startswith("handoff §11.6")
    assert record["root_seed"] > 0
    assert summary["sample_size"] >= 1_000
    assert (
        f"--seed {record['root_seed']} --samples {summary['sample_size']}"
        in record["generated_by"]
    )
    assert record["bit_generator"] == "PCG64DXSM"


def test_the_war_record_rebuilds_exactly() -> None:
    record = load_record("war")
    summary = record["summary"]
    rebuilt = build_record(seed=record["root_seed"], samples=summary["sample_size"])
    assert rebuilt["summary"] == summary
    assert rebuilt["example"] == record["example"]
    assert rebuilt["rules"] == record["rules"]
    assert rebuilt["deck"] == record["deck"]


def test_the_acceptance_rules_pass() -> None:
    record = load_record("war")
    checks = record["checks"]["acceptance"]
    assert checks
    assert all(check["passed"] for check in checks), checks
    assert record["summary"]["reasons"]["cycle"] > 0
    assert (
        record["summary"]["terminated"] + record["summary"]["stopped"]
        == record["summary"]["sample_size"]
    )


def test_the_example_records_symbolic_cards() -> None:
    example = load_record("war")["example"]
    assert example["battles_symbolic"]
    for pair in example["battles_symbolic"]:
        assert len(pair) == 2
        for face in pair:
            assert set(face) == {"rank", "suit"}
            assert isinstance(face["rank"], str)
            assert isinstance(face["suit"], str)
