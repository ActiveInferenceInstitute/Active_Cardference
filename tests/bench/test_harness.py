"""Tests for the match harness: CRN, duplicate dealing, rotation, receipts."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from itertools import count
from types import SimpleNamespace
from typing import Any

import pytest

from gnn_cards.api import (
    Action,
    Agent,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.bench.crn import DealStreams
from gnn_cards.bench.duplicate import Seating
from gnn_cards.bench.harness import EpisodeRecord, MatchConfig, MatchReport, run_match
from gnn_cards.bench.report import sha256_digest
from gnn_cards.bench.synthetic import SignalAgent, SyntheticDriver, ideal_mean_payoff

GAME_INFO = GameInfo(name="fake", n_players=2, deck="virtual")


def _signal_factory(edge: float) -> Callable[[], SignalAgent]:
    return lambda: SignalAgent(name=f"signal-{edge}")


def _cfg(
    agents: tuple[str, ...] = ("sig-70", "sig-50"),
    n_deals: int = 60,
    root_seed: int = 7,
    experiment: str = "pytest",
    **extra: Any,
) -> MatchConfig:
    return MatchConfig(
        game="synthetic-predict",
        agents=agents,
        n_deals=n_deals,
        root_seed=root_seed,
        experiment=experiment,
        command="uv run pytest tests/bench/test_harness.py",
        bootstrap_resamples=300,
        **extra,
    )


def _three_way_match() -> MatchReport:
    driver = SyntheticDriver(3, edges=[0.9, 0.6, 0.5], mode="zero_sum")
    factories = {
        "sig-90": _signal_factory(0.9),
        "sig-60": _signal_factory(0.6),
        "sig-50": _signal_factory(0.5),
    }
    cfg = _cfg(agents=("sig-90", "sig-60", "sig-50"), n_deals=40)
    return run_match(cfg, driver, factories=factories)


class _MissingSeatDriver:
    n_players = 2
    zero_sum = False
    game_info = GAME_INFO

    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        _ = (deal_id, agents, streams, seating)
        return {0: 1.0}


class _NonFiniteDriver(_MissingSeatDriver):
    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        _ = (deal_id, agents, streams, seating)
        return {0: float("nan"), 1: 0.0}


class _AsymmetricDriver(_MissingSeatDriver):
    """A driver that breaks the zero-sum contract."""

    zero_sum = True

    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        _ = (deal_id, agents, streams, seating)
        return {0: 1.0, 1: 0.0}


class _CorrelatedDuplicateDriver(_MissingSeatDriver):
    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        payoff = float(streams.block_id * 2)
        return {0: payoff, 1: payoff}


class _IllegalAgent:
    """An agent that returns a label outside the legal set."""

    name = "illegal"
    compute_budget = ComputeBudget(wall_ms=1.0)

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        _ = (obs, legal)
        return "not-a-label"

    def observe(self, event: PublicOrPrivateEvent) -> None:
        _ = event

    def end_episode(self, payoff: float) -> None:
        _ = payoff


def _illegal_factory() -> _IllegalAgent:
    return _IllegalAgent()


def test_duplicate_rotation_and_crn_replay_produce_a_balanced_match() -> None:
    report = _three_way_match()
    fairness = report.results["fairness"]
    assert fairness["groups"] == 40
    assert fairness["seatings_per_group"] == 6  # all permutations for three players
    assert fairness["episodes"] == 240
    assert fairness["workers"] == 1
    assert fairness["zero_sum_checked"] is True
    assert report.receipt.status == "ran"
    assert report.receipt.sample_size == 240
    assert len(report.receipt.digest) == 64
    for episode in report.receipt.episodes:
        assert sum(episode["payoffs"]) == pytest.approx(0.0, abs=1e-12)
    assert "synthetic-predict" in report.markdown()
    assert json.loads(report.to_json())["receipt"]["sample_size"] == 240


def test_mean_payoffs_and_paired_interval_match_the_ideal_values() -> None:
    report = _three_way_match()
    edges = [0.9, 0.6, 0.5]
    summary = {row["metric"]: row["value"] for row in report.results["summary"]}
    for index, name in enumerate(("sig-90", "sig-60", "sig-50")):
        ideal = ideal_mean_payoff(edges, index, zero_sum=True)
        assert summary[f"mean_payoff[{name}]"] == pytest.approx(ideal, abs=0.16)
        assert summary[f"episodes[{name}]"] == 240
    best = report.results["comparisons"][0]
    assert best["pair"] == ["sig-90", "sig-60"]
    assert best["low"] > 0.0 and best["estimate"] > 0.0
    assert best["estimate"] == pytest.approx(
        ideal_mean_payoff(edges, 0, zero_sum=True) - ideal_mean_payoff(edges, 1, zero_sum=True),
        abs=0.25,
    )
    assert best["groups"] == 40
    assert best["differences"] == 40


def test_payoff_standard_error_uses_duplicate_groups() -> None:
    cfg = _cfg(agents=("first-legal", "last-legal"), n_deals=2)
    report = run_match(cfg, _CorrelatedDuplicateDriver())
    summary = {row["metric"]: row["value"] for row in report.results["summary"]}
    assert summary["episodes[first-legal]"] == 4
    assert summary["mean_payoff[first-legal]"] == pytest.approx(1.0)
    assert summary["se_payoff[first-legal]"] == pytest.approx(1.0)
    assert report.results["comparisons"][0]["effect_size"] is None
    assert "| — |" in report.markdown()


def test_receipts_are_reproducible_and_seed_sensitive() -> None:
    first = _three_way_match()
    again = _three_way_match()
    assert first.receipt.digest == again.receipt.digest
    # Wall-clock budgets are machine noise, so reproducibility is asserted on
    # everything except the budget rows.
    without_budgets = {k: v for k, v in first.results.items() if k != "budgets"}
    assert without_budgets == {k: v for k, v in again.results.items() if k != "budgets"}
    other = run_match(
        _cfg(agents=("sig-90", "sig-60", "sig-50"), n_deals=40, root_seed=8),
        SyntheticDriver(3, edges=[0.9, 0.6, 0.5], mode="zero_sum"),
        factories={
            "sig-90": _signal_factory(0.9),
            "sig-60": _signal_factory(0.6),
            "sig-50": _signal_factory(0.5),
        },
    )
    assert other.receipt.digest != first.receipt.digest


def test_digest_covers_exactly_the_episode_data() -> None:
    report = _three_way_match()
    assert report.receipt.digest == sha256_digest(
        [
            {
                "group_id": episode["group_id"],
                "deal_id": episode["deal_id"],
                "seating": episode["seating"],
                "payoffs": episode["payoffs"],
            }
            for episode in report.receipt.episodes
        ]
    )
    record = EpisodeRecord(0, 0, (0, 1), (1.0, -1.0))
    assert set(record.data_dict()) == {"group_id", "deal_id", "seating", "payoffs"}
    assert set(record.to_dict()) == {"group_id", "deal_id", "seating", "payoffs", "budgets"}


def test_budget_rows_are_keyed_by_match_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each synthetic decision takes 0.1 ms regardless of scheduling delays.
    clock = count(step=0.000_1)
    monkeypatch.setattr(
        "gnn_cards.bench.budgets.time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    report = _three_way_match()
    budgets = {row["agent"]: row for row in report.results["budgets"]}
    assert set(budgets) == {"sig-90", "sig-60", "sig-50"}
    assert all(row["decisions"] == 240 for row in budgets.values())
    assert all(row["violations"] == 0 for row in budgets.values())


def test_serial_and_parallel_runs_agree(monkeypatch: pytest.MonkeyPatch) -> None:
    # A small CI runner reports a one-core worker bound, which would clamp the
    # request and leave the pool path unexercised; pin the core count instead.
    monkeypatch.setattr("gnn_cards.parallel.pool.physical_core_count", lambda: 8)
    cfg = _cfg(agents=("first-legal", "last-legal"), n_deals=12, experiment="parallel")
    driver = SyntheticDriver(2, edges=[0.5, 0.5])
    serial = run_match(cfg, driver, workers=1)
    parallel = run_match(cfg, driver, workers=2)
    assert parallel.results["fairness"]["workers"] == 2
    assert parallel.receipt.digest == serial.receipt.digest
    assert parallel.results["comparisons"] == serial.results["comparisons"]


def test_driver_contract_violations_surface() -> None:
    cfg = _cfg(agents=("sig-70", "sig-50"), n_deals=2)
    factories = {"sig-70": _signal_factory(0.7), "sig-50": _signal_factory(0.5)}
    with pytest.raises(ValueError, match="payoffs for seats"):
        run_match(cfg, _MissingSeatDriver(), factories=factories)
    with pytest.raises(ValueError, match="non-finite"):
        run_match(cfg, _NonFiniteDriver(), factories=factories)
    with pytest.raises(ValueError, match="zero-sum"):
        run_match(cfg, _AsymmetricDriver(), factories=factories)


def test_illegal_actions_from_an_agent_surface() -> None:
    cfg = _cfg(agents=("illegal", "sig-50"), n_deals=2)
    driver = SyntheticDriver(2, edges=[0.5, 0.5])
    factories = {"illegal": _illegal_factory, "sig-50": _signal_factory(0.5)}
    with pytest.raises(ValueError, match="illegal action"):
        run_match(cfg, driver, factories=factories)


def test_match_requires_an_explicit_driver() -> None:
    with pytest.raises(NotImplementedError, match="EpisodeDriver"):
        run_match(_cfg(n_deals=2))


def test_player_count_must_match_the_configuration() -> None:
    with pytest.raises(ValueError, match="players"):
        run_match(_cfg(agents=("sig-70", "sig-50", "sig-50b"), n_deals=2), SyntheticDriver(2))


def test_not_run_receipt_is_explicit() -> None:
    report = MatchReport.not_run(_cfg(n_deals=2), "engine-backed games have not landed yet")
    assert report.receipt.status == "not_run"
    assert report.receipt.sample_size == 0
    assert report.receipt.reason == "engine-backed games have not landed yet"
    assert report.results["status"] == "not_run"
    assert "not_run" in report.markdown()


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        _cfg(n_deals=0)
    with pytest.raises(ValueError):
        _cfg(agents=("sig-70", "sig-70"))
    with pytest.raises(ValueError):
        _cfg(rotation="sometimes")
    with pytest.raises(ValueError):
        _cfg(sequential=True)
    with pytest.raises(ValueError):
        _cfg(confidence=1.0)
    with pytest.raises(ValueError):
        _cfg(budget_ms=-1.0)


def test_sequential_testing_records_its_assumptions() -> None:
    edges = [0.9, 0.5]
    report = run_match(
        _cfg(
            agents=("sig-90", "sig-50"),
            n_deals=60,
            sequential=True,
            sprt_delta=0.4,
            sprt_sigma=0.7,
        ),
        SyntheticDriver(2, edges=edges),
        factories={"sig-90": _signal_factory(0.9), "sig-50": _signal_factory(0.5)},
    )
    comparison = report.results["comparisons"][0]
    sprt = comparison["sprt"]
    assert sprt["delta1"] == pytest.approx(0.4)
    assert sprt["sigma"] == pytest.approx(0.7)
    assert sprt["status"] in {"accept_h1", "accept_h0", "continue"}
    assert report.receipt.config["sprt_sigma"] == pytest.approx(0.7)


def test_pool_tier_status_is_reported_with_the_machine_identifiers() -> None:
    from gnn_cards.parallel import tier_status

    tiers = {entry["tier"]: entry for entry in tier_status()}
    assert tiers["process-pool"]["available"] is True
    assert "physical cores" in tiers["process-pool"]["detail"]
    assert set(tiers) == {"process-pool", "numba", "ray"}
    # Optional tiers report availability, never an optimistic guess.
    assert isinstance(tiers["numba"]["available"], bool)
    assert isinstance(tiers["ray"]["available"], bool)
