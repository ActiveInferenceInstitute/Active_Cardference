"""Tests for the compute-budget wrapper."""

from __future__ import annotations

import time

import pytest

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.bench.budgets import (
    BudgetedAgent,
    BudgetExceeded,
    BudgetMeasurement,
    merge_measurements,
)

GAME = GameInfo(name="fixture", n_players=1, deck="virtual")
LEGAL = LegalActions(actions=("call", "fold"))


class _FakeAgent:
    """An agent whose decision time is a fixed sleep."""

    def __init__(self, name: str = "fake", delay: float = 0.0) -> None:
        self.name = name
        self.delay = delay
        self.compute_budget = ComputeBudget(wall_ms=1_000.0, notes="fake")
        self.calls = 0
        self.episodes = 0

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        _ = obs
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return legal.actions[0]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        _ = event

    def end_episode(self, payoff: float) -> None:
        self.episodes += 1


def _observation() -> Observation:
    return Observation(player=0, visible={})


def test_wrapper_delegates_and_measures_decisions() -> None:
    inner = _FakeAgent(delay=0.002)
    wrapped = BudgetedAgent(inner)
    assert wrapped.compute_budget is inner.compute_budget
    assert wrapped.name == "fake"
    wrapped.reset(0, GAME, None)
    for _ in range(3):
        assert wrapped.act(_observation(), LEGAL) == "call"
    wrapped.observe(PublicOrPrivateEvent(event={}))
    wrapped.end_episode(1.0)
    measurement = wrapped.measurement()
    assert measurement.agent == "fake"
    assert measurement.decisions == inner.calls == 3
    assert measurement.total_ms >= 6.0
    assert measurement.max_ms >= measurement.mean_ms > 0.0
    assert measurement.p95_ms >= measurement.mean_ms
    assert measurement.violations == 0
    assert inner.episodes == 1


def test_budget_override_and_strict_mode() -> None:
    inner = _FakeAgent(name="slow", delay=0.01)
    wrapped = BudgetedAgent(inner, strict=True, budget_ms=0.001)
    assert wrapped.compute_budget.wall_ms == pytest.approx(0.001)
    with pytest.raises(BudgetExceeded) as error:
        wrapped.act(_observation(), LEGAL)
    assert error.value.agent == "slow"
    assert error.value.budget_ms == pytest.approx(0.001)
    assert wrapped.measurement().violations == 1
    with pytest.raises(ValueError):
        BudgetedAgent(inner, budget_ms=0.0)


def test_non_strict_mode_counts_violations_instead_of_raising() -> None:
    wrapped = BudgetedAgent(_FakeAgent(delay=0.005), budget_ms=0.001)
    for _ in range(4):
        wrapped.act(_observation(), LEGAL)
    measurement = wrapped.measurement()
    assert measurement.decisions == 4
    assert measurement.violations == 4


def test_an_agent_without_a_declared_budget_is_unlimited() -> None:
    class _Undeclared:
        name = "undeclared"

        def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
            _ = (seat, game_info, rng)

        def act(self, obs: Observation, legal: LegalActions) -> Action:
            return legal.actions[0]

        def observe(self, event: PublicOrPrivateEvent) -> None:
            _ = event

        def end_episode(self, payoff: float) -> None:
            _ = payoff

    wrapped = BudgetedAgent(_Undeclared(), strict=True)
    assert wrapped.compute_budget.wall_ms is None
    assert wrapped.act(_observation(), LEGAL) == "call"
    measurement = wrapped.measurement()
    assert measurement.budget_ms is None
    assert measurement.violations == 0


def test_merge_measurements_aggregates_by_agent_name() -> None:
    parts = (
        BudgetMeasurement("a", 2, 10.0, 5.0, 6.0, 7.0, 100.0, 0),
        BudgetMeasurement("b", 1, 4.0, 4.0, 4.0, 4.0, 100.0, 0),
        BudgetMeasurement("a", 3, 9.0, 3.0, 4.0, 4.0, 100.0, 1),
    )
    merged = merge_measurements(parts)
    assert [item.agent for item in merged] == ["a", "b"]
    first = merged[0]
    assert first.decisions == 5
    assert first.total_ms == pytest.approx(19.0)
    assert first.mean_ms == pytest.approx(19.0 / 5)
    assert first.p95_ms is None
    assert first.violations == 1
    assert first.budget_ms == 100.0
    assert merged[1].decisions == 1
    assert merge_measurements([]) == ()


def test_merged_p95_uses_decision_timings_across_episodes(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = iter([value for _ in range(24) for value in (0.0, 0.001)] + [0.0, 0.100])
    monkeypatch.setattr("gnn_cards.bench.budgets.time.perf_counter", lambda: next(clock))
    first = BudgetedAgent(_FakeAgent())
    second = BudgetedAgent(_FakeAgent())
    for _ in range(24):
        first.act(_observation(), LEGAL)
    second.act(_observation(), LEGAL)
    (merged,) = merge_measurements([first.measurement(), second.measurement()])
    assert merged.decisions == 25
    assert merged.p95_ms == pytest.approx(1.0)
    assert merged.max_ms == pytest.approx(100.0)
