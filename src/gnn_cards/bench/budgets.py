"""L6 compute-budget measurement (handoff §12.1 F3).

Agents declare a :class:`~gnn_cards.api.ComputeBudget`. The harness measures the
wall-clock time of every decision and reports the distribution together with the
number of decisions that exceeded the declared budget. Measurement is
cooperative: Python cannot preempt an arbitrary call, so the wrapper records a
violation and, in strict mode, raises :class:`BudgetExceeded` after the fact.

The receipt records both the declared budget and the measured distribution so a
reader can tell whether a comparison was equalised or merely declared.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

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

__all__ = [
    "BudgetExceeded",
    "BudgetMeasurement",
    "BudgetedAgent",
    "merge_measurements",
]


class BudgetExceeded(RuntimeError):
    """Raised in strict mode after a decision exceeds its declared budget."""

    def __init__(self, agent: str, elapsed_ms: float, budget_ms: float) -> None:
        super().__init__(
            f"agent {agent!r} used {elapsed_ms:.3f} ms, above its {budget_ms:.3f} ms budget"
        )
        self.agent = agent
        self.elapsed_ms = elapsed_ms
        self.budget_ms = budget_ms


@dataclass(frozen=True, slots=True)
class BudgetMeasurement:
    """Aggregated wall-clock measurements for one agent."""

    agent: str
    decisions: int
    total_ms: float
    mean_ms: float
    p95_ms: float | None
    max_ms: float
    budget_ms: float | None
    violations: int
    _durations_ms: tuple[float, ...] | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready mapping."""
        return {
            "agent": self.agent,
            "decisions": self.decisions,
            "total_ms": self.total_ms,
            "mean_ms": self.mean_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
            "budget_ms": self.budget_ms,
            "violations": self.violations,
        }


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[position]


class BudgetedAgent:
    """Wrap an agent and measure every decision against its declared budget."""

    def __init__(self, inner: Any, *, strict: bool = False, budget_ms: float | None = None) -> None:
        self.inner = inner
        budget = getattr(inner, "compute_budget", None)
        declared: ComputeBudget = budget if isinstance(budget, ComputeBudget) else ComputeBudget()
        if budget_ms is not None:
            declared = ComputeBudget(
                wall_ms=budget_ms,
                node_expansions=declared.node_expansions,
                notes=declared.notes,
            )
        if declared.wall_ms is not None and (
            not isfinite(declared.wall_ms) or declared.wall_ms <= 0.0
        ):
            raise ValueError("budget_ms must be finite and positive when provided")
        self.budget: ComputeBudget = declared
        self.strict = bool(strict)
        self.name = str(getattr(inner, "name", type(inner).__name__))
        self._durations_ms: list[float] = []
        self._violations = 0

    @property
    def compute_budget(self) -> ComputeBudget:
        return self.budget

    def reset(self, seat: int, game_info: GameInfo, rng: Any) -> None:
        self.inner.reset(seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        started = time.perf_counter()
        action: Action = self.inner.act(obs, legal)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._durations_ms.append(elapsed_ms)
        if self.budget.wall_ms is not None and elapsed_ms > self.budget.wall_ms:
            self._violations += 1
            if self.strict:
                raise BudgetExceeded(self.name, elapsed_ms, self.budget.wall_ms)
        return action

    def observe(self, event: PublicOrPrivateEvent) -> None:
        observer = getattr(self.inner, "observe", None)
        if callable(observer):
            observer(event)

    def batch_act(self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.int64]:
        """Delegate the optional batched path, which the wrapper does not time."""
        batch = getattr(self.inner, "batch_act", None)
        if batch is None:
            raise NotImplementedError("the wrapped agent has no batch_act")
        result: npt.NDArray[np.int64] = batch(obs, legal_mask)
        return result

    def end_episode(self, payoff: float) -> None:
        self.inner.end_episode(payoff)

    def measurement(self) -> BudgetMeasurement:
        """Return the aggregated measurement for this wrapper."""
        durations = self._durations_ms
        total = float(sum(durations))
        count = len(durations)
        return BudgetMeasurement(
            agent=self.name,
            decisions=count,
            total_ms=total,
            mean_ms=(total / count) if count else 0.0,
            p95_ms=_percentile(durations, 0.95),
            max_ms=max(durations, default=0.0),
            budget_ms=self.budget.wall_ms,
            violations=self._violations,
            _durations_ms=tuple(durations),
        )


def merge_measurements(measurements: Sequence[BudgetMeasurement]) -> tuple[BudgetMeasurement, ...]:
    """Merge decision samples by agent, preserving first-seen order.

    A percentile across multiple episodes is unavailable if a nonempty input
    contains only a summary of its decision timings.
    """
    order: list[str] = []
    grouped: dict[str, list[BudgetMeasurement]] = {}
    for measurement in measurements:
        if measurement.agent not in grouped:
            grouped[measurement.agent] = []
            order.append(measurement.agent)
        grouped[measurement.agent].append(measurement)
    merged: list[BudgetMeasurement] = []
    for agent in order:
        parts = grouped[agent]
        if len(parts) == 1:
            merged.append(parts[0])
            continue
        durations_total = sum(part.total_ms for part in parts)
        decisions = sum(part.decisions for part in parts)
        durations = tuple(duration for part in parts for duration in part._durations_ms or ())
        merged.append(
            BudgetMeasurement(
                agent=agent,
                decisions=decisions,
                total_ms=durations_total,
                mean_ms=(durations_total / decisions) if decisions else 0.0,
                p95_ms=_percentile(durations, 0.95) if len(durations) == decisions else None,
                max_ms=max((part.max_ms for part in parts), default=0.0),
                budget_ms=parts[0].budget_ms,
                violations=sum(part.violations for part in parts),
                _durations_ms=durations if len(durations) == decisions else None,
            )
        )
    return tuple(merged)
