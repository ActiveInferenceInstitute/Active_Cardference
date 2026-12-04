"""L6 match harness (handoff §12).

The harness is engine-agnostic: it drives any object implementing
:class:`EpisodeDriver` and never imports game rules. Fairness comes from the
protocol:

* common random numbers -- every seating of a deal receives the same deck
  stream, addressed by ``(block, deal, "deck")`` in the core CRN registry;
* duplicate dealing and seat rotation -- :mod:`gnn_cards.bench.duplicate` builds
  the seat permutations, and the harness verifies that each group is balanced;
* declared compute budgets -- every decision is measured and violations are
  counted (:mod:`gnn_cards.bench.budgets`);
* paired statistics -- per-group differences with a paired bootstrap interval,
  an effect size, and an optional SPRT (:mod:`gnn_cards.bench.stats`);
* receipts -- command, seed, sample size, environment, and a digest over the
  per-episode payoffs, so any number can be re-derived
  (:class:`gnn_cards.bench.report.Receipt`).

The receipt digest deliberately excludes wall-clock timings: timings are
machine noise, payoffs are the data.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from typing import Any, Protocol, cast

import numpy as np

from gnn_cards.api import Agent, GameInfo
from gnn_cards.bench.budgets import BudgetedAgent, BudgetMeasurement, merge_measurements
from gnn_cards.bench.crn import DealStreams, block_registry, block_tree, matchup_tree
from gnn_cards.bench.duplicate import Seating, duplicate_groups
from gnn_cards.bench.report import (
    EnvironmentManifest,
    Receipt,
    environment_manifest,
    render_markdown,
    sha256_digest,
)
from gnn_cards.bench.stats import (
    IntervalEstimate,
    effect_size_paired,
    paired_bootstrap_ci,
    sprt_normal,
    summarize,
)
from gnn_cards.parallel.pool import resolve_workers, run_batch

__all__ = [
    "EpisodeDriver",
    "EpisodeRecord",
    "MatchConfig",
    "MatchReport",
    "run_match",
]

_ZERO_SUM_TOL = 1e-9


@dataclass(frozen=True, slots=True)
class MatchConfig:
    """A pre-registered match configuration.

    The first eight fields mirror the published stub; the rest add the
    pre-registration details the statistics need. ``budget_ms`` overrides every
    agent's declared wall-clock budget when set; otherwise each agent's own
    declared budget is measured.
    """

    game: str
    agents: Sequence[str]
    n_deals: int
    duplicate: bool = True
    seat_rotation: bool = True
    budget_ms: float | None = None
    root_seed: int = 0
    experiment: str = "match"
    rotation: str = "auto"
    bootstrap_resamples: int = 2000
    confidence: float = 0.95
    sequential: bool = False
    sprt_delta: float | None = None
    sprt_sigma: float | None = None
    sprt_alpha: float = 0.05
    sprt_beta: float = 0.20
    strict_budgets: bool = False
    bit_generator: str = "PCG64DXSM"
    command: str = ""

    def __post_init__(self) -> None:
        if not self.game:
            raise ValueError("game must not be empty")
        if not self.agents:
            raise ValueError("at least one agent is required")
        if len(set(self.agents)) != len(self.agents):
            raise ValueError("agent names must be unique within a match")
        if self.n_deals <= 0:
            raise ValueError("n_deals must be positive")
        if self.root_seed < 0:
            raise ValueError("root_seed must be non-negative")
        if self.rotation not in {"all", "cyclic", "auto"}:
            raise ValueError("rotation must be 'all', 'cyclic', or 'auto'")
        if self.bootstrap_resamples <= 0:
            raise ValueError("bootstrap_resamples must be positive")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be in (0, 1)")
        if self.sequential:
            if self.sprt_delta is None or self.sprt_delta == 0.0:
                raise ValueError("sequential testing requires a non-zero sprt_delta")
            if self.sprt_sigma is None or self.sprt_sigma <= 0.0:
                raise ValueError("sequential testing requires a positive sprt_sigma")
        if self.budget_ms is not None and (not isfinite(self.budget_ms) or self.budget_ms <= 0.0):
            raise ValueError("budget_ms must be finite and positive when provided")


class EpisodeDriver(Protocol):
    """The engine-agnostic interface the harness drives.

    Implementations own the game rules. ``play`` receives the agents, the deal's
    streams, and the seating. The harness resets the agents and delivers their
    final payoffs unless the driver declares ``manages_agent_lifecycle=True``.
    ``agents[seat]`` is the agent occupying that seat, so a driver can simply
    iterate seats; ``seating.agents`` gives the agent index behind each seat when
    identifying a seat occupant is not enough. ``play`` must return a finite
    payoff for every seat and must not call the global ``random`` or
    ``numpy.random`` module functions.
    """

    n_players: int
    zero_sum: bool
    game_info: GameInfo

    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        """Play one episode and return the payoff for each seat."""
        ...


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    """The outcome of one episode, indexed by agent rather than seat."""

    group_id: int
    deal_id: int
    seating: tuple[int, ...]
    payoffs: tuple[float, ...]
    budgets: tuple[BudgetMeasurement, ...] = ()

    def data_dict(self) -> dict[str, Any]:
        """Return the digest-relevant fields (no timings)."""
        return {
            "group_id": self.group_id,
            "deal_id": self.deal_id,
            "seating": list(self.seating),
            "payoffs": [float(value) for value in self.payoffs],
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the full record including budget measurements."""
        payload = self.data_dict()
        payload["budgets"] = [measurement.to_dict() for measurement in self.budgets]
        return payload


@dataclass(frozen=True, slots=True)
class _Task:
    group_id: int
    deal_id: int
    seating: tuple[int, ...]


_Payload = tuple[MatchConfig, EpisodeDriver, Mapping[str, Callable[[], Agent]] | None, _Task]


def _make_agent(name: str, factories: Mapping[str, Callable[[], Agent]] | None) -> Agent:
    if factories is not None and name in factories:
        return factories[name]()
    from gnn_cards.agents.registry import build

    agent = build(name)
    return agent  # type: ignore[no-any-return]


def _play_episode(payload: _Payload) -> EpisodeRecord:
    """Play one episode; module-level so the process pool can import it."""
    cfg, driver, factories, task = payload
    n_agents = len(cfg.agents)
    wrapped = [
        BudgetedAgent(
            _make_agent(name, factories),
            strict=cfg.strict_budgets,
            budget_ms=cfg.budget_ms,
        )
        for name in cfg.agents
    ]
    matchup = "+".join(cfg.agents)
    tree = matchup_tree(cfg.root_seed, cfg.experiment, matchup, bit_generator=cfg.bit_generator)
    streams = DealStreams(
        block_id=task.group_id,
        deal_id=task.deal_id,
        registry=block_registry(tree, task.group_id),
        tree=block_tree(tree, task.group_id),
    )
    seating = Seating(agents=task.seating)
    manages_lifecycle = bool(getattr(driver, "manages_agent_lifecycle", False))
    if not manages_lifecycle:
        for seat, agent_index in enumerate(seating.agents):
            wrapped[agent_index].reset(seat, driver.game_info, streams.agent(seat))
    # ``BudgetedAgent`` satisfies ``Agent`` at runtime but declares
    # ``compute_budget`` as a read-only property, which a protocol with a plain
    # attribute does not accept statically.
    seat_agents = [cast(Agent, wrapped[agent_index]) for agent_index in seating.agents]
    seat_payoffs = driver.play(
        deal_id=task.deal_id,
        agents=seat_agents,
        streams=streams,
        seating=seating,
    )
    expected = set(range(driver.n_players))
    if set(seat_payoffs) != expected:
        raise ValueError(
            f"driver returned payoffs for seats {sorted(seat_payoffs)}, expected {sorted(expected)}"
        )
    payoffs = [0.0] * n_agents
    for seat, value in seat_payoffs.items():
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError(f"driver returned a non-finite payoff at seat {seat}: {value!r}")
        payoffs[seating.agents[seat]] = numeric
    if bool(getattr(driver, "zero_sum", False)):
        scale = max(1.0, max(abs(value) for value in payoffs))
        if abs(sum(payoffs)) > _ZERO_SUM_TOL * scale:
            raise ValueError(
                f"zero-sum violation in group {task.group_id} seating {task.seating}: {payoffs}"
            )
    if not manages_lifecycle:
        for agent_index in seating.agents:
            wrapped[agent_index].end_episode(payoffs[agent_index])
    # Budget rows are keyed by the match's agent identity, not by class name, so
    # two configured agents of the same class never merge into one row.
    budgets = tuple(
        replace(wrapper.measurement(), agent=cfg.agents[index])
        for index, wrapper in enumerate(wrapped)
    )
    return EpisodeRecord(
        group_id=task.group_id,
        deal_id=task.deal_id,
        seating=task.seating,
        payoffs=tuple(payoffs),
        budgets=budgets,
    )


@dataclass(frozen=True, slots=True)
class MatchReport:
    """The result of one match: config, aggregate results, and its receipt."""

    config: MatchConfig
    results: Mapping[str, Any]
    receipt: Receipt

    def to_json(self) -> str:
        """Serialize the report to deterministic JSON."""
        return json.dumps(
            {
                "config": asdict(self.config),
                "results": self.results,
                "receipt": self.receipt.to_dict(),
            },
            sort_keys=True,
            default=str,
        )

    def markdown(self) -> str:
        """Render the receipt as a Markdown section."""
        return render_markdown(self.receipt)

    def with_results(self, results: Mapping[str, Any]) -> MatchReport:
        """Keep the standalone receipt and the enclosing report in agreement."""
        return replace(self, results=results, receipt=replace(self.receipt, results=results))

    @classmethod
    def not_run(cls, cfg: MatchConfig, reason: str, *, command: str = "") -> MatchReport:
        """Build a receipt for a comparison that could not be run.

        A not-run receipt is a valid, explicit status; it must never be
        presented as a measured number.
        """
        environment: EnvironmentManifest = environment_manifest(bit_generator=cfg.bit_generator)
        receipt = Receipt(
            name=f"{cfg.game}:{'+'.join(cfg.agents)}",
            status="not_run",
            command=command or cfg.command or "<unset>",
            root_seed=cfg.root_seed,
            sample_size=0,
            digest=sha256_digest([]),
            episodes=(),
            results={"status": "not_run", "reason": reason},
            environment=environment,
            config=asdict(cfg),
            reason=reason,
        ).with_timestamp()
        return cls(config=cfg, results=receipt.results, receipt=receipt)


def _pairwise_comparisons(
    cfg: MatchConfig,
    means_by_agent: Sequence[Sequence[float]],
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    n_agents = len(cfg.agents)
    for left in range(n_agents):
        for right in range(left + 1, n_agents):
            differences = [
                a - b for a, b in zip(means_by_agent[left], means_by_agent[right], strict=True)
            ]
            label = f"{cfg.agents[left]} - {cfg.agents[right]}"
            analysis_tree = matchup_tree(
                cfg.root_seed,
                cfg.experiment,
                "+".join(cfg.agents),
                bit_generator=cfg.bit_generator,
            ).child("analysis")
            rng = analysis_tree.generator("bootstrap", label)
            interval: IntervalEstimate = paired_bootstrap_ci(
                differences,
                rng=rng,
                resamples=cfg.bootstrap_resamples,
                confidence=cfg.confidence,
            )
            row: dict[str, Any] = {
                "pair": [cfg.agents[left], cfg.agents[right]],
                "label": label,
                "estimate": interval.estimate,
                "low": interval.low,
                "high": interval.high,
                "se": interval.se,
                "effect_size": effect_size_paired(differences),
                "groups": interval.blocks,
                "differences": interval.n,
                "confidence": interval.confidence,
            }
            if cfg.sequential:
                assert cfg.sprt_delta is not None and cfg.sprt_sigma is not None
                sprt = sprt_normal(
                    differences,
                    delta1=cfg.sprt_delta,
                    sigma=cfg.sprt_sigma,
                    alpha=cfg.sprt_alpha,
                    beta=cfg.sprt_beta,
                )
                row["sprt"] = {
                    "status": sprt.status,
                    "llr": sprt.llr,
                    "n": sprt.n,
                    "delta1": sprt.delta1,
                    "sigma": cfg.sprt_sigma,
                    "alpha": sprt.alpha,
                    "beta": sprt.beta,
                }
            comparisons.append(row)
    return comparisons


def run_match(
    cfg: MatchConfig,
    driver: EpisodeDriver | None = None,
    *,
    factories: Mapping[str, Callable[[], Agent]] | None = None,
    workers: int | None = 1,
) -> MatchReport:
    """Run one match under ``cfg`` and return the report.

    ``driver`` owns the game and is never replaced with a synthetic result. Pass
    :class:`gnn_cards.bench.engine_driver.EngineDriver` for real engine play, or
    :class:`gnn_cards.bench.synthetic.SyntheticDriver` to validate harness
    mechanics without claiming a game result.
    """
    if driver is None:
        raise NotImplementedError(
            "an EpisodeDriver is required; pass gnn_cards.bench.engine_driver.EngineDriver "
            "for engine play or gnn_cards.bench.synthetic.SyntheticDriver for harness mechanics"
        )
    n_players = int(driver.n_players)
    if n_players != len(cfg.agents):
        raise ValueError(
            f"driver has {n_players} players but the match names {len(cfg.agents)} agents"
        )
    groups = duplicate_groups(
        cfg.n_deals,
        n_players,
        duplicate=cfg.duplicate,
        seat_rotation=cfg.seat_rotation,
        rotation=cfg.rotation,
    )
    if cfg.duplicate and cfg.seat_rotation:
        for group in groups:
            repetitions = len(group.seatings) // n_players
            expected = {index: repetitions for index in range(n_players)}
            for seat in range(n_players):
                occupants = [seating.agents[seat] for seating in group.seatings]
                if Counter(occupants) != expected:
                    raise ValueError(
                        f"group {group.group_id} is unbalanced at seat {seat}: {sorted(occupants)}"
                    )
    tasks = [
        _Task(group_id=group.group_id, deal_id=group.deal_id, seating=seating.agents)
        for group in groups
        for seating in group.seatings
    ]
    payloads: list[_Payload] = [(cfg, driver, factories, task) for task in tasks]
    resolved_workers = resolve_workers(workers)
    if resolved_workers > 1 and len(payloads) > 1:
        records = run_batch(_play_episode, payloads, workers=resolved_workers)
    else:
        records = [_play_episode(payload) for payload in payloads]

    n_agents = len(cfg.agents)
    payoffs_by_agent: list[list[float]] = [[] for _ in range(n_agents)]
    by_group: dict[int, list[EpisodeRecord]] = {}
    budget_measurements: list[BudgetMeasurement] = []
    for record in records:
        for index, value in enumerate(record.payoffs):
            payoffs_by_agent[index].append(value)
        by_group.setdefault(record.group_id, []).append(record)
        budget_measurements.extend(record.budgets)
    ordered_groups = sorted(by_group)

    summary_rows: list[dict[str, Any]] = []
    means_by_agent: list[list[float]] = []
    for index, name in enumerate(cfg.agents):
        stats = summarize(payoffs_by_agent[index])
        group_means = [
            float(np.mean([record.payoffs[index] for record in by_group[group_id]]))
            for group_id in ordered_groups
        ]
        means_by_agent.append(group_means)
        summary_rows.extend(
            [
                {"metric": f"mean_payoff[{name}]", "value": stats.mean},
                {"metric": f"sd_payoff[{name}]", "value": stats.sd},
                {"metric": f"se_payoff[{name}]", "value": summarize(group_means).se},
                {"metric": f"episodes[{name}]", "value": stats.n},
            ]
        )

    comparisons = _pairwise_comparisons(cfg, means_by_agent)
    merged_budgets = merge_measurements(budget_measurements)
    digest_payload = [record.data_dict() for record in records]
    fairness = {
        "episodes": len(records),
        "groups": len(groups),
        "seatings_per_group": len(groups[0].seatings) if groups else 0,
        "duplicate": cfg.duplicate,
        "seat_rotation": cfg.seat_rotation,
        "rotation": cfg.rotation,
        "zero_sum_checked": bool(getattr(driver, "zero_sum", False)),
        "workers": resolved_workers,
    }
    notes = [
        "common random numbers: deck streams are key-addressed by (block, deal) in the core "
        "CRN registry, so every seating of a deal replays the same deck order",
        "paired comparison statistic: per-group mean difference over duplicate seatings",
        "standard errors of mean payoffs use one average per deal group",
        "the receipt digest covers per-episode payoffs only; wall-clock timings are excluded",
    ]
    if cfg.budget_ms is not None:
        notes.append(
            f"all agents measured against an equalised wall-clock budget of {cfg.budget_ms} ms"
        )
    results: dict[str, Any] = {
        "status": "ran",
        "summary": summary_rows,
        "comparisons": comparisons,
        "budgets": [measurement.to_dict() for measurement in merged_budgets],
        "fairness": fairness,
        "notes": notes,
    }
    receipt = Receipt(
        name=f"{cfg.game}:{'+'.join(cfg.agents)}",
        status="ran",
        command=cfg.command or "<unset>",
        root_seed=cfg.root_seed,
        sample_size=len(records),
        digest=sha256_digest(digest_payload),
        episodes=[record.to_dict() for record in records],
        results=results,
        environment=environment_manifest(bit_generator=cfg.bit_generator),
        config=asdict(cfg),
    ).with_timestamp()
    return MatchReport(config=cfg, results=results, receipt=receipt)
