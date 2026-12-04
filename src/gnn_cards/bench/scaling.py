"""Throughput-tier measurements with their machine and contention context.

The handoff (§13) asks for throughput tiers measured honestly: a curve taken
while other work runs is labelled ``contended`` and is never presented as the
tier's scaling. This module is the runnable entry point that produces those
receipts:

    uv run python -m gnn_cards.bench.scaling --workload shuffle \
        --worker-counts 1,2,4,8 --items 32 --shuffles 6000 \
        --out docs/_build/cards-bench/scaling-shuffle.json \
        --report docs/_build/cards-bench/scaling-shuffle.md

Three workloads, each measured with the same rules:

``shuffle``
    CPU-bound deck shuffles drawn from the CRN deck stream. This is the tier
    curve: units are shuffles, so throughput is shuffles per second.
``kernel``
    The batched Fisher-Yates kernel over pre-drawn index streams, reported with
    the backend that actually ran. Without the ``perf`` extra the backend is the
    NumPy fallback and the Numba tier is *unmeasured*, never estimated.
``episode``
    Synthetic harness episodes, which include agent construction, budget
    wrapping and payoff recording. This measures the harness path, not a game.

Every run records the command, root seed, payload digest, physical and logical
cores, the resolved worker bound, the load average before and after, and the
contention label, and writes a JSON receipt plus a Markdown table.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np

from gnn_cards.api import Agent
from gnn_cards.bench.crn import DealStreams, block_registry, block_tree, matchup_tree
from gnn_cards.bench.harness import MatchConfig, run_match
from gnn_cards.bench.report import (
    cpu_model,
    physical_core_count,
    sha256_digest,
)
from gnn_cards.bench.synthetic import SignalAgent, SyntheticDriver
from gnn_cards.core.rng import fisher_yates
from gnn_cards.parallel.numba_kernels import apply_fisher_yates, draw_fisher_yates_indices
from gnn_cards.parallel.pool import (
    ScalingCurve,
    default_worker_bound,
    load_average,
    logical_core_count,
    measure_scaling,
)

__all__ = [
    "contention_label",
    "episode_units",
    "kernel_units",
    "main",
    "shuffle_units",
]


def contention_label(load_one_minute: float | None, cores: int) -> str:
    """Label a measurement ``contended`` when other work is competing.

    The rule is deliberately blunt: if the one-minute load average exceeds the
    physical core count, this machine is running someone else's work as well, and
    the curve cannot describe this tier.
    """
    if load_one_minute is None:
        return "unknown"
    return "contended" if load_one_minute > cores else "quiet"


@dataclass(frozen=True, slots=True)
class _ShuffleSpec:
    """One bundle of shuffles drawn from a key-addressed CRN deck stream."""

    block_id: int
    deal_id: int
    shuffles: int
    root_seed: int
    experiment: str


def shuffle_units(spec: _ShuffleSpec) -> float:
    """Shuffle ``spec.shuffles`` decks and return the number of shuffles."""
    streams = DealStreams(
        block_id=spec.block_id,
        deal_id=spec.deal_id,
        registry=block_registry(
            matchup_tree(spec.root_seed, spec.experiment, "shuffle"), spec.block_id
        ),
        tree=block_tree(
            matchup_tree(spec.root_seed, spec.experiment, "shuffle"), spec.block_id
        ),
    )
    rng = streams.deck()
    deck = tuple(range(52))
    for _ in range(spec.shuffles):
        fisher_yates(deck, rng)
    return float(spec.shuffles)


@dataclass(frozen=True, slots=True)
class _KernelSpec:
    """One batch of kernel shuffles over pre-drawn index streams."""

    rows: int
    root_seed: int
    experiment: str
    backend: str


def kernel_units(spec: _KernelSpec) -> float:
    """Apply ``spec.rows`` pre-drawn shuffles and return the rows processed."""
    rng = matchup_tree(spec.root_seed, spec.experiment, "kernel").generator("indices")
    indices = draw_fisher_yates_indices(52, spec.rows, rng)
    apply_fisher_yates(list(range(52)), indices, backend=spec.backend)
    return float(spec.rows)


@dataclass(frozen=True, slots=True)
class _EpisodeSpec:
    """One synthetic match: duplicate dealing, rotation, budgets, receipts."""

    deals: int
    root_seed: int
    experiment: str


def episode_units(spec: _EpisodeSpec) -> float:
    """Play one synthetic match and return the number of episodes."""
    cfg = MatchConfig(
        game="synthetic-predict",
        agents=("sig-90", "sig-50"),
        n_deals=spec.deals,
        root_seed=spec.root_seed,
        experiment=spec.experiment,
        command="gnn_cards.bench.scaling:episode_units",
        bootstrap_resamples=200,
    )
    driver = SyntheticDriver(2, edges=[0.9, 0.5], mode="zero_sum")
    # ``SignalAgent`` is a frozen dataclass, so its ``compute_budget`` field is
    # read-only while ``api.Agent`` declares a mutable attribute; the agent is
    # still protocol-complete at runtime.
    factories = cast(
        Mapping[str, Callable[[], Agent]],
        {
            "sig-90": lambda: SignalAgent(name="sig-90"),
            "sig-50": lambda: SignalAgent(name="sig-50"),
        },
    )
    report = run_match(cfg, driver, factories=factories, workers=1)
    return float(report.receipt.sample_size)


def _payload_digest(payload: Any) -> str:
    """Return the digest of the measured payload, so a curve can be re-derived."""
    return sha256_digest(payload)


def _machine() -> dict[str, Any]:
    cores = physical_core_count() or logical_core_count()
    return {
        "cpu_model": cpu_model(),
        "platform": sys.platform,
        "physical_cores": cores,
        "logical_cores": logical_core_count(),
        "worker_bound": default_worker_bound(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }


def _render_markdown(receipt: dict[str, Any]) -> str:
    curve = receipt["curve"]
    lines = [
        f"# {receipt['workload']} throughput tiers",
        "",
        f"Status: **{receipt['status']}** — {receipt['contention']['label']}"
        f" (load average {receipt['contention']['before']} before,"
        f" {receipt['contention']['after']} after).",
        "",
        f"Command: `{receipt['command']}`",
        "",
        f"Seed {receipt['root_seed']}, payload digest `{receipt['payload_digest']}`.",
        "",
        "```",
        f"machine        {receipt['machine']['cpu_model']}",
        f"cores          {receipt['machine']['physical_cores']} physical,"
        f" {receipt['machine']['logical_cores']} logical",
        f"worker bound   {receipt['machine']['worker_bound']} (physical cores - 2)",
        f"workers bound  {receipt['worker_bound']}",
        "```",
        "",
        "| workers | wall s | cpu s | units | units/s | units/cpu s | speedup |"
        " cpu ratio | efficiency |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for point in curve["points"]:
        per_cpu = point["units_per_cpu_second"]
        cpu_ratio = point["cpu_ratio"]
        lines.append(
            f"| {point['workers']} | {point['wall_seconds']:.3f} | {point['cpu_seconds']:.3f} |"
            f" {point['units']:.0f} | {point['throughput']:.1f} |"
            f" {'n/a' if per_cpu is None else f'{per_cpu:.1f}'} |"
            f" {point['speedup']:.3f} |"
            f" {'n/a' if cpu_ratio is None else f'{cpu_ratio:.3f}'} |"
            f" {point['efficiency']:.3f} |"
        )
    lines += [
        "",
        "Wall-clock speedup is relative to the first point and measures the machine"
        " as much as the tier; units per CPU second and the CPU ratio (this point's CPU"
        " seconds over the baseline's) stay comparable when other work is using the box."
        " A wall speedup above the worker count means the baseline point was slowed by"
        " something other than this workload, not that the tier scaled super-linearly.",
        "",
        "Tiers:",
    ]
    for tier in receipt["tiers"]:
        lines.append(f"- `{tier['tier']}`: available={tier['available']} — {tier['detail']}")
    lines += ["", receipt["note"], ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Measure one workload and write its receipt and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=("shuffle", "kernel", "episode"), default="shuffle")
    parser.add_argument("--worker-counts", default="1,2,4,8")
    parser.add_argument("--items", type=int, default=32)
    parser.add_argument("--shuffles", type=int, default=6000)
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--deals", type=int, default=20)
    parser.add_argument("--root-seed", type=int, default=20261102)
    parser.add_argument("--experiment", default="throughput")
    parser.add_argument("--backend", choices=("auto", "numba", "numpy"), default="auto")
    parser.add_argument("--out", default="")
    parser.add_argument("--report", default="")
    args = parser.parse_args(argv)
    if args.items < 1:
        raise SystemExit("--items must be positive")

    worker_counts = [int(part) for part in args.worker_counts.split(",") if part]
    machine = _machine()
    before = load_average()
    label = contention_label(before[0] if before else None, machine["physical_cores"])

    # Each workload has its own spec type; the measured function and its payload
    # are bound together here so the tiers share one measurement path.
    function: Callable[..., float]
    payload: list[Any]
    note: str

    if args.workload == "shuffle":
        function = shuffle_units
        payload = [
            _ShuffleSpec(
                block_id=index,
                deal_id=0,
                shuffles=args.shuffles,
                root_seed=args.root_seed,
                experiment=args.experiment,
            )
            for index in range(args.items)
        ]
        units = args.items * args.shuffles
        note = (
            "Units are deck shuffles drawn from key-addressed CRN deck streams. A point measured "
            "while other work runs describes this machine under that load, not the tier."
        )
    elif args.workload == "kernel":
        function = kernel_units
        payload = [
            _KernelSpec(
                rows=args.rows,
                root_seed=args.root_seed,
                experiment=f"{args.experiment}-{index}",
                backend=args.backend,
            )
            for index in range(args.items)
        ]
        units = args.items * args.rows
        note = (
            "Units are batched Fisher-Yates rows over pre-drawn index streams. The backend label "
            "records which path actually ran; without the perf extra the Numba tier is unmeasured."
        )
    else:
        function = episode_units
        payload = [
            _EpisodeSpec(
                deals=args.deals,
                root_seed=args.root_seed,
                experiment=f"{args.experiment}-{index}",
            )
            for index in range(args.items)
        ]
        units = args.items * args.deals * 2
        note = (
            "Units are synthetic harness episodes: agent construction, budget wrapping, duplicate "
            "seating, payoff recording and receipt digest. No game rules are involved."
        )

    curve: ScalingCurve = measure_scaling(
        function,
        payload,
        worker_counts=worker_counts,
        contention=label,
        notes=note,
    )
    after = load_average()
    from gnn_cards.parallel import tier_status

    receipt: dict[str, Any] = {
        "workload": args.workload,
        "status": "ran" if label != "contended" else "contended",
        "command": " ".join([sys.executable, "-m", "gnn_cards.bench.scaling", *sys.argv[1:]]),
        "root_seed": args.root_seed,
        "experiment": args.experiment,
        "payload_digest": _payload_digest([asdict(item) for item in payload]),
        "units_total": units,
        "worker_bound": default_worker_bound(),
        "machine": machine,
        "contention": {
            "label": label,
            "before": before,
            "after": after,
            "basis": (
                "the 1-minute load average against the physical core count, sampled before and "
                "after the run; a run that fans out to many workers raises the load itself, so a "
                "contended label can also mean this run's own workers"
            ),
        },
        "curve": curve.to_dict(),
        "tiers": tier_status(),
        "note": note,
    }
    if args.workload == "kernel":
        # The label of the path that actually ran: an explicit request for the
        # Numba tier fails when the extra is missing, so "auto" falling back to
        # NumPy is recorded as the NumPy path, never as the Numba tier.
        from gnn_cards.parallel.numba_kernels import numba_available

        receipt["backend"] = (
            "numpy" if args.backend == "numpy" or not numba_available() else "numba"
        )
    rendered = _render_markdown(receipt)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True, default=str)
    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as handle:
            handle.write(rendered)
    print(rendered)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
