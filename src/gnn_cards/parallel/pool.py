"""L6 CPU process-pool helpers (handoff §13.1 tier T3).

The worker bound is derived from *physical* cores: this machine reports
``hw.physicalcpu``, which is the number that matters for CPU-bound pools.
Hyperthreads are recorded but do not raise the bound. The fleet rule is never to
fan out more workers than physical cores minus two, so the default bound is
``max(1, physical_cores - 2)`` and explicit requests are clamped to it.

Measurements taken while other work is running are labelled ``contended`` with
the observed load average; a scaling curve under someone else's load is not a
property of this code.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from gnn_cards.bench.report import physical_core_count

__all__ = [
    "ScalingCurve",
    "ScalingPoint",
    "cpu_seconds",
    "default_worker_bound",
    "load_average",
    "logical_core_count",
    "measure_scaling",
    "resolve_workers",
    "run_batch",
]

def logical_core_count() -> int:
    """Return the logical core count (hyperthreads included)."""
    return os.cpu_count() or 1


def default_worker_bound(reserve: int = 2) -> int:
    """Return ``max(1, physical_cores - reserve)``."""
    if reserve < 0:
        raise ValueError("reserve must be non-negative")
    physical = physical_core_count() or logical_core_count()
    return max(1, physical - reserve)


def resolve_workers(requested: int | None) -> int:
    """Clamp a requested worker count to the physical-core bound."""
    bound = default_worker_bound()
    if requested is None:
        return bound
    if requested < 1:
        raise ValueError("workers must be at least 1")
    return max(1, min(requested, bound))


def load_average() -> tuple[float, float, float] | None:
    """Return the 1/5/15-minute load averages when the platform provides them."""
    try:
        return os.getloadavg()
    except (AttributeError, OSError):
        return None


def cpu_seconds() -> float:
    """CPU seconds burned by this process and its reaped children.

    Wall-clock ratios taken on a shared machine measure the neighbours as much
    as the tier, so every measurement records CPU time as well: units per CPU
    second stays comparable across runs, while wall-clock speedup does not. The
    children of an executor count once their parent has reaped them, which
    ``ProcessPoolExecutor`` does on exit. Platforms without ``resource`` report
    zero, and the receipt then says so instead of inventing a number.
    """
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX platforms
        return 0.0
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime)


def run_batch[T, R](
    function: Callable[[T], R],
    items: Sequence[T],
    *,
    workers: int | None = None,
    chunksize: int = 1,
) -> list[R]:
    """Order-preserving parallel map over ``items``.

    ``function`` must be a module-level callable and every item must be
    picklable. With ``workers <= 1`` (or a single item) the map runs serially in
    this process, which keeps small deterministic runs out of the pool.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    resolved = resolve_workers(workers)
    if resolved <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    with ProcessPoolExecutor(max_workers=resolved) as executor:
        return list(executor.map(function, items, chunksize=chunksize))


@dataclass(frozen=True, slots=True)
class ScalingPoint:
    """One worker-count measurement."""

    workers: int
    wall_seconds: float
    units: float
    throughput: float
    speedup: float
    efficiency: float
    cpu_seconds: float = 0.0
    cpu_ratio: float | None = None

    def units_per_cpu_second(self) -> float | None:
        """Units completed per CPU second, or ``None`` when CPU time is unknown."""
        if self.cpu_seconds <= 0.0:
            return None
        return self.units / self.cpu_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "workers": self.workers,
            "wall_seconds": self.wall_seconds,
            "cpu_seconds": self.cpu_seconds,
            "units": self.units,
            "throughput": self.throughput,
            "units_per_cpu_second": self.units_per_cpu_second(),
            "speedup": self.speedup,
            "cpu_ratio": self.cpu_ratio,
            "efficiency": self.efficiency,
        }


@dataclass(frozen=True, slots=True)
class ScalingCurve:
    """A measured scaling curve with its machine and contention context."""

    points: tuple[ScalingPoint, ...]
    physical_cores: int | None
    logical_cores: int
    worker_bound: int
    contention: str
    load_average: tuple[float, float, float] | None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "points": [point.to_dict() for point in self.points],
            "physical_cores": self.physical_cores,
            "logical_cores": self.logical_cores,
            "worker_bound": self.worker_bound,
            "contention": self.contention,
            "load_average": self.load_average,
            "notes": self.notes,
        }


def measure_scaling[T](
    function: Callable[[T], float],
    items: Sequence[T],
    *,
    worker_counts: Sequence[int],
    repeats: int = 1,
    contention: str = "unknown",
    notes: str = "",
) -> ScalingCurve:
    """Measure wall-clock and CPU throughput for each requested worker count.

    ``function(item)`` returns the number of units of work completed for that
    item (for example, decks shuffled or games played). The throughput is the
    total returned units divided by wall-clock seconds. The first worker count is
    used as the speedup baseline for both wall-clock speedup and total CPU cost:
    ``cpu_ratio`` is this point's CPU seconds over the baseline's, so it is 1.0
    when parallelising burned the same total CPU and above 1 when it duplicated
    effort (per-worker imports, task pickling).
    """
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if contention not in {"quiet", "contended", "unknown"}:
        raise ValueError("contention must be 'quiet', 'contended', or 'unknown'")
    if not items:
        raise ValueError("items must not be empty")
    points: list[ScalingPoint] = []
    baseline: float | None = None
    baseline_cpu: float | None = None
    bound = default_worker_bound()
    for requested in worker_counts:
        workers = resolve_workers(requested)
        wall = 0.0
        units = 0.0
        cpu = 0.0
        for _ in range(repeats):
            cpu_started = cpu_seconds()
            started = time.perf_counter()
            results = run_batch(function, items, workers=workers)
            wall += time.perf_counter() - started
            cpu += max(0.0, cpu_seconds() - cpu_started)
            units += float(sum(results))
        throughput = units / wall if wall > 0.0 else float("inf")
        if baseline is None:
            baseline = throughput
        if baseline_cpu is None:
            baseline_cpu = cpu
        speedup = throughput / baseline if baseline > 0.0 else float("inf")
        cpu_ratio = cpu / baseline_cpu if baseline_cpu and cpu > 0.0 else None
        points.append(
            ScalingPoint(
                workers=workers,
                wall_seconds=wall,
                units=units,
                throughput=throughput,
                speedup=speedup,
                efficiency=speedup / workers,
                cpu_seconds=cpu,
                cpu_ratio=cpu_ratio,
            )
        )
    return ScalingCurve(
        points=tuple(points),
        physical_cores=physical_core_count(),
        logical_cores=logical_core_count(),
        worker_bound=bound,
        contention=contention,
        load_average=load_average(),
        notes=notes,
    )
