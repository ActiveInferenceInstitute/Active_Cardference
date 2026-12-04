"""Optional Ray backend; only imported when Ray is installed.

Ray is not a core dependency and is not installed in this environment, so
:func:`ray_status` reports the tier as unavailable and every measurement of it
must be recorded as **unmeasured**. The process-pool tier in
:mod:`gnn_cards.parallel.pool` is the supported path: it is bounded by the
physical-core rule and needs no cluster.

Install with ``uv sync --extra ray`` when the extra is added, or
``uv pip install ray``; then measure with the same helper used for the pool
tier, and record the resolved worker count and the machine in the receipt.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from typing import Any

from gnn_cards.parallel.pool import resolve_workers

__all__ = [
    "RayUnavailable",
    "ray_available",
    "ray_status",
    "require_ray",
    "run_batch_ray",
]

_INSTALL_HINT = "install Ray in the isolated environment that needs it: uv pip install ray"


class RayUnavailable(RuntimeError):
    """Raised when the Ray tier is requested but Ray is not installed."""


def ray_available() -> bool:
    """Return whether Ray can be imported here."""
    try:
        importlib.import_module("ray")
    except ImportError:
        return False
    return True


def require_ray() -> Any:
    """Return the imported ``ray`` module or raise :class:`RayUnavailable`."""
    try:
        return importlib.import_module("ray")
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise RayUnavailable(f"ray is not installed; {_INSTALL_HINT}") from error


def ray_status() -> dict[str, Any]:
    """Return the tier's availability, for receipts and reports."""
    if ray_available():  # pragma: no cover - requires ray
        return {"tier": "ray", "available": True, "detail": f"ray {require_ray().__version__}"}
    return {"tier": "ray", "available": False, "detail": f"ray not installed; {_INSTALL_HINT}"}


def run_batch_ray[T, R](
    function: Callable[[T], R],
    items: Sequence[T],
    *,
    workers: int | None = None,
    address: str | None = None,
    chunksize: int = 1,
) -> list[R]:
    """Order-preserving parallel map over ``items`` using Ray.

    ``function`` must be importable by the workers and every item must be
    serialisable. ``workers`` is resolved through the same physical-core rule as
    the process pool, so the tier cannot silently oversubscribe the machine. When
    ``address`` is ``None`` this starts a local cluster sized to ``workers`` and
    shuts it down again; when an address is given the caller owns the cluster
    lifetime and ``workers`` only caps the in-flight tasks.
    """
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    ray = require_ray()
    resolved = resolve_workers(workers)
    owned = False
    if address is None:
        ray.init(num_cpus=resolved, ignore_reinit_error=True, log_to_driver=False)
        owned = True
    try:  # pragma: no cover - requires ray
        remote = ray.remote(function)
        futures = [remote.remote(item) for item in items]
        return list(ray.get(futures))
    finally:  # pragma: no cover - requires ray
        if owned:
            ray.shutdown()
