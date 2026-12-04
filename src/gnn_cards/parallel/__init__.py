"""CPU process pools, Numba kernels, optional Ray backend.

``tier_status`` imports the optional modules lazily so that importing this
package stays cheap and never requires an optional dependency.
"""

from __future__ import annotations

from typing import Any

__all__ = ["tier_status"]


def tier_status() -> list[dict[str, Any]]:
    """Return the availability of every throughput tier.

    A receipt may only claim a speedup for a tier whose ``available`` is true;
    everything else is unmeasured. The process pool reports the physical-core
    worker bound it resolves to on this machine.
    """
    from gnn_cards.bench.report import physical_core_count
    from gnn_cards.parallel.numba_kernels import kernel_status
    from gnn_cards.parallel.pool import default_worker_bound, load_average, logical_core_count
    from gnn_cards.parallel.ray_backend import ray_status

    cores = physical_core_count()
    physical = cores if cores is not None else logical_core_count()
    pool = {
        "tier": "process-pool",
        "available": True,
        "detail": (
            f"physical cores {physical}, logical cores {logical_core_count()}, "
            f"worker bound {default_worker_bound()}, load average {load_average()}"
        ),
    }
    return [pool, kernel_status(), ray_status()]
