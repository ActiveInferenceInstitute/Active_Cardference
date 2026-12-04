"""Tests for the throughput tiers: worker bound, batch order, numba equivalence."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.core.rng import SeedTree, fisher_yates
from gnn_cards.parallel import tier_status
from gnn_cards.parallel.numba_kernels import (
    NumbaUnavailable,
    apply_fisher_yates,
    draw_fisher_yates_indices,
    kernel_status,
    numba_available,
)
from gnn_cards.parallel.pool import (
    default_worker_bound,
    logical_core_count,
    measure_scaling,
    resolve_workers,
    run_batch,
)
from gnn_cards.parallel.ray_backend import RayUnavailable, ray_available, ray_status, run_batch_ray


def _square(value: int) -> int:
    return value * value


def _unit(value: int) -> float:
    _ = value
    return 1.0


def test_worker_bound_follows_the_physical_core_rule() -> None:
    physical = default_worker_bound() + 2
    assert default_worker_bound() == max(1, physical - 2)
    assert resolve_workers(None) == default_worker_bound()
    assert resolve_workers(1) == 1
    assert default_worker_bound(reserve=0) >= 1
    if logical_core_count() >= 2:
        assert resolve_workers(1000) == default_worker_bound()
    with pytest.raises(ValueError):
        resolve_workers(0)
    with pytest.raises(ValueError):
        default_worker_bound(reserve=-1)


def test_run_batch_is_order_preserving_in_both_tiers() -> None:
    items = list(range(12))
    assert run_batch(_square, items, workers=1) == [value * value for value in items]
    assert run_batch(_square, items, workers=3) == [value * value for value in items]
    assert run_batch(_square, [7], workers=4) == [49]


def test_measure_scaling_reports_points_and_labels_contention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pin the core count so the curve is exercised the same way on a small CI
    # runner as on a workstation; resolve_workers clamps to the bound either way.
    monkeypatch.setattr("gnn_cards.parallel.pool.physical_core_count", lambda: 8)
    curve = measure_scaling(
        _unit,
        list(range(8)),
        worker_counts=[1, 2],
        contention="contended",
        notes="unit test",
    )
    assert [point.workers for point in curve.points] == [1, 2]
    assert curve.points[0].speedup == pytest.approx(1.0)
    assert curve.points[0].units == pytest.approx(8.0)
    assert curve.points[1].efficiency == pytest.approx(curve.points[1].speedup / 2.0)
    assert curve.contention == "contended"
    assert curve.load_average is not None
    assert curve.worker_bound == default_worker_bound()
    assert curve.to_dict()["contention"] == "contended"
    with pytest.raises(ValueError):
        measure_scaling(_unit, [], worker_counts=[1])
    with pytest.raises(ValueError):
        measure_scaling(_unit, [1], worker_counts=[1], contention="busy")
    with pytest.raises(ValueError):
        measure_scaling(_unit, [1], worker_counts=[1], repeats=0)


def test_scaling_records_cpu_time_so_a_shared_machine_is_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each point measures a delta from cumulative process and child CPU time."""
    monkeypatch.setattr("gnn_cards.parallel.pool.physical_core_count", lambda: 8)
    cumulative = iter((10.0, 12.0, 12.0, 17.0, 17.0, 20.0))
    monkeypatch.setattr("gnn_cards.parallel.pool.cpu_seconds", lambda: next(cumulative))
    curve = measure_scaling(
        _unit,
        list(range(4)),
        worker_counts=[1, 2, 2],
        contention="quiet",
        notes="cpu accounting",
    )
    assert [point.cpu_seconds for point in curve.points] == [2.0, 5.0, 3.0]
    assert [point.cpu_ratio for point in curve.points] == [1.0, 2.5, 1.5]
    units_per_cpu = [point.units_per_cpu_second() for point in curve.points]
    assert units_per_cpu == pytest.approx([2.0, 0.8, 4 / 3])
    assert curve.to_dict()["points"][1]["cpu_seconds"] == 5.0


def test_numba_kernel_reproduces_the_reference_shuffle_exactly() -> None:
    """The tier must not change the permutation the reference path produces."""
    deck = list(range(52))
    rows = 5
    expected = [
        fisher_yates(deck, SeedTree(root_seed=13).child("deal", row).generator("deck"))
        for row in range(rows)
    ]
    indices = np.vstack(
        [
            draw_fisher_yates_indices(
                52, 1, SeedTree(root_seed=13).child("deal", row).generator("deck")
            )
            for row in range(rows)
        ]
    )
    shuffled, backend = apply_fisher_yates(deck, indices)
    assert backend == ("numba" if numba_available() else "numpy")
    for row in range(rows):
        assert tuple(int(card) for card in shuffled[row]) == expected[row]
    for row in shuffled:
        assert sorted(int(card) for card in row) == sorted(deck)


def test_numba_tier_requires_the_perf_extra_when_absent() -> None:
    indices = draw_fisher_yates_indices(8, 2, SeedTree(root_seed=3).generator("deck"))
    shuffled, backend = apply_fisher_yates(list(range(8)), indices, backend="numpy")
    assert backend == "numpy"
    assert shuffled.shape == (2, 8)
    if numba_available():
        from_numba, label = apply_fisher_yates(list(range(8)), indices, backend="numba")
        assert label == "numba"
        assert np.array_equal(from_numba, shuffled)
    else:
        with pytest.raises(NumbaUnavailable):
            apply_fisher_yates(list(range(8)), indices, backend="numba")


def test_kernel_input_validation() -> None:
    indices = draw_fisher_yates_indices(8, 2, SeedTree(root_seed=4).generator("deck"))
    with pytest.raises(ValueError):
        apply_fisher_yates([], indices)
    with pytest.raises(ValueError):
        apply_fisher_yates(list(range(8)), indices[:, :3])
    with pytest.raises(ValueError):
        apply_fisher_yates(list(range(8)), np.full((2, 7), -1, dtype=np.int64))
    with pytest.raises(ValueError):
        apply_fisher_yates(list(range(8)), np.full((2, 7), 99, dtype=np.int64))
    with pytest.raises(ValueError):
        apply_fisher_yates(list(range(8)), indices, backend="turbo")
    with pytest.raises(ValueError):
        draw_fisher_yates_indices(0, 1, SeedTree(root_seed=5).generator("deck"))
    with pytest.raises(ValueError):
        draw_fisher_yates_indices(4, 0, SeedTree(root_seed=5).generator("deck"))
    # A one-card deck needs no draws and comes back unchanged.
    empty_indices = draw_fisher_yates_indices(1, 2, SeedTree(root_seed=5).generator("deck"))
    assert empty_indices.shape == (2, 0)
    single, _ = apply_fisher_yates([7], empty_indices, backend="numpy")
    assert single.tolist() == [[7], [7]]


def test_optional_tier_status_is_honest() -> None:
    numba_state = kernel_status()
    assert numba_state["tier"] == "numba"
    assert numba_state["available"] is numba_available()
    assert ("numba" in numba_state["detail"]) or numba_state["available"]
    ray_state = ray_status()
    assert ray_state["tier"] == "ray"
    assert ray_state["available"] is ray_available()
    if not ray_available():
        with pytest.raises(RayUnavailable):
            run_batch_ray(_square, [1, 2], workers=1)
    tiers = [entry["tier"] for entry in tier_status()]
    assert tiers == ["process-pool", "numba", "ray"]
