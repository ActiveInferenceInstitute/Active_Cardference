# `gnn_cards.parallel` — throughput tiers

Read the repository [`AGENTS.md`](../../../AGENTS.md) and
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) first. This
file adds only module-local rules and API notes.

## Files

| File | Responsibility |
|---|---|
| `pool.py` | bounded process pool, worker bound, scaling curves |
| `numba_kernels.py` | optional jitted shuffle kernels (behind the `perf` extra) |
| `ray_backend.py` | optional Ray backend (not installed, unmeasured) |
| `__init__.py` | `tier_status()`: availability of every tier |

## Local rules

1. **Bound the pool by physical cores.** `default_worker_bound()` is
   `max(1, physical_cores - 2)`; requests are clamped, never raised. Logical
   cores are recorded but do not raise the bound.
2. **Label contention, and measure CPU time too.** A curve measured while other
   work runs is `contended`; it describes the machine under that load, not the
   tier. Record the load average before and after, *and* CPU seconds per point:
   wall-clock ratios on a shared machine measure the neighbours, while units per
   CPU second stays comparable across runs. A wall-clock speedup above the
   worker count means the baseline was slowed by something else, never that the
   tier scaled super-linearly.
3. **Unmeasured is a result.** When an optional dependency is missing, report
   `available=False` and the install command. Never extrapolate a speedup.
4. **Kernels do not draw randomness.** The RNG service draws the Fisher-Yates
   index stream; a kernel only applies it, so it must reproduce
   `gnn_cards.core.rng.fisher_yates` exactly for every row.
5. **One body, two tiers.** The NumPy path and the Numba path share a single
   loop body, so they cannot drift apart between environments.

## API notes

- `resolve_workers(requested)` — clamped worker count; `None` means the bound.
- `run_batch(function, items, *, workers=None, chunksize=1)` — order-preserving
  map; runs serially when one worker is resolved so small deterministic runs stay
  in-process.
- `measure_scaling(function, items, *, worker_counts, repeats=1, contention=,
  notes=)` — `function(item)` returns the units completed for that item;
  throughput is units per second and the first worker count is the baseline.
  Every point carries wall seconds, CPU seconds (this process plus its reaped
  children), `units_per_cpu_second()` and `cpu_ratio` (this point's CPU seconds
  over the baseline's: 1.0 when parallelising cost no extra CPU).
- `cpu_seconds()` — CPU time of this process plus reaped children; returns 0.0
  where the platform has no `resource` module, and receipts then say `n/a`.
- `tier_status()` — `process-pool`, `numba`, `ray` with an availability flag and
  a detail string; lazy imports keep the package importable without extras.
- `apply_fisher_yates(deck, indices, *, backend="auto"|"numba"|"numpy")` —
  returns `(rows, backend_label)`; the label is what a receipt must record.
- `draw_fisher_yates_indices(n_cards, rows, rng)` — the index stream, column `c`
  holding step `index = c + 1`, drawn with `bounded_below`.

## Checks

```bash
uv run pytest tests/bench/test_parallel_tiers.py -q
uv sync --extra perf   # then: uv run pytest tests/bench/test_parallel_tiers.py -q
uv run ruff check . && uv run mypy
```
