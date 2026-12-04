# `tests/` — test suite

The pytest suite exercises the upstream GNN parser, Cardference's default
NumPy renderer, and explicit pymdp cross-backend checks. Heavy statistical
and classical golden suites are marked `slow`/`golden` and run serially.

## Running

```bash
uv sync --locked --extra dev --extra aif
./run.sh test          # fast gate (pytest -m "not slow and not gnn_runtime")
./run.sh test-full     # full gate, once per change set
./run.sh lint          # ruff
./run.sh types         # mypy
./run.sh gnn           # pinned GNN conformance
./run.sh package       # build and test installed artifacts
uv run pytest tests/core   # one area, over the locked environment
```

`pyproject.toml` sets `addopts = "-ra --strict-markers"` and declares three
markers:

- `slow` — long-running statistical validation.
- `golden` — classical Monte Carlo golden tests.
- `gnn_runtime` — requires the pinned GNN parser runtime.

Because `--strict-markers` is on, every marker used in a test must be declared.

## Areas

| Directory | Focus |
| --- | --- |
| `core/` | RNG, deck algebra, zones, operations, visibility, event log (`tests/core/conftest.py` holds shared fixtures). |
| `engine/` | Orchestrator and phase machine. |
| `games/` | Per-game rule modules and observation contracts. |
| `validation/` | Hand evaluators, golden blackjack/baccarat/kuhn/leduc/war, poker frequencies, equity, reference solvers. |
| `agents/` | Strategy zoo: AIF, rule, trivial, decision strategies, blackjack charts. |
| `aif/` | GNN binding A/B derivation, renderers, equivalence, per-game sanity. |
| `gnn_binding/` | Multi-game GNN documents and play profiles. |
| `bench/` | Match harness, CRN, duplicate deals, budgets, statistics, tournament, robustness. |
| `dashboard/` | Dashboard evidence and model inspection. |
| top-level `test_*.py` | GNN spec, manuscript hydration/render binding, model-inference audit, smoke. |

## Related gates

- Lint/type: `./run.sh lint` and `./run.sh types`.
- GNN conformance: `./run.sh gnn` (exit `2` means the pinned runtime is
  unavailable and is **not** a pass).
- All of them, with the measured runtimes: [`../docs/RUN_GUIDE.md`](../docs/RUN_GUIDE.md)
  and [`../docs/gate-metrics.md`](../docs/gate-metrics.md).

Results quoted in docs must come from executed code with the command recorded —
see [`../docs/testing.md`](../docs/testing.md) and [`../AGENTS.md`](../AGENTS.md).
