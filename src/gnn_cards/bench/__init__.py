"""L6 benchmark harness, CRN, duplicate dealing, budgets, statistics.

Import submodules directly (``from gnn_cards.bench.harness import run_match``);
this package deliberately re-exports nothing so that importing it stays cheap
and does not pull the statistics or parallel layers into every process.
"""
