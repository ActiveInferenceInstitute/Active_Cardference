#!/usr/bin/env bash
# The repository gate. Every arm is defined once, in scripts/gate.py.
#
#   ./run.sh lint        ruff check over the whole tree
#   ./run.sh types       mypy (strict) over src/gnn_cards
#   ./run.sh test        fast suite
#   ./run.sh test-full   every test, including slow/golden
#   ./run.sh docs        relative links, documentation index, metrics receipt
#   ./run.sh gnn         pinned GNN parser: runtime tests + per-document conformance
#   ./run.sh manuscript  committed render binding still describes this tree
#   ./run.sh metrics     committed gate metrics still describe this tree
#   ./run.sh package     build and test isolated release artifacts
#   ./run.sh all         every arm, stopping at the first failure
#   ./run.sh measure     time every arm and rewrite docs/gate-metrics.md
#
# CI runs the same arms; see docs/RUN_GUIDE.md. The environment is installed
# once (`uv sync --locked --extra dev`); the gate asserts it instead
# of re-resolving it under an arm.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec uv run --locked --no-sync python scripts/gate.py "$@"
