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

# The gate's tested uv version is declared once here. `required-version` in
# pyproject.toml is the supported range; this is the release the gate and CI
# actually run. Keep it in sync with the setup-uv pin in CI.
UV_GATE_VERSION="0.13.7"

_have_uv="$(command -v uv >/dev/null 2>&1 && uv --version 2>/dev/null | awk '{print $2}')"
if [ -z "$_have_uv" ]; then
    echo "gate requires uv ${UV_GATE_VERSION}, found none on PATH" >&2
    echo "install it from https://docs.astral.sh/uv/ and retry" >&2
    exit 127
fi
if [ "$_have_uv" != "$UV_GATE_VERSION" ]; then
    echo "gate requires uv ${UV_GATE_VERSION}, found ${_have_uv} — run \`uv self update --version ${UV_GATE_VERSION}\` or use the pinned toolchain (e.g. \`uv tool run --from uv==${UV_GATE_VERSION} uv run ...\`)" >&2
    echo "the supported range is declared by required-version in pyproject.toml; this gate tests ${UV_GATE_VERSION}" >&2
    exit 2
fi

exec uv run --locked --no-sync python scripts/gate.py "$@"
