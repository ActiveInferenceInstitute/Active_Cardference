# Run guide — the repository gate

[`../run.sh`](../run.sh) is the only gate entry point. Each arm is defined once,
in [`../scripts/gate.py`](../scripts/gate.py), and CI runs the same arms — there
is no second copy of a command to keep in sync.

```bash
./run.sh lint        # ruff check over the whole tree
./run.sh types       # mypy (strict) over src/gnn_cards
./run.sh test        # fast suite; the default arm
./run.sh test-full   # every test, including slow/golden
./run.sh docs        # relative links, documentation index, metrics receipt
./run.sh gnn         # pinned GNN parser: runtime tests + per-document conformance
./run.sh package     # build sdist/wheel and verify fresh installs
./run.sh manuscript  # committed render binding still describes this tree
./run.sh metrics     # committed gate metrics still describe this tree
./run.sh all         # lint, types, docs, test, gnn; stops at the first failure
./run.sh measure     # time every measured arm and rewrite docs/gate-metrics.md
```

`./run.sh --list` prints the arm names.

## Install once

```bash
uv sync --locked --extra dev --python 3.14
```

Arms call `uv run --locked --no-sync`, so they never re-resolve the
environment, and a missing tool is a failure rather than a silent skip. The
upstream GNN package is a base dependency. For mandatory NumPy and pymdp
renderer equivalence tests, install the `aif` extra and run the fast gate
with the explicit requirement enabled.

```bash
uv sync --locked --extra dev --extra aif --python 3.14
GATE_REQUIRE_PYMDP=1 ./run.sh test
```

## Arms

| Arm | Command it runs | What a green result proves |
| --- | --- | --- |
| `lint` | `uv run --locked --no-sync ruff check .` | The configured ruff rule set is clean. |
| `types` | `uv run --locked --no-sync mypy` | `src/gnn_cards` passes strict mypy. |
| `test` | `uv run --locked --no-sync pytest -m "not slow and not gnn_runtime"` plus a junit check | The fast suite passes. With `GATE_REQUIRE_PYMDP=1`, the selected analytical and play-profile equivalence tests must run. |
| `test-full` | `uv run --locked --no-sync pytest` | The full suite runs the slow and golden tests and verifies GNN conformance through the same runtime selection as the `gnn` arm. |
| `docs` | `scripts/check_docs_links.py`, then the metrics receipt check | Every relative link and anchor in a tracked markdown file resolves, every long-lived doc is in [`documentation-index.md`](documentation-index.md), every package directory under `src/gnn_cards/` has an `AGENTS.md` naming each of its modules, the root [`AGENTS.md`](../AGENTS.md) registry names every package and top-level module, and [`gate-metrics.md`](gate-metrics.md) has a row for every measured arm. |
| `gnn` | `python -m gnn.importers check --repo . --require-pointer --workflow .github/workflows/ci.yml --job test --typecheck` in the pinned environment, then `pytest -m "gnn_runtime and not slow"` with skips rejected, then `scripts/validate_gnn_spec.py` for each committed document | The pinned parser accepts the pin, pointer, and registered GNN documents. The runtime tests also bind upstream-parsed play-model values, verify the numerical arrays against ordinary play, and exercise inference. |
| `package` | [`scripts/check_release_package.py`](../scripts/check_release_package.py) | Fresh wheel and sdist installs verify ordinary play, shipped models, dashboard endpoints, receipt commands, the NumPy floor, optional pymdp selection, and consumer typing. |
| `manuscript` | `scripts/manuscript/render.py --require-current` | The committed render binding names a reachable source commit, a clean source tree outside `output/`, and artifact digests that still match. Release check: run after rendering; not part of `all`. |
| `metrics` | the receipt row check, then `git diff --name-only <recorded commit>` over `src`, `tests`, `scripts`, `specs`, `pyproject.toml`, `uv.lock`, and `run.sh`, excluding Markdown | [`gate-metrics.md`](gate-metrics.md) names a clean commit this checkout can read, and no measured path has moved since. Exit `1` is a stale receipt (run `./run.sh measure`); a receipt that records a failing arm is refused the same way; exit `2` means the recorded commit is unreadable here, which is unknown and never a pass. Release check: not part of `all`. |

`test` and `test-full` write junit XML under `.cache/gate/` (git-ignored); the
junit check reads those files, so it can distinguish "passed" from "skipped"
without a second pytest session.

## Verify a built package

Run `./run.sh package` in the Git checkout after syncing the locked developer
environment. The check builds a wheel from the sdist and checks both artifacts
with Twine. It installs both artifacts directly on CPython 3.12, 3.13, and 3.14
in fresh virtual environments and checks the NumPy floor and `aif` extra on 3.12.
The default installs launch `python -m gnn_cards.dashboard --port 0`, check
the page's stylesheets and scripts, and start a Kuhn table and play a move
through the loopback API. The source archive includes the software citation
metadata in `CITATION.cff` and `codemeta.json`.
The check also runs mypy as an installed-package consumer using `py.typed`.
It writes the wheel, sdist, checksums, and a machine-readable check receipt
under `.cache/package/`. Its installations can download Python interpreters
and runtime dependencies. `package` is a local release check outside `all`
and `measure`.

The default installations copy files out of uv's cache. To reuse those files
by hardlink while keeping each virtual environment separate, set
`CARDFERENCE_PACKAGE_LINK_MODE=hardlink` for `./run.sh package`. Put `TMPDIR`
and `UV_CACHE_DIR` on the same filesystem to share disk space. The package
check receipt records the requested install mode.

Install either built artifact with `python -m pip install PATH` from an
activated virtual environment. Start the dashboard from any directory with
`python -m gnn_cards.dashboard` and open the printed loopback URL. Pass
`--port 0` to pick an available port. Use the Git checkout for repository gates,
source-addressed benchmark reproduction, and manuscript rendering.

## Pinned GNN parser

The `gnn` arm reads [`../specs/gnn-pin.json`](../specs/gnn-pin.json)
(schema `gnn-importer-pin/v1`): repository
`ActiveInferenceInstitute/Generalized_Notation_Notation`, tag `v6.0.0`, commit
`574a43ed25670d52e1e6c0a8418ab25cb2f47041`, with the five parser-file SHA-256
digests the validator re-checks against the installed package.

The arm invokes the pinned reader with `python -m gnn.importers check --repo .
--require-pointer --workflow .github/workflows/ci.yml --job test --typecheck`.
This checks the pin's shape and revision, the pointer, every committed
specification, and the type-checker's dimension resolution.
The validator passes the upstream parser's values into Cardference's binding
and compares the resulting tensors and inference traces with the local
diagnostic reader. The runtime tests verify the per-document receipts.
The ordinary wheel parses with the required upstream package and uses the
same NumPy play renderer.

Runtime resolution:

1. The locked environment's interpreter is the default. It already has the
   pinned GNN distribution from `uv sync`.
2. `GNN_RUNTIME_PYTHON` selects another interpreter with the pinned version
   installed.
3. `GNN_ROOT` selects a checkout holding the upstream pin. The validator
   archives the pinned commit and verifies its file digests. Set `GNN_PYTHON`
   to use a different interpreter in this mode.

Per-document receipts land in `docs/_build/gnn/` (git-ignored). What the job
parses, and what it does not, is stated in [`../.github/GNN.md`](../.github/GNN.md).

## Local checks and the optional workflow

Use the [local merge gate](../AGENTS.md#merge-gate) to qualify a change. The
[manually dispatched workflow](../.github/workflows/ci.yml) calls those same
arms on its declared Linux and Python environment. Use the [local test
recipe](#install-once) for a required pymdp comparison. The package,
manuscript, and metrics checks qualify their respective release artifacts.

## Measured numbers

[`gate-metrics.md`](gate-metrics.md) is generated by `./run.sh measure`: one run
of every routine arm on this host (`lint`, `types`, `docs`, `test`, `gnn`,
`test-full`), with wall time, pass/fail, and junit totals. Run the `package` and
`manuscript` release checks separately. Run the latter after rendering. The
file records the environment and commit it was
measured on. Do not copy those numbers into prose by hand; regenerate the file.

Measure a committed tree: a receipt taken on a modified tree records
`<commit>+dirty`, which `./run.sh metrics` refuses. Committing the receipt
itself, documentation, or rendered output afterwards does not make it stale,
because none of those paths decide what the measured arms run.

## Adding or changing an arm

Add the function and one `ARMS` / `ARMS_DISPATCH` entry in
[`../scripts/gate.py`](../scripts/gate.py). If CI should run it, add the
`./run.sh <arm>` step to the workflow; never inline the underlying command in
the workflow. `./run.sh docs` then requires a measured row for the new arm,
which `./run.sh measure` writes.
