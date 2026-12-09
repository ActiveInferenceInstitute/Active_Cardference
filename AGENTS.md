# Active_Cardference — agent guidance

Repository-level operating contract for the `gnn_cards` framework. Read
[`docs/design/handoff-v0.1.md`](docs/design/handoff-v0.1.md) first; it is the
authoritative developer handoff. This file is the short, normative summary for
agents working in this repository.

## Naming

- Repository: `Active_Cardference`
- Distribution: `gnn-cards`
- Import package: `gnn_cards`

The repository is the project home; `gnn-cards` is the installable
distribution; `gnn_cards` is the Python import path. The handoff's §17 tree
starts at the package root (`gnn_cards/`); this repository uses `src/gnn_cards/`
and keeps repository-level `docs/`, `specs/`, `scripts/`, and `tests/` outside
the package. See [`docs/architecture.md`](docs/architecture.md).

## Module registry

| Path | Responsibility | Owner area |
|---|---|---|
| `src/gnn_cards/core/` | L0–L2: RNG service, deck algebra, zones, operations, visibility, event log | core engine |
| `src/gnn_cards/engine/` | L3: phase machine, legal actions, scoring, thin orchestrator | games/validation |
| `src/gnn_cards/games/` | L3: game rule modules and hooks | games/validation |
| `src/gnn_cards/decks/` | Deck schemas and composition recipes | core engine |
| `src/gnn_cards/eval/` | Hand evaluators, exact blackjack/baccarat analyzers, equity | games/validation |
| `src/gnn_cards/validation/` | Golden-result suite and statistical acceptance tests | games/validation |
| `src/gnn_cards/agents/` | L4: strategy zoo and adapters | agents/benchmark |
| `src/gnn_cards/bench/` | L6: match harness, CRN, duplicate, budgets, statistics | agents/benchmark |
| `src/gnn_cards/parallel/` | CPU process pools, Numba kernels, optional Ray backend | agents/benchmark |
| `src/gnn_cards/aif/` | L5: GNN binding, derived A/B, renderers | GNN/AIF |
| `src/gnn_cards/gnn/` | GNN agent loading and runtime adapters | GNN/AIF |
| `src/gnn_cards/dashboard/` | Loopback play table and Model Lab: sessions, evidence views, model inspection, `web/` assets | dashboard |
| `src/gnn_cards/api.py` | Agent protocol, shared value objects, game-spec protocol (L4 boundary) | core engine |
| `src/gnn_cards/catalog.py` | Deck and game inventory derived from the packaged declarations | core engine |
| `src/gnn_cards/spec.py` | Upstream GNN parser adapter and local conformance reader | core engine |
| `specs/` | GNN pin and GNN agent specifications | core engine |
| `scripts/` | GNN conformance validator and parser probe | core engine |
| `manuscript/` | Manuscript source, render configuration, fail-closed producer lock | manuscript/publication |
| `docs/manuscript/` | Manuscript pipeline documentation (sequence, constraints, receipts) | manuscript/publication |
| `scripts/manuscript/` | Locked-producer render driver | manuscript/publication |

Every module directory has its own `AGENTS.md` with local rules and API notes.
Read the nearest one before changing code. The `docs` arm fails when a package
directory under `src/gnn_cards/` has no guide, when a guide omits one of its
modules, or when this table omits a package or top-level module.

## Non-negotiable design rules

1. **Pure functional core.** State transitions are
   `state' = f(state, op, rng)`. Operations return a new state and a list of
   events; never mutate the input state.
2. **Information sets first.** Every zone has explicit visibility. Agents only
   receive projections computed from visibility masks. Hidden-state leaks are a
   correctness bug, not a performance trade-off.
3. **Data over code.** Decks, game rules, and agent models are files. Do not put
   game-specific knowledge in the engine core. Games are thin rule modules
   composed from the primitive operations.
4. **GNN is canonical.** Active inference agents are declared in GNN documents
   and rendered/validated from them. Do not specify an agent only in Python.
   The packaged play documents are Cardference files verified against their
   SHA-256 manifest, then parsed by the upstream GNN package. The conformance
   pin also identifies the source revision and parser file digests.
5. **Event sourcing.** Every episode is a replayable event log. Replay must
   reconstruct the same state without hidden randomness.
6. **Unbiased randomness.** Uniform shuffles use rejection or Lemire bounded
   integers, never modulo bias. Use the SeedSequence tree and 128-bit+ entropy.
   Deck streams and agent streams are separate children.
7. **Golden results first.** The engine must pass the classical validation suite
   before any benchmark is trusted. Every number in docs or tests comes from
   executed code with the command recorded. "Not run" is a valid status; never
   hand-author a result.
8. **Fair benchmarking.** Compared agents face identical deck orders (eager
   shuffle), duplicate deals with seat rotation, declared compute budgets, and
   information parity. Lazy dealing is allowed for validation/throughput, not
   for benchmark comparisons.
9. **No secrets, no security prose.** Security is shown through artifacts
   (hashes, lockfiles, reproducible runs), not banners. Never commit credentials.
10. **Preserve user work.** Never `git reset --hard`, `git clean`,
    `git checkout -- <file>`, or delete untracked files. Repository writes use
    topic branch → PR → merge commit; never squash, rebase, or force-push.

## GNN integration

[`specs/gnn-pin.json`](specs/gnn-pin.json) pins the upstream parser and its
conformance tools.

- repository: `ActiveInferenceInstitute/Generalized_Notation_Notation`
- tag: `v6.0.0`
- commit: `574a43ed25670d52e1e6c0a8418ab25cb2f47041`
- parser file digests are recorded in the pin

The pinned revision's `gnn.importers` owns the pin schema. The `gnn` arm
runs the reader in the environment it materializes
(`python -m gnn.importers check --repo . --require-pointer --workflow
.github/workflows/ci.yml --job test`).

Set `gnn_path` to a path in the upstream repository to inspect the parser source
at the pinned commit.

```bash
gnn_path=README.md
git -C ../Generalized_Notation_Notation show "574a43ed25670d52e1e6c0a8418ab25cb2f47041:$gnn_path"
```

Read a historical Cardference model from its Cardference commit. Ordinary
play reads the installed model bytes through `read_play_document(game)`,
which checks the digest before the upstream parser processes the document.
The local reader is available for the independent comparison in conformance.

Validate the committed GNN specification:

```bash
./run.sh gnn
# or the validator directly, in runtime or checkout mode:
uv run python scripts/validate_gnn_spec.py --gnn-runtime /path/to/pinned/venv/bin/python --json
GNN_ROOT=/path/to/pinned/checkout GNN_PYTHON=/path/to/its/venv/bin/python \
  uv run python scripts/validate_gnn_spec.py --json
```

Exit codes: `0` pass, `1` conformance failure, `2` pinned runtime/checkout
unavailable. Exit `2` is **not** a pass. Never convert a missing runtime into a
silent success. The CI job, key `test`, display name
`gnn conformance (pinned)`, runs `./run.sh gnn` and expects `0` for all
fourteen committed documents.

## Commands

```bash
uv sync --locked --extra dev --extra aif
./run.sh lint
./run.sh types
./run.sh test
./run.sh test-full
./run.sh docs
./run.sh gnn
./run.sh package
```

[`run.sh`](run.sh) is the only gate entry point; each arm is defined once in
[`scripts/gate.py`](scripts/gate.py) and CI calls the same arms. `./run.sh all`
runs the change-set gate, and `./run.sh measure` regenerates
[`docs/gate-metrics.md`](docs/gate-metrics.md): the measured wall time, result,
and junit totals of every arm on this host. See
[`docs/RUN_GUIDE.md`](docs/RUN_GUIDE.md).

`manuscript`, `metrics` and `package` are release arms, not part of `all`. A
dependency bump (for example a Dependabot `uv.lock` change) moves a path in
`METRICS_SCOPE`, so `./run.sh metrics` reports the receipt stale until the next
`./run.sh measure`; that is expected between releases. The evidence for such a
merge is `./run.sh all`; re-measure once per release, not per bump.

`./run.sh package` builds the sdist and wheel, verifies artifact metadata,
and checks fresh installs of each. Use the Git checkout for repository gates
and manuscript reproduction. The sdist provides the installable package.

## Documentation and results

- Documentation index: [`docs/README.md`](docs/README.md)
- Architecture and spec-to-module mapping: [`docs/architecture.md`](docs/architecture.md)
- Test gates and conformance exit codes: [`docs/testing.md`](docs/testing.md)
- Milestone checklist: [`docs/roadmap.md`](docs/roadmap.md)
- Open owner backlog: [`TODO.md`](TODO.md)
- Authoritative handoff: [`docs/design/handoff-v0.1.md`](docs/design/handoff-v0.1.md)
- Generated validation receipts: `docs/_build/gnn/validation-receipt.json`
  (gitignored)
- Manuscript pipeline: [`docs/manuscript/rendering_pipeline.md`](docs/manuscript/rendering_pipeline.md);
  render with `uv run python scripts/manuscript/render.py --template-root <locked checkout>`.
  The committed `output/reports/rendered_provenance.json` binds the rendered
  surfaces to their source fingerprints.

Do not edit generated receipts by hand. Do not add results to documentation
without the command that produced them, and quote suite totals with the
environment and the commit they were measured on (the model is the Status
table in [`docs/roadmap.md`](docs/roadmap.md#status)); a count without its
environment is an anecdote.

## Merge gate

Merges are gated by this repository's local checks, run on the exact commit
being merged. GitHub Actions workflows run only when started by hand
(`workflow_dispatch`) and are never a merge requirement. Re-enabling an
automatic trigger is a deliberate, per-workflow decision.
