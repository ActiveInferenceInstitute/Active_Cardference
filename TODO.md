# TODO — Active_Cardference

Owner-facing backlog for the `gnn_cards` framework. Grouped by kind; items below
are verified against the current tree. Design rules and the module registry live
in [`AGENTS.md`](AGENTS.md).

## Documentation gaps

- [x] ✓ **Testing page.** Added [`docs/testing.md`](docs/testing.md) (pass 3):
  gates, markers, GNN conformance exit codes, and evidence rules; linked from
  [`docs/README.md`](docs/README.md).
- [x] ✓ **Tests folder guide.** Added [`tests/README.md`](tests/README.md) with
  the area map, markers, and related gates.
- [ ] **No top-level `docs/` duplication.** Documentation stays in
  [`docs/`](docs/README.md); `output/` is generated and intentionally has no
  folder guide. Do not add a second docs tree.
- [ ] **Recover the original learning-study blocks.** The preserved receipt
  records the ordered raw-block digest. Recovering the blocks would let the
  GNN/AIF lane verify that run's derived summaries at its source revision.
  [Original learning-study receipt](output/benchmarks/learning-study-original/gnn_learning_study.json).

## Environment prerequisites

- [ ] **Verify the supported install range when the GNN pin changes.**
  Cardference 0.2.0 supports Python 3.12–3.14 and requires NumPy 2.1 or newer.
  `./run.sh package` exercises the wheel and source distribution for each minor.
- [ ] **Run GNN conformance with the locked parser.** `./run.sh gnn` uses the
  installed GNN wheel. Set `GNN_RUNTIME_PYTHON` to exercise another installation
  or `GNN_ROOT` and `GNN_PYTHON` to check an archive of the pinned commit.
  [Run guide](docs/RUN_GUIDE.md)

## Known defects

- [ ] None verified in this documentation pass. Lint/type/test failures are
  reported by the declared gates (`./run.sh lint`, `./run.sh types`,
  `./run.sh test`, `./run.sh test-full`), not tracked here as a standing list.

## Owner decisions

- [ ] **CI matrix stays one leg.** The manual-only workflow (job key `test`,
  display name `gnn conformance (pinned)`) runs Python 3.12 only (the declared
  floor and the pinned GNN runtime); merges are gated by the local arms (see
  the merge gate in [`AGENTS.md`](AGENTS.md)). Add a leg only if a
  compatibility need justifies it. The workflow calls `./run.sh` arms;
  `docs/gate-metrics.md` records what each arm cost on the host it ran on.
- [ ] **Hosted CI is not currently an evidence source.** Hosted GitHub Actions
  is currently unavailable for the Institute organisation (an account billing
  lock): runs fail before their first step, for example the 2026-11-11 dispatch
  on `agent/review-improvements-20261110` is `startup_failure` (run
  `42937004251`), and the last success is 2026-11-05 (run `41952401303`). The
  workflows are kept; until hosted runs work again, the evidence for a merge is
  a local `./run.sh all`. Re-check with one manual dispatch once the
  organisation's Actions access is restored. Owner: Institute organisation
  administrators.
- [ ] **Heavy profiles are opt-in locally.** Full golden validation, benchmarks,
  and coverage profiles are not run on every PR; run them once per change set.

## Done

- [x] ✓ **Publication / DOI step.** Preprint v1 is published on Zenodo,
  [doi:10.5281/zenodo.24837982](https://doi.org/10.5281/zenodo.24837982)
  (2026-12-03), and linked from the [README](README.md#manuscript).

- [x] ✓ **Verify and package the learning study.** The run at `cee4b482`
  supplies the packaged receipt used by the manuscript and dashboard. The
  archive retains all 15 shard pairs and the merged raw blocks, so the
  manuscript builder can regenerate the receipt and its derived summaries.
  [Archived learning study](output/benchmarks/learning-study-cee4b482/README.md).
- [x] ✓ **Pin GNN conformance.** PR #73 introduced the digest-verified `gnn`
  gate at GNN v5.1.0. The current release and parser hashes are recorded in
  [`specs/gnn-pin.json`](specs/gnn-pin.json).
- [x] ✓ **pymdp floor.** The `aif` extra requires `inferactively-pymdp>=1.0.5`
  in `pyproject.toml`, and `uv.lock` pins 1.0.5 — merge `1f9746b` (PR #74).
