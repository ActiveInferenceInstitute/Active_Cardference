# Documentation index

Flat index of the long-lived documentation in this repository. The hub is
[`README.md`](README.md); this page is the complete list, and
`./run.sh docs` fails when a file under `docs/` or a root-level guide is
missing from it.

The named producer owns each file marked **generated**, including its
recorded measurements.

## Entry points

- [`README.md`](../README.md) — project overview, install, and commands.
- [`AGENTS.md`](../AGENTS.md) — repository operating contract and module registry.
- [`CONTRIBUTING.md`](../CONTRIBUTING.md) — branch, gate, and review rules.
- [`TODO.md`](../TODO.md) — owner-facing backlog.
- [`../.github/GNN.md`](../.github/GNN.md) — what the conformance job parses.
- [`../manuscript/AGENTS.md`](manuscript/AGENTS.md) — manuscript editing rules.
- [`../tests/README.md`](../tests/README.md) — test areas, markers, and related gates.

## Gates and evidence

- [`RUN_GUIDE.md`](RUN_GUIDE.md) — the `./run.sh` arms, what CI runs, and how to
  reproduce a failing arm locally.
- [`gate-metrics.md`](gate-metrics.md) — **generated** by `./run.sh measure`:
  wall time, result, and JUnit totals for the measured arms.
- [`testing.md`](testing.md) — gate table, pytest markers, GNN conformance exit
  codes, and evidence rules.
- [`roadmap.md`](roadmap.md) — milestone status; each checked item names the
  command that proves it.

## Architecture and play

- [`architecture.md`](architecture.md) — engine, deck, and policy interfaces;
  card-identity convention.
- [GNN integration](architecture.md#gnn-integration-spine) — ordinary play,
  pinned upstream parsing, model binding, and inference checks.
- [`dashboard.md`](dashboard.md) — browser play, executable models, evidence views.
- [`design/README.md`](design/README.md) — design notes and terminology.
- [`design/handoff-v0.1.md`](design/handoff-v0.1.md) — authoritative developer
  handoff.

## Benchmarks

- [`benchmarks/README.md`](benchmarks/README.md) — study overview.
- [`benchmarks/protocol.md`](benchmarks/protocol.md) — matched-deal protocol.
- [`benchmarks/results.md`](benchmarks/results.md) — result tables.
- [`benchmarks/interpretation.md`](benchmarks/interpretation.md) — how to read
  the estimates.
- [`benchmarks/learning.md`](benchmarks/learning.md) — likelihood and transition learning study.
- [`benchmarks/robustness.md`](benchmarks/robustness.md) — training-seed robustness.
- [`benchmarks/reproduction.md`](benchmarks/reproduction.md) — commands that
  regenerate the evidence.
- [`tournaments.md`](tournaments.md) — smaller matched tournaments.

## Active Inference Skills

- [Bundle guide](skills/README.md)
- [Bundle maintenance](skills/AGENTS.md)
- [aii-audit-game-decisions](skills/aii-audit-game-decisions/SKILL.md)
  - [Cardference replay](skills/aii-audit-game-decisions/references/cardference.md)
  - [Chessference decision](skills/aii-audit-game-decisions/references/chessference.md)
- [aii-discrete-perception](skills/aii-discrete-perception/SKILL.md)
  - [shaded disc](skills/aii-discrete-perception/references/shaded-disc.md)
- [aii-reproduce-artifact](skills/aii-reproduce-artifact/SKILL.md)
  - [Computeference artifact](skills/aii-reproduce-artifact/references/computeference.md)
  - [FEP Evolution artifact](skills/aii-reproduce-artifact/references/fep-evolution.md)
  - [Active Inference Power artifact](skills/aii-reproduce-artifact/references/power.md)
  - [Reproduction steps](skills/aii-reproduce-artifact/references/step-by-step.md)
- [aii-trace-research-claim](skills/aii-trace-research-claim/SKILL.md)
  - [upstream receipts](skills/aii-trace-research-claim/references/upstream-receipts.md)

## Manuscript and publication

- [`manuscript/README.md`](manuscript/README.md) — PDF, offline reader, and evidence links.
- [Manuscript figure catalogue](manuscript/guides/figure_catalogue.md) — full-size figures and their evidence.
- [`manuscript/guides/rendering_pipeline.md`](manuscript/guides/rendering_pipeline.md) — locked
  producer, hydration bindings, two-pass sequence, and render receipt contract.
- [`publication.md`](publication.md) — release scope, article and software metadata, and final review.
- [`licensing.md`](licensing.md) — project, runtime, and bundled reader terms.

Paper sources in reading order.

- [Abstract](manuscript/00_abstract.md)
- [Seat observations](manuscript/front_engine.md) and [policy scoring](manuscript/front_inference.md)
- [Matched payoffs](manuscript/front_focal.md) and [head-to-head scores](manuscript/front_matchup.md)
- [Introduction](manuscript/01_introduction.md)
- [Validation snapshot](manuscript/02_validation_snapshot.md)
- [Game model](manuscript/03_game_model.md)
- [Engine](manuscript/04_engine.md)
- [Active inference](manuscript/05_active_inference.md)
- [GNN binding](manuscript/06_gnn_binding.md)
- [Benchmark methods](manuscript/07_benchmark_methods.md)
- [Results](manuscript/08_results.md)
- [Discussion](manuscript/09_discussion.md)
- [Reproducibility](manuscript/10_reproducibility.md)
- [Conclusion](manuscript/11_conclusion.md)
- [GNN supplement](manuscript/12_gnn_supplement.md)
- [References](manuscript/99_references.md)
- [LaTeX preamble](manuscript/preamble.md)

## This index

- [`documentation-index.md`](documentation-index.md) — this file.
- [`README.md`](README.md) — documentation hub and topic routing.
