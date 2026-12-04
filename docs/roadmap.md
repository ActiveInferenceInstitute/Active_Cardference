# Roadmap

Milestones and priority order follow the handoff's §15. Checkboxes are updated
only when the work is merged and its evidence is recorded. A checked item must
name the command or test that proves it; "not run" stays unchecked.

## Reading the evidence lines

A count is a property of an environment and a commit, not of the suite: the
same command reads differently with and without the pinned GNN environment, and
totals move whenever another lane lands tests. Each count below therefore
carries the command that produced it, and this file records the commit it was
re-measured at.

- M0 change sets, with their merge commits: PR #4 `fb5f043` (L0 RNG and L1 deck
  algebra), PR #6 `67f5e0b` (L2 zones/ops/log, lazy dealing), PR #8 `d3be39d`
  (the nine committed decks), PR #17 `f892605` (deck views), PR #22 `c1c961d`
  (deck-pin tripwire), PR #27 `e2aa554` (sparse instance ids, RNG/shuffle
  validation receipt).
- Every M0 count below was re-measured at `e2aa554` on 2026-11-02; none had
  drifted.
- The core-lane count (238) describes `e2aa554` through `66410a8`: no file
  under `tests/core/` or `src/gnn_cards/core/` changed between them
  (`git log --oneline e2aa554..66410a8 -- tests/core src/gnn_cards/core` is
  empty). Those paths have changed since, so the count is not a statement
  about a later tree.
- Environment: `uv sync --locked --extra dev` (Python 3.14.9 on the lane
  machine, numpy 2.5.4 from `uv.lock`); CI runs Python 3.12. The repository
  gate additionally reads 7 test items differently with a pinned GNN checkout
  and runtime (see the Status table).
- Commands are written in the form a fresh checkout can repeat:
  `uv run --extra dev pytest ...` after the sync above; the lane ran the same
  tests through its synced venv. A checkout that skips `--extra dev` has no
  pytest, ruff, or mypy to run.

## Priority order

The catalog priority in §15.1 is preserved within each milestone:

- **P0**: War, Kuhn, Leduc, Blackjack
- **P1**: Baccarat, Limit/No-limit Hold'em, Five-card draw, Crazy Eights/UNO
- **P2**: Hearts, Spades, Gin Rummy, Hanabi, Klondike
- **P3**: Skat, Euchre, Bridge card play, Cribbage, Tarot, Dou Dizhu

## M0 — Core engine (weeks 1–2)

- [x] L0 RNG service: SeedSequence tree, PCG64DXSM/Philox, CRN registry,
      unbiased bounded integers (`core/rng.py`) — evidence:
      `uv run --extra dev pytest tests/core/test_rng.py -q` → 13 passed
      (uniformity for n ∈ {2, 3, 6, 52}, key-addressed streams, CRN
      reproducibility/separation, `fresh()` ≥ 128 bits, MT19937 rejection,
      csm mixing).
- [x] L1 deck algebra: attribute schemas, composition operators, encodings with
      bijective round-trip tests (`core/deck.py`, `core/encodings.py`, `decks/`)
      — evidence: `uv run --extra dev pytest tests/core/test_deck.py
      tests/core/test_deck_loader.py tests/core/test_encodings.py -q` → 57
      passed (13 + 36 + 8, including hypothesis round-trips, the nine committed
      decks, and the id decode helpers `type_attributes` / `card_attributes` /
      `attribute_index`).
- [x] Per-game deck views for the games layer (`decks/views.py`): blackjack
      values with dual-valued aces, baccarat values/totals/naturals, poker rank
      order (ace high and ace low), cribbage values and run order, suit colors,
      and the generic `rank_values` — evidence: `uv run --extra dev pytest
      tests/core/test_views.py -q` → 13 passed (id-indexed arrays, shoe indexing
      through `type_of`, subset decks mapping, non-classical labels raising
      `DeckViewError`, read-only results).
- [x] Tripwire pins for every committed deck (`tests/core/test_deck_pins.py`):
      type and instance counts, copies per type, landmark card ids (jokers, the
      Fool, the UNO wilds), one declared-attribute distribution per deck, the
      view outputs that apply, and the views that must raise `DeckViewError` —
      evidence: `uv run --extra dev pytest tests/core/test_deck_pins.py -q`
      → 28 passed (9 decks × 3 pinned checks plus a completeness test that
      fails when a deck
      file appears without a pin). A deliberately wrong pin was injected during
      review and the module failed as intended, so the table is a tripwire
      rather than prose.
- [x] L2 zones, operations, visibility, event log as pure transitions
      (`core/zones.py`, `core/ops.py`, `core/visibility.py`, `core/log.py`) —
      evidence: `uv run --extra dev pytest tests/core/test_zones.py
      tests/core/test_visibility.py tests/core/test_ops.py tests/core/test_log.py
      -q` → 49 passed (14 + 12 + 14 + 9: state invariants, per-seat and public
      projections, every primitive op, JSON round trip and replay equality).
- [x] French52 and custom decks (joker54, piquet32, euchre24, tarot78, uno108,
      hanabi50, kuhn3, leduc6) — all nine committed decks load
      (`uv run --extra dev pytest tests/core/test_deck_loader.py -q` → 36
      passed): joker54
      (54 types, ids 0..51 equal to french52 plus the jokers at 52/53), tarot78
      (78 types: 56 suited cards suit-major, then 22 trumps at 56..77), uno108
      (54 types, 108 cards: 25 per color plus 4 of each wild), and the six
      earlier decks. Deck files compose inline (`product(attr, ...)` resolves
      against the file's `attributes`) and filter with a boolean predicate
      (`and`, `or`, parentheses, set membership, `=`, `!=`).
- [x] Sparse instance ids for multi-copy decks: `is_instance(instance_id)` is
      the validity predicate (`n_instance_ids = n_types * max_copies`, so
      uno108 reaches id 215 for 108 cards and hanabi50 id 70 for 50), and
      `type_of` / the L2 validators reject ids that name no card — evidence:
      `uv run --extra dev pytest tests/core/test_instance_ids.py -q` → 24
      passed (id ranges and round trips per deck, invalid-id rejection at the
      boundaries, state
      and ops agreeing with `is_instance`).
- [x] Uniform Fisher–Yates with rejection/Lemire; GSR, overhand, CSM models —
      evidence: `uv run --extra dev pytest tests/core/test_rng.py
      tests/core/test_ops.py -q` → 27 passed. `shuffle` dispatches `uniform` |
      `riffle_gsr[:k]` | `overhand[:k]` | `csm[:k]` | `none`; csm is a modelled
      continuous shuffler whose exact one-round transition matrix is asserted
      (four cards, 24 permutations; total variation 0.17578125 after one round,
      0.00041814... after four) with a 48,000-sample uniformity check
      (seed 23, χ² df = 23).
- [x] Lazy dealing mode with statistical equivalence test — evidence:
      `uv run --extra dev pytest tests/core/test_lazy_dealing.py -q` → 7
      passed (ordered pairs uniform over 24,000 draws, seed 3; first-draw
      marginals compared
      with eager Fisher–Yates over two 20,000-sample runs, seed 13; exact
      hypergeometric type law over 30,000 draws, seed 7).
- [x] §11.7 shuffle tests: permutation uniformity, 52-card position
      uniformity, GSR total-variation curve — evidence:
      `uv run --extra dev pytest tests/core/test_rng.py
      tests/core/test_shuffle_golden.py -q` → 19 passed. Fisher–Yates over the
      120 permutations of 5 cards (24,000 samples, seed 7); bounded-range
      uniformity for n ∈ {2, 3, 6, 52}
      (20k–104k samples, seeds 20261102 + n); a per-card position-marginal χ²
      after 1,000 52-card shuffles (seed 20261102, df = 51); the one-pass GSR
      model over all 24 four-card permutations (48,000 samples, seed 19) with
      unreachable outcomes asserted at zero; and the exact n = 4
      total-variation curve from a full 24-permutation transition matrix.
- [x] §11.10 RNG sanity: derangement ≈ 1/e, first-ace distribution,
      same-card matching — evidence: `uv run --extra dev pytest
      tests/core/test_shuffle_golden.py -q` → 6 passed (derangement ≈ 1/e with
      60,000 samples at n = 10, seed 20261102; exact first-ace law over 30,000
      samples, seed 11, χ² df = 48; same-card matching mean and variance over
      20,000 paired shuffles, seed 5).
- [x] §11.7/§11.10 generalised from french52 to all nine committed decks as a
      citable record (`core/rng_validation.py`,
      `validation/golden/rng_validation.json`): per-deck worst-position Pearson
      statistic against a Wilson–Hilferty threshold (`df = n_types - 1`, `z = 5`,
      Sidak-corrected for up to 108 positions), a null calibration on
      independent trials, and the three CRN stream properties — evidence:
      `PYTHONPATH=src .venv/bin/python -m gnn_cards.core.rng_validation
      --seed 20261102 --samples 600 --null-trials 12` → 9 decks, worst ratio
      0.74486 (tarot78: 116.3 of 156.136828), null exceedances 0, max
      calibration ratio 0.78982, digest
      `sha256:dd0c0790d842e30e…`; `--check` matches. Tripwire:
      `uv run --extra dev pytest tests/core/test_rng_validation.py -q` → 41
      passed (32 default plus 9 slow at 6,000 samples), including two
      deliberately
      broken shuffles that must exceed the threshold and the CRN properties.
- [x] Property tests: card conservation, no duplicate instances, replay
      equality — evidence: `uv run --extra dev pytest tests/core/test_ops.py
      tests/core/test_log.py -q` → 23 passed (hypothesis op sequences conserve
      the placement and never mutate their input; replay reconstructs the exact
      state from the log, with and without the initial snapshot). Legal-action
      non-emptiness belongs to L3 and is not part of this item.

## M1 — Orchestration and first games (weeks 3–4)

The completed engine, game and classical-validation lanes are exercised by
`uv run pytest tests/engine tests/games tests/validation -q`.

- [x] L3 phase machine, legal actions, scoring, thin orchestrator
- [x] War (P0, throughput)
- [x] Kuhn (P0, imperfect information)
- [x] Leduc (P0, standard benchmark)
- [x] Blackjack (P0, classical results)
- [x] Baccarat (P1, exact validation)
- [x] Heads-up fixed-limit Five-card Draw (P1, one draw per seat)
- [x] §11.1 five-card hand frequencies (exact enumeration)
- [x] §11.4 blackjack dealer distributions, house edge, counting slope
- [x] §11.5 baccarat edges (8-deck)
- [x] §11.6 War length and non-termination
- [x] §11.9 Kuhn/Leduc equilibria (CFR convergence, exploitability)

## M2 — GNN binding and active inference agents (weeks 5–7)

- [x] GNN binding and renderer: numpy-native and pymdp — evidence:
      `uv run pytest tests/gnn_binding tests/aif -q`
- [x] AIF Kuhn, Leduc, Blackjack agents — evidence:
      `uv run pytest tests/gnn_binding/test_multi_game_documents.py tests/aif -q`
- [x] Derived A/B from deck combinatorics and rules — evidence:
      `uv run pytest tests/aif tests/gnn_binding -q`
- [x] §10.3–§10.4 sanity tests: beta → ∞ reproduces basic strategy; zero
      epistemic value in count-dependent blackjack; pragmatic-only EFE is a
      Bayes decision maker — evidence:
      `uv run pytest tests/aif/test_blackjack_sanity.py -q`
- [x] Cross-backend equivalence on the analytical Kuhn and Blackjack fixtures
      within 1e-6 float64 — evidence:
      `uv run pytest tests/aif/test_renderers.py::test_numpy_and_pymdp_renderers_agree
      tests/aif/test_renderers.py::test_numpy_and_pymdp_renderers_agree_over_a_sequence`.
      CI requires both tests to execute rather than skip.
- [ ] Complete the ablation ladder: pragmatic, full, learn-A, learn-B and
      sophisticated inference are implemented and tested in `tests/agents/`.
      Hierarchical inference and AIF+tree search remain incomplete.

## M3 — Benchmark harness and strategy zoo (weeks 8–10)

- [x] L6 harness: CRN, duplicate dealing, seat rotation, compute budgets,
      statistics, reports — evidence: `uv run pytest tests/bench -q`
- [ ] Complete the strategy zoo: trivial, expert-rule, equilibrium, neural and
      active-inference baselines are present; PIMC, ISMCTS and an optional LLM
      remain unfinished. Lifecycle and mask behavior is covered by
      `uv run pytest tests/agents -q`.
- [ ] OpenSpiel/PettingZoo/RLCard adapters
- [x] Leak-canary tests and information-parity assertions — evidence:
      `uv run pytest tests/core/test_visibility.py tests/games/test_observation_contracts.py -q`
- [x] Pre-registered match configs and CI reporting — evidence:
      `uv run pytest tests/bench/test_published.py tests/bench/test_blackjack_end_to_end.py -q`

## M4 — Parallel throughput and Hold'em (weeks 11–14)

- [x] Parallel tiers T2–T3: process pools, vectorized NumPy/Numba kernels —
      evidence: `uv run pytest tests/bench/test_parallel_tiers.py -q`
- [ ] Throughput report: ≥10^6 hands/min for War and Blackjack basic strategy on
      a 32-core node; ≥10^4 decisions/s for small-state AIF agents (batched)
- [ ] Limit Hold'em with a fully cross-checked abstraction. The
      [heads-up fixed-limit game](../src/gnn_cards/games/holdem/README.md)
      and its shipped seat-relative play model are implemented. An independent
      trajectory cross-check remains open.
- [x] §11.2 seven-card frequencies and 169 strategic classes — evidence:
      `uv run pytest tests/validation/test_poker_counts.py -q`
- [x] §11.3 Hold'em preflop equities (exact enumeration, cross-checked) —
      evidence: `uv run pytest tests/validation/test_holdem_equity.py -q`

## M5 — Broader catalog and learning AIF (weeks 15+)

- [ ] Complete the broader catalog: Hanabi, Hearts, UNO/Crazy Eights and Klondike
      are playable with shipped play models and tests; Spades is not implemented.
      Skat, Euchre, Bridge card play, Cribbage, Tarot and Dou Dizhu remain P3.
- [x] Learning AIF: Dirichlet A/B learning — evidence:
      `uv run pytest tests/agents/test_aif_learning.py -q`
- [ ] Hierarchical AIF. Sophisticated inference is implemented and covered by
      `uv run pytest tests/agents/test_aif_sophisticated.py -q`; the
      session-level hierarchy remains intentionally unimplemented.
- [ ] Human-data fitting via ActiveInference.jl
- [ ] §11.8 Klondike solvability stretch validation

## Status

M0 is complete for the core engine: L0 (RNG service and the shuffle/RNG
validation record), L1 (deck algebra, encodings, all nine committed deck files,
and the per-game views the games layer consumes), and L2 (zones, operations,
visibility, event log, lazy dealing) are implemented with their tests.

Recorded gate measurements. Each row names its environment and the commit it
was measured on; the gate command is repeated below the table. Every row is
the history of the change set it was measured on. The current measurement of
every arm is the generated [`gate-metrics.md`](gate-metrics.md), and
`./run.sh metrics` fails when the measured paths have moved since the commit
that file records.

| Measurement | Environment | Commit | Result |
|---|---|---|---|
| repository fast gate | pinned GNN checkout + runtime | `66410a8` | 758 passed, 9 skipped, 16 deselected in 58.52 s |
| repository fast gate | no pinned GNN environment | `66410a8` | 751 passed, 16 skipped, 16 deselected in 56.88 s |
| repository fast gate | pinned GNN checkout + runtime | `e2aa554` | 578 passed, 9 skipped, 14 deselected |
| repository fast gate | no pinned GNN environment | `e2aa554` | 571 passed, 16 skipped, 14 deselected |
| core lane | either (core has no `gnn_runtime` tests) | `e2aa554` | 238 passed, including the 9 slow 6,000-sample tests |
| PR #27 change set (branch tree) | pinned GNN environment | base `2822ea8` + head `330bcb4` | 541 passed, 7 skipped, 14 deselected |
| PR #27 change set (branch tree) | no pinned GNN environment | base `2822ea8` + head `330bcb4` | 538 passed, 10 skipped, 14 deselected |
| CI `test (py3.12)` | ubuntu-latest, Python 3.12, no pinned runtime | head `330bcb4`, run `41545797311` | 538 passed, 10 skipped, 14 deselected in 48.59 s |
| CI `test (py3.12)` | ubuntu-latest, Python 3.12, no pinned runtime | head `890831e`, run `41567067364` | 673 passed, 16 skipped, 16 deselected in 77.45 s |
| static checks | pinned GNN environment | `e2aa554` | `ruff check .` clean; `mypy` clean over 107 source files |

At `66410a8`, the 7 test items that moved between pass and skip without the pinned
environment are `tests/gnn_binding/test_binding.py:249`,
`tests/gnn_binding/test_multi_game_documents.py:140` (4 parametrized items),
and `tests/test_gnn_spec.py:180` and `tests/test_gnn_spec.py:228`; the 9 stable
skips need the opt-in `aif` extra (pymdp). Reproduce the first row with:

```bash
uv sync --locked --extra dev
GNN_ROOT=<checkout> GNN_RUNTIME_PYTHON=<pinned-python> \
  uv run --extra dev pytest -m "not slow" -q
```

Every completed milestone item records:

- the command or test that proves it;
- the seed and sample size for statistical tests;
- the observed value or receipt path;
- any deviation and its reason.
