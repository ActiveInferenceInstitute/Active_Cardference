# `gnn_cards.core` — L0–L2 core engine

Local rules and API notes for the core-engine lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md) and
[`docs/architecture.md`](../../../docs/architecture.md) first; this file adds
only module-local detail.

## Files

| File | Layer | Responsibility | Status |
|---|---|---|---|
| `rng.py` | L0 | SeedSequence tree, counter-based streams, CRN registry, unbiased bounded ints, shuffle models | implemented |
| `rng_validation.py` | L0 | shuffle/RNG validation record: per-deck uniform-shuffle statistics and CRN properties | implemented |
| `deck.py` | L1 | deck algebra, deck files, composition expressions | implemented |
| `encodings.py` | L1 | bitmask, count, one-hot, multi-hot encodings | implemented |
| `zones.py` | L2 | zones, counters, immutable state and its invariants | implemented |
| `ops.py` | L2 | pure transitions, events, shuffle dispatch, lazy dealing | implemented |
| `provenance.py` | support | read-only Git queries that identify the loaded package's source checkout | implemented |
| `visibility.py` | L2 | visibility levels, per-seat and public projections | implemented |
| `log.py` | L2 | event log, state deltas, JSON round trip, replay | implemented |

## Local rules

1. **No game knowledge in `core/`.** Hand totals, baccarat values, and poker rank
   orders belong to deck views or game modules. Core is deck-generic.
2. **Card-type ids are fixed.** `product` enumerates rank-major over the declared
   attribute sequence (rightmost varies fastest). The convention is recorded in
   `deck.py` and `docs/architecture.md` §5; never renumber, other lanes depend
   on it.
3. **Randomness is unbiased and key-addressed.** Use `bounded_below` (Lemire with
   rejection); never `% n` on a raw draw, never `random`. Streams are addressed
   by `(deal_id, purpose, seat)`, not drawn sequentially, so call order cannot
   change a stream's values.
4. **Every number has a command.** Tests and docs record the command that
   produced each value; hand-written results are not acceptable, and "not run"
   is a valid status.
5. **L0/L1 stay dependency-light.** `rng.py`, `deck.py`, and `encodings.py` import
   `numpy` only; they must not import `engine`, `games`, `agents`, `aif`, or
   `bench`. L2 may import L0/L1 and nothing above.
6. **Operations are pure and events are replayable.** No op mutates its input
   state; every op logs a `delta` that `EventLog.replay` can fold. Never re-draw
   randomness during replay.
7. **Hidden-state leaks are correctness bugs.** Build projections with
   `visibility.visible_view` / `public_view`; never hand a seat the raw state.

## API notes (L0 — `rng.py`)

- `SeedTree(root_seed=None, bit_generator="PCG64DXSM")` — root entropy via
  `fresh()` (256 bits from `secrets`). Supported bit generators: `PCG64DXSM`
  (default), `PCG64`, `Philox`, `SFC64`. MT19937 is rejected: its 32-bit output
  breaks single-word Lemire.
- `tree.child(*key)` / `tree.generator(*key)` — children and generators addressed
  by mixed int/str keys (hashed with blake2s), so the same key always yields the
  same stream regardless of call order. `tree.manifest()` records root seed,
  seed bits, bit generator, and numpy version.
- `bounded_below(rng, n)` — uniform int in `[0, n)` for `1 <= n <= 2**64`;
  rejects non-positive and oversized bounds.
- `CRNRegistry(tree)` — `stream(deal_id, purpose, seat=None)`, `deck(deal_id)`,
  `agent(deal_id, seat)`, `manifest()`. Non-negative `deal_id`, non-empty
  `purpose`; deck and agent streams never overlap.
- Shuffle models: `fisher_yates` (uniform), `riffle_gsr(cards, rng, passes=1)`
  (cut-based Gilbert–Shannon–Reeds), `overhand(cards, rng, packets=4)`
  (reverse-stacked consecutive chunks), `csm(cards, rng, rounds=1)` (modelled
  continuous shuffler: each round lifts and uniformly reinserts every card).
  `csm` has no physical-riffle claim; its exact one-round transition matrix is
  in `tests/core/test_rng.py`.
- Golden tests: `tests/core/test_rng.py` and
  `tests/core/test_shuffle_golden.py` (derangement ≈ 1/e, first-ace law,
  same-card matching, one-pass GSR versus the exact transition matrix, exact
  n=4 GSR total-variation curve, 52-card position marginals, csm mixing).
- `rng_validation.py` produces the citable shuffle/RNG receipt
  `validation/golden/rng_validation.json` for all nine committed decks: the
  worst-position Pearson statistic `M = max_p X2_p` against a threshold at
  `df = n_types - 1` (Wilson–Hilferty at `z = 5`, Sidak-corrected for up to 108
  positions), a null calibration on independent trials, and the three CRN
  properties (identical keys byte-identical, distinct keys decorrelate, one
  deal's deck stream independent of the seat streams drawn). The summed
  statistic is recorded as a diagnostic only, because its tail is heavier than
  chi-square: see the module docstring. Rebuild with
  `PYTHONPATH=src .venv/bin/python -m gnn_cards.core.rng_validation --seed
  20261102 --samples 600 --null-trials 12`. The default and `--check` compare
  the bundled record. Supply `--out PATH` to write a new record.
  Tripwire: `tests/core/test_rng_validation.py` (record rebuild, digest,
  acceptance rules, and a deliberately broken shuffle that must fail).

## API notes (L1 — `deck.py`, `encodings.py`)

- `DeckSpec` is a frozen dataclass over typed attributes, integer card codes, and
  per-type multiplicity; `instances()` expands copy-major physical ids
  (`copy_index * n_types + type_id`) and `type_of(instance)` inverts it.
  `n_types` and `n_instances` are the type and physical counts. With mixed
  multiplicities the instance ids are **sparse**: `n_instance_ids =
  n_types * max_copies` (uno108 uses ids up to 215 for 108 cards, hanabi50 up to
  70 for 50), so `is_instance(instance_id)` is the validity predicate and
  `type_of` / `card_attributes` raise for ids that name no card. L2's `State`
  and ops validate placed cards through `is_instance`, never
  `0 <= card < n_instances`. Decoding between ids and symbols is on the deck:
  `type_attributes(type_id)` and `card_attributes(instance_id)` return the
  declared attribute values (for `french52`, `card_attributes(60)` is `{"rank":
  4, "suit": "c"}` for a six-deck shoe), and `attribute_index(attribute, value)`
  is the inverse code lookup. Games and evaluators must use these rather than
  re-deriving `id // 4` and `id % 4`.
- Per-game views live in `decks/views.py` (not in `core/`): `blackjack_value`,
  `baccarat_value`, `poker_rank_order`, `cribbage_value`, `suit_colors`,
  `rank_values`. They are deck-generic pure functions indexed by card-type id,
  so they belong to L1 without putting game knowledge in `core/`; see
  `src/gnn_cards/decks/AGENTS.md`.
- Operators: `product`, `union` (identical schemas, duplicates merge),
  `filter_deck`, `repeat` (same types, multiplied copies), `explicit`
  (first-occurrence order, duplicates merge).
- `load_deck(name_or_expression, decks_dir=None)` resolves built-in names and
  expressions `repeat(...)`, `filter(deck, predicate)`, `union(...)`. Deck YAML
  declares `attributes`, `composition`, and optional `multiplicity` (an int, a
  vector with one entry per distinct type, or `VxC` runs such as `2x12`).
  Nested calls resolve against the file's declared attributes, so a deck can
  compose inline (`filter(product(rank, suit), ...)`); the declared attribute
  order must match the composition's order, because it defines the ids. Filter
  predicates accept `attr in lo..hi`, `attr in {a, b}`, `attr = value`,
  `attr != value`, combined with `and`, `or`, and parentheses (`and` binds
  tighter). All nine committed decks load: `joker54`, `tarot78`, and `uno108`
  are product-plus-filter decks, and their id layouts are recorded in
  `docs/architecture.md` §5.
- `encodings.py`: `to_bitmask`/`from_bitmask` (sets, ≤ 64 types),
  `to_counts`/`from_counts` (`int8`, multiset, `n_cards <= 127`),
  `to_one_hot`/`from_one_hot`, `to_multi_hot`/`from_multi_hot`. Round-trips are
  exact on their stated domain; `int8` counts must not silently overflow.

## API notes (L2 — `zones.py`, `ops.py`, `visibility.py`, `log.py`)

- `Zone(id, owner, ordering, visibility, cards, capacity)`; `take(n, where=...)`
  splits into `(taken, remaining)` for `top` | `bottom` | `index` | `card`.
  `State` enforces conservation: valid instances, no duplicates across zones,
  reveals that refer to placed cards, seats that exist.
- Visibility levels: `all`, `top`, `count`, `owner` (owner sees everything,
  others the count), `none`, or a per-seat mapping defaulting to `none`.
  `visible_view(state, player)` is one information set, `public_view(state)` the
  shared view, `known_instances`/`unknown_instances` split the placement.
- Ops (`shuffle`, `cut`, `move` + aliases, `reveal`, `peek`,
  `return_and_reshuffle`, `arrange`, `counter_add`, `chance`, `deal_lazy`) all
  return `(state', events)`; `shuffle` takes `"method[:param]"` and requires an
  RNG unless the method is `"none"`.
- `EventLog.begin(state)` snapshots the initial state; `append(events)` renumbers
  `seq`; `to_json`/`from_json` round-trip exactly; `replay(deck)` folds the
  logged deltas; `for_player(player)` is one seat's observation history. The
  per-event key `delta` is the replay after-image; op-specific fields never
  reuse that key.
- `deal_lazy` is the `DealMode.LAZY` path (validation/throughput only): it fixes
  the drawn cards but not the remainder, so it breaks CRN across agents that
  draw different numbers of cards. Benchmark code must use `DealMode.EAGER`.

## Checks

```bash
uv sync --locked --extra dev
uv run --extra dev pytest tests/core -q          # core lane, golden RNG/shuffle checks
uv run --extra dev pytest -m "not slow" -q       # repository gate
uv run ruff check . && uv run mypy
```

Statistical golden tests run on every core-lane run (they are deterministic and
take about 6 s for the 238-test core lane at `e2aa554`, 2026-11-02;
machine-specific); keep them that way, and mark anything heavier `slow` or
`golden`.
