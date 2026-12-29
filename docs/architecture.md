# Architecture

This document maps the authoritative handoff
([`design/handoff-v0.1.md`](design/handoff-v0.1.md)) to the repository. The
handoff is normative; this document is the navigation layer.

## Repository and package naming

- Repository: `Active_Cardference`
- Distribution: `gnn-cards`
- Import package: `gnn_cards`

The handoff's §17 tree is rooted at `gnn_cards/`. This repository uses a `src/`
layout (`src/gnn_cards/`) and keeps `docs/`, `specs/`, `scripts/`, and `tests/`
at the repository root. That is a packaging convention, not an architectural
change: every §17 module still has one canonical home.

## Layer map

| Layer | Handoff section | Module(s) | Responsibility |
|---|---|---|---|
| L0 | §14, §6.3 | `core/rng.py` | SeedSequence tree, counter-based streams, CRN registry, unbiased bounded integers |
| L1 | §5 | `core/deck.py`, `core/encodings.py`, `decks/` | attribute schemas, composition operators, encodings, views |
| L2 | §6 | `core/zones.py`, `core/ops.py`, `core/visibility.py`, `core/log.py` | pure zone transitions, visibility projections, event log |
| L3 | §7 | `engine/`, `games/` | phase machine, legal actions, scoring, thin orchestration, game rules and hooks |
| L4 | §8 | `api.py`, `agents/` | agent protocol, strategy zoo, adapters |
| L5 | §9 | `aif/`, `gnn/`, `specs/` | GNN binding, derived A/B, renderers, GNN agent documents |
| L6 | §12, §13 | `bench/`, `parallel/` | match harness, CRN/duplicate, budgets, statistics, CPU parallelism |
| Validation | §11, §16 | `validation/`, `eval/`, `tests/` | hand evaluators, exact analyzers, golden results, statistical acceptance |

## Spec-to-module detail

### §5 Deck algebra — `core/deck.py`, `core/encodings.py`, `decks/`

- `DeckSpec` is a frozen dataclass over typed attributes, card type codes, and
  multiplicities. `instances()` expands physical copies when identity matters.
- Composition operators: `product`, `union`, `filter`, `repeat`, `explicit`.
- Encodings: dense card ID, `uint64` bitmask (or fixed-width words above 64),
  `int8` count vector, one-hot/multi-hot. Every encoding has a bijective,
  tested round-trip.
- `load_deck(name_or_expression)` resolves built-in deck names and composition
  expressions (`repeat(french52,6)`, `filter(french52, rank in 7..A)`,
  `union(...)`). Deck YAML declares `attributes`, a `composition` call, and an
  optional `multiplicity` (an int, a vector with one entry per card type, or
  `VxC` runs such as `2x12`). A call nested in a deck file resolves against
  that file's declared attributes, so a deck can compose inline; the declared
  attribute order must match the composition's order, because it defines the
  ids.
- Per-game views live in `decks/views.py` and are pure functions of a
  `DeckSpec` plus its declared attributes: `blackjack_value` (dual-valued aces,
  with `blackjack_total` and `BlackjackValues.total` for the single ace-flex
  rule), `baccarat_value` with `baccarat_total` and `baccarat_natural`,
  `poker_rank_order` (`high` puts the ace at 14, `low` at 1 for the A-5 wheel),
  `cribbage_value`, `cribbage_rank_order`, `suit_colors`, and the generic
  `rank_values` behind them. Each view is a read-only array indexed by card-type
  id and never mutates the deck. Scoring that is more than card values
  (baccarat's third-card tableau, blackjack's dealer policy, cribbage's pegging)
  belongs to `games/`/`eval/`; deck YAML files carry attributes and composition
  only.
- Decoding: `DeckSpec.type_of(instance)` plus the `type_attributes(type)` and
  `card_attributes(instance)` pair move between physical instance ids, card-type
  ids, and symbolic attribute values, and `DeckSpec.attribute_index(attribute,
  value)` inverts the integer codes. No caller re-derives the id convention.
- Exchangeability: under a uniform shuffle, the unobserved remainder is
  exchangeable; the posterior over the next card is multivariate hypergeometric.

#### Card identity convention (product order is rank-major)

The handoff fixes dense card-type ids in `[0, N)` but does not state which
factor is major. This repository fixes it: **`product(a, b, ...)` enumerates the
Cartesian product in row-major order over the declared attribute sequence, so
the rightmost attribute varies fastest**:

```text
id = ((i_0 * |D_1|) + i_1) * |D_2| + i_2 ...   # domains as declared
```

For `french52` (`attributes:` declares `rank` then `suit`; `composition:
product(rank, suit)`):

```text
id = rank_index * 4 + suit_index
rank_index indexes [2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A]
suit_index indexes [c, d, h, s]
# 2c=0, 2d=1, 2h=2, 2s=3, 3c=4, ..., As=51
```

The declared domain order defines the ids; an `order:` key such as `ace_high`
is a game-comparison hint and never reorders ids. `explicit(...)` uses
declaration order (`kuhn3` is `explicit(J, Q, K)`, so `J=0, Q=1, K=2`);
`union(D1, D2)` preserves `D1`'s ids and appends `D2`'s in declaration order;
`filter` preserves the surviving types' original id order, renumbered densely
from 0; `repeat(D, n)` adds no types: it keeps the same distinct types and
multiplies every multiplicity by `n`. Physical instance ids expand copy-major,
`instance_id = copy_index * n_types + type_id`, ordered by copy index and then
by type id, so `repeat(french52, 6)` gives `2c` instance ids `0, 52, 104, ...`.
The handoff's §5.1 example and the committed deck YAMLs imply this order
without stating it; the decision is recorded here (2026-11-02) so every loader,
evaluator, and agent uses the same ids. The deck module repeats it in
`core/deck.py`.

With mixed multiplicities the instance ids are **sparse**: the addressable
range is `n_instance_ids = n_types * max_copies`, not `n_instances` (uno108
reaches id 215 for 108 cards, hanabi50 id 70 for 50). `is_instance(instance_id)`
is the validity predicate and `type_of` / `card_attributes` raise for ids that
name no card; `State` and the ops validate placed cards through it. Consumers
must never assume `0 <= id < n_instances`.

#### Deck files that filter the product (`joker54`, `tarot78`, `uno108`)

Three committed decks are not a plain product: a 54-card deck with jokers, the
78-card French Tarot deck, and the 108-card UNO deck. Each declares the full
product of its attribute domains and filters it down to the physical deck, so
`filter` preserves the surviving types' order and renumbers them densely from
0 — the ids stay dense and file-defined:

- `joker54` is `product(rank, suit)` over `rank = [2..A, jokerR, jokerB]` and
  `suit = [c, d, h, s, joker]`, filtered to keep `rank in 2..A and suit in
  c..s` plus the two jokers at `suit = joker`. Ids `0..51` are the `french52`
  ids (`2c = 0 ... As = 51`) and the jokers are `52` (`jokerR`) and `53`
  (`jokerB`).
- `tarot78` is `product(suit, rank)` over `suit = [c, d, h, s, trump]` and
  `rank = [I..XXI, fool, A, 2..10, J, C, Q, K]`, filtered to the 56 suited
  cards (`rank in A..K`, ids `0..55` suit-major) and the 22 trumps
  (`suit = trump and rank in I..fool`, ids `56..77`, so `trumpI = 56` and
  `trumpfool = 77`). `C` is the cavalier, the fifth court card of French Tarot
  suits; a 78-card deck needs 14 suited ranks per suit.
- `uno108` is `product(color, value)` over `color = [red, yellow, green, blue,
  wild]` and `value = [0..9, skip, reverse, draw2, wild, wild4]`, filtered to
  the 13 colored values per color and the two colorless wilds. Its
  `multiplicity` vector is `[1, 2x12, 1, 2x12, 1, 2x12, 1, 2x12, 4, 4]`: one
  `0` and two of each `1..9`, `skip`, `reverse`, `draw2` per color, then four of
  each wild, totaling 108 cards in 54 types.

Filter predicates accept `attr in lo..hi`, `attr in {a, b, c}`, `attr = value`,
and `attr != value`, combined with `and`, `or`, and parentheses (`and` binds
tighter than `or`). Verified at `e2aa554` (2026-11-02) by
`uv run --extra dev pytest tests/core/test_deck_loader.py -q` → 36 passed,
which asserts each deck's type count, physical count, label boundaries, and
per-suit/per-color structure.

#### Views over card types

A view is an `(n_types,)` read-only array indexed by card-type id, so
`blackjack_value(load_deck("french52")).hard[51]` is the ace of spades and
`poker_rank_order(...).low[51] == 1` expresses the wheel. `repeat(french52, 6)`
keeps the same 52 card types, so its view stays 52 entries wide and covers all
312 instances through `view[shoe.type_of(instance)]`. A deck that declares only
a subset of the classical labels maps fine (`kuhn3`'s `J`/`Q`/`K`), while a
label outside a table raises `DeckViewError` naming the attribute and the value
(`hanabi50`'s ranks `1..5`, `tarot78`'s trumps, `uno108` which declares no
`rank`); `joker54` needs explicit `overrides` for its jokers. Verified at
`e2aa554` (2026-11-02) by
`uv run --extra dev pytest tests/core/test_views.py -q` → 13 passed.

### §6 Zones, operations, event log — `core/zones.py`, `core/ops.py`, `core/visibility.py`, `core/log.py`

- A zone has an id, owner, ordering (`stack` | `set` | `sequence`), visibility,
  and optional capacity. For a `stack` the top is the last element. Standard
  zones: `deck`, `shoe`, `hand[p]`, `board`, `discard`, `muck`, `burn`,
  `tableau[i]`, `foundation[i]`, `trick`, `kitty`/`skat`.
- Non-card counters (`Counters`) and revealed-card sets (`face_up`,
  `private_reveals`) live in the same immutable `State`. `State` enforces card
  conservation: every placed instance is a valid physical card of the deck and
  appears in at most one zone.
- Visibility is declared per zone: `all`, `top` (top card plus count), `count`,
  `owner` (the owner sees everything, other seats see the count), `none`, or a
  per-player mapping whose unlisted seats default to `none`.
  `visibility.visible_view` projects one seat's view, `public_view` the view
  every seat shares, and `known_instances`/`unknown_instances` split the placed
  cards by whether a seat identifies them. Public cards include face-up cards
  and those granted to every seat after resolving `owner` for each player.
  For example, granting the owner `owner` and the other seat `top` makes the
  top card public. With no seat count, only global grants and face-up cards
  establish public visibility. Private reveals stay in per-seat projections.
- Primitive operations: `shuffle` (methods `uniform`, `riffle_gsr[:k]`,
  `overhand[:k]`, `csm[:k]`, `none`), `cut`, `move` (with `deal`, `draw`,
  `burn`, `discard`, and `play` aliases), `reveal`, `peek`,
  `return_and_reshuffle`, `arrange`, `counter_add`, `chance`, and `deal_lazy`.
  Every operation is a pure transition returning `(state', events)` and never
  mutates its input state.
- Events carry a replay `delta` (the after-image of every changed zone, counter
  set, face-up set, and private-reveal map) plus public and per-player private
  projections. `EventLog.replay` folds those deltas over the recorded initial
  snapshot, so replay never re-draws a shuffle; `EventLog.for_player` is the
  observation history of one seat.
- Uniform shuffle uses Lemire bounded integers. Each attempt multiplies a
  uniform word by the bound, tests the low word for rejection and returns
  the high word on acceptance. Earlier revisions tested the raw draw. The
  two rules can consume different draws for the same seed. Use the recorded
  revision for historical runs or replay the logged transitions directly.
- `csm` models a continuous shuffler. Each round lifts every card and reinserts
  it at a uniformly random position. The model makes no claim about physical
  riffles. Its exact one-round transition matrix and mixing curve are recorded
  in `tests/core/test_rng.py`.
- Lazy dealing (`deal_lazy`, `DealMode.LAZY`) samples the next card from the
  remainder at draw time. It is statistically identical to eager shuffle but
  breaks common random numbers across agents that draw different numbers of
  cards, so eager shuffle is mandatory in benchmark mode and lazy mode is
  allowed only for validation/throughput.

### §7 Game definition and thin orchestration — `engine/`, `games/`

- GDL-Cards is YAML plus small hooks. The orchestrator targets < 1,500 LOC and
  only loads specs, runs the phase machine, asks hooks for legal actions,
  applies operations, emits observations, calls agents, accumulates payoffs, and
  writes the log. Game knowledge stays in specs and hooks.
- When the game supplies no history, the orchestrator gives each decision
  the acting seat's projected event log. `perfect_recall=False` disables that
  fallback independently of streaming callbacks and replay log serialization.
- Required exports: `to_openspiel()`, `to_pettingzoo_aec()`, and
  `to_pomdp(focal_player, opponent_policies, abstraction)`.

### §8 Agent interface and strategy zoo — `api.py`, `agents/`

- `Agent` protocol: `reset`, `act`, optional `observe`, `end_episode`, optional
  `batch_act`, and a declared `compute_budget`.
- Strategy families: trivial, expert rule, equilibrium (CFR/CFR+/MCCFR/DCFR),
  learned, search (PIMC/ISMCTS/UCT), Bayesian, active inference, and optional
  LLM players.
- The active inference ablation ladder must be reported: pragmatic, full,
  learn-A, learn-B, sophisticated inference, hierarchical, and AIF+tree search.

### §9 GNN specifications — `aif/`, `gnn/`, `specs/`

- The shipped play documents declare state and observation factors, control
  classes, and literal A, B, C, D, and E arrays. The `## CardGameBinding`
  extension identifies the game and its observation and move binding.
  The `Equations` section describes the model. The renderer implements the
  inference algorithm and evaluates it on the bound arrays.
- The factory checks each play document's SHA-256, parses it with upstream GNN,
  and checks the declared structure against the bound model. Cardference
  reads its `cards:` extension. The game codec uses the acting seat's
  projection and the engine's
  legal moves. The separate analytical models derive arrays under their
  documented game assumptions. Optional play variants fit selected A and B
  columns from completed episodes in NumPy.
- Production dashboard and benchmark play uses the NumPy renderer. It updates
  its posterior with the first-decision prior or the previous decision's
  posterior propagated through B using the move actually played. It scores
  policies under the resulting belief and chooses the highest-ranked legal
  move. The `aif` extra enables explicit fixed-play use of `pymdp.Agent` with
  the same game codec and legal-action selection. See [Testing](testing.md)
  for the equivalence checks.

### §10 Active inference math — `aif/derive_ab.py`, `aif/`

- Generative model: `A = P(o|s)`, `B = P(s'|s,u)`, `C = ln P~(o)`, `D = P(s1)`,
  `E = P(pi)`.
- The play renderer computes negative expected free energy as expected log
  preference plus state information gain. It combines that score with the
  declared policy prior E to assign policy probabilities.
- The play profiles supply categorical preferences directly. The analytical
  bindings can scale payoff-derived preferences with the declared `beta`.
  `ActiveInferenceAgent.from_gnn` reads the outer `beta` argument of
  `cards:C_source` with `declared_beta`. If absent, it uses the caller's
  `beta`, then the default of `1.0`. Other bindings and nested calls have
  no effect on this preference scale.
  Analytical Kuhn conditions the rival's rank on the observed own rank under
  a deal without replacement. The compact play profiles infer a categorical
  outlook from the acting seat's cue.
- The learning runners retain the same policy calculation while fitting
  supported A and B columns from projected episodes.
  [Learning method and benchmark](benchmarks/learning.md)

### §11 Golden validation suite — `validation/`, `eval/`, `tests/`

All engine changes must pass the suite. Each test records the exact value (if
known), the Monte Carlo sample size, and the acceptance rule (two-sided z/χ² at
α = 0.001 with Bonferroni, or exact enumeration match). The suite covers:

1. five-card hand frequencies (exact enumeration);
2. seven-card best-5 frequencies and 169 strategic classes;
3. Hold'em preflop equities;
4. blackjack dealer distributions, house edge, counting slope, ten-count;
5. baccarat edges (8-deck);
6. War length and non-termination;
7. shuffle uniformity and GSR total-variation curves;
8. Klondike solvability as a stretch goal;
9. Kuhn/Leduc equilibria;
10. birthday/matching RNG sanity checks (derangements ≈ 1/e, first-ace,
    same-card matching).

The exact equity API in `eval/equity.py` enumerates board completions for two
fixed Hold’em hands. The full 169-class comparison remains a roadmap item.

### §12–§13 Benchmarking and parallelism — `bench/`, `parallel/`

- Fairness: common random numbers, duplicate deals with seat rotation, declared
  compute budgets, information parity with leak canaries, training-budget
  reporting, and pre-registered sample sizes.
- Metrics: EV/SD/risk of ruin/N0; mbb/hand and exploitability; per-seat payoff,
  α-Rank, Nash averaging, TrueSkill/Elo; Hanabi score and perfect-game rate;
  posterior calibration, information gain, policy entropy, free-energy traces,
  decision latency; throughput and parallel efficiency.
- Variance reduction: duplicate + CRN, control variates, AIVAT, antithetic deck
  orders. Report raw and variance-reduced estimates.
- Statistics: paired t/bootstrap over duplicate groups, Holm correction, SPRT,
  effect sizes and CIs, ≥5 independent training seeds.

The [benchmark study](benchmarks/README.md) describes how
`bench.study` builds on the focal tournament and adds an opposed
two-seat round robin. `bench.policy_costs` uses the same seat
projection interface to compare decision cost on a common workload.
The runners keep model identities and policy outcomes separate from
machine-dependent timing.

### §14 Randomness and provenance — `core/rng.py`

- 128-bit+ seed space; PCG64DXSM or Philox; record bit generator name/version.
- Deck and agent streams are separate children. Agent randomness never perturbs
  the deck stream.
- Run manifests record git hash, package versions, CPU model, config, seeds, and
  GNN file hashes. Event logs are compact and replayable. Reported results are
  re-derivable.

### §15–§17 Catalog, testing, layout

- The game catalog priority order is in the roadmap.
- Testing: unit, property-based (Hypothesis), statistical golden, cross-
  implementation, AIF cross-backend, leak canaries, performance regression.
- Standards: Python ≥ 3.12 (the handoff says ≥ 3.11; this repository raises the
  floor to 3.12 for wheel availability and records the reason), type hints, uv,
  ruff, mypy strict in core, NumPy-style docstrings, a test for every public
  function, and an `AGENTS.md` per module.

## GNN integration spine

The ordinary wheel and the pinned conformance validator exercise the same
model binding. Conformance adds a comparison against a local diagnostic
reader.

1. `specs/gnn-pin.json` records the GNN repository, tag, commit, and parser file
   digests. Its shape and revision have one owner, `gnn.importers`, which ships
   in the pinned revision and runs inside the environment the gate's `gnn` arm
   materializes; the repository keeps no pin reader of its own.
2. `src/gnn_cards/spec.py` parses the installed model through the upstream
   GNN distribution pinned in `pyproject.toml`. It supplies Cardference's
   `cards:` fields and records the parser distribution and version in the
   binding receipt. `parse_gnn_local` supplies the independent reader for
   diagnostics.
3. `scripts/gnn_parser_probe.py` calls the upstream `gnn` parser in the pinned
   interpreter and returns its parsed document fields, including numeric
   parameters.
4. `scripts/validate_gnn_spec.py` reads the pin through `gnn.importers.read_pin`
   in the pinned interpreter, runs the probe, compares the pinned parser's view
   with the local diagnostic reader, and exits 0/1/2.
   Exit 2 means the pinned runtime or checkout was unavailable: an explicit
   non-pass.
5. The `gnn` arm also binds the upstream parser's declarations and numeric
   parameters. The `cards:` extension is read locally in both paths. The
   validator compares the resulting A, B, C, D, and E arrays and NumPy inference
   steps across the two reader paths.
6. `tests/test_gnn_spec.py` binds the committed GNN document to code constants
   (for example, the Kuhn type prior and card labels) so editing one side alone
   fails the suite. The pinned-parser case skips explicitly when the runtime is
   absent; the CI job supplies it.

The upstream package's generic pymdp simulator takes a single-factor model
with flat names `A`, `B`, `C`, and `D`. Cardference's documents use indexed
factor and modality arrays and connect them to the game engine through the
`cards:` binding. Cardference runs the bound models through its NumPy or
optional pymdp renderer.
[Execution and verification diagram](../output/figures/gnn_execution_paths.png)

## Data flow

```
DeckSpec + game spec
        |
        v
initial State  --->  op(state, rng)  --->  (State', events)
        ^                                        |
        |                                        v
   replay(log) <--- EventLog <--- public/private projections
        |
        v
Observation(projection for player)
        |
        v
Agent.act(observation, legal_actions) -> Action
        |
        v
engine applies action, updates payoffs, appends events
```

## Invariants

- Card conservation: the multiset of card instances across all zones and
  counters is constant across every transition.
- No duplicate instances: a physical card instance is in at most one zone.
- Visibility soundness: an agent's observation contains no card it is not
  entitled to see. Leak canaries fail the suite if a hidden marker appears.
- Replay equality: `replay(log) == state` for every episode.
- Encoding round-trip: decode(encode(x)) == x for every encoding.
- Reproducibility: a run is a deterministic function of code hash, config, and
  root seed.

## Deviations from the handoff

| Handoff | Repository | Reason |
|---|---|---|
| §17 tree rooted at `gnn_cards/` | `src/gnn_cards/` plus repo-level `docs/`, `specs/`, `scripts/`, `tests/` | standard src layout and CI ergonomics; one canonical home per module |
| Python ≥ 3.11 | Python ≥ 3.12 | wheel availability across the verified CI matrix; recorded in README and workflow |
| `docs/` inside the package tree | `docs/` at repository root | documentation is not package data |

No other architectural deviations are intended. Add a row here before changing a
module boundary.
