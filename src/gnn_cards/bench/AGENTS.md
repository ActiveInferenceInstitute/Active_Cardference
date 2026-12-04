# `gnn_cards.bench` — L6 benchmarking harness

Read the repository [`AGENTS.md`](../../../AGENTS.md) and
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) first. This
file adds only module-local rules and API notes.

## Files

| File | Responsibility |
|---|---|
| `harness.py` | `MatchConfig`, the `EpisodeDriver` protocol, `run_match`, `MatchReport` |
| `crn.py` | thin adapter over the core RNG service: `root/experiment/matchup/block/deal` |
| `duplicate.py` | seat permutations, duplicate groups |
| `budgets.py` | `BudgetedAgent`, budget measurement and merging |
| `stats.py` | summaries, block/paired bootstrap, Cohen's dz, SPRT, Holm |
| `report.py` | `Receipt`, environment manifest, digest, Markdown rendering |
| `synthetic.py` | the two-label synthetic driver used to validate harness mechanics |
| `scaling.py` | CLI that measures throughput tiers with their contention context |
| `game_spec.py` | reads a game's declared metadata (name, seats, deck, hooks) with its digest |
| `engine_driver.py` | `EpisodeDriver` over the L3 orchestrator, plus `engine_probe` |
| `compare.py` | CLI: paired comparison of a reference agent against baselines on one game |
| `flatten.py` | single-factor equivalent of a declared multi-factor GNN model, with its equivalence checks |
| `published.py` | pre-match probe of what the engine publishes against a flattened reduction |
| `tournament.py` | `TournamentConfig`, `run_tournament`, `war_baseline`: focal substitution of each policy through every seat on shared deals; CLI |
| `study.py` | `StudyConfig`, `run_study`: the focal arm plus an optional duplicate head-to-head rating arm; CLI |
| `ratings.py` | `summarize_ratings`: ridge Bradley-Terry ratings and pair summaries with deal-block uncertainty |
| `robustness.py` | `RobustnessConfig`, `Checkpoint`, `load_checkpoints`, `run_robustness`, `crossed_interval`: held-out deals crossed with independent neural checkpoints and peer rosters; CLI |
| `learning_study.py` | `LearningStudyConfig`, `run_learning_study`, `combine_shards`: held-out comparison of A-only, B-only and joint Dirichlet GNN variants and a REINFORCE neural policy against the fixed GNN profile at successive training budgets; CLI |
| `train_neural.py` | `train_game`, `training_record`: trains the packaged `neural-rl` weights against `rule-stochastic` peers; CLI |
| `policy_costs.py` | `CostConfig`, `measure_game`: shadow-timed policies on one matched decision trajectory; CLI |
| `policy_cost_inventory.py` | `policy_inventory`, `policy_complexity`, `COMPLEXITY_SYMBOLS`: stored arrays and symbolic work per shipped policy |

## Local rules

1. **No game logic.** The harness drives any `EpisodeDriver`; a game-backed
   comparison must not be faked with a synthetic substitute. When a real driver
   cannot play, emit `MatchReport.not_run(...)` with the reason.
2. **Randomness has one home.** `crn.py` derives streams through
   `gnn_cards.core.rng`; never re-implement seed derivation here.
3. **Fairness is verified, not assumed.** `run_match` checks seat balance for
   every duplicate group and the zero-sum contract when the driver declares it.
4. **Every number carries a receipt.** Command, root seed, sample size,
   environment, and a SHA-256 digest over per-episode payoffs. Timings are
   excluded from the digest because they are machine noise.
5. **Indices over episodes.** Statistics operate on per-group values; a paired
   interval has one difference per deal group, not one per episode.
6. **Wall clock measures the neighbours.** Throughput receipts carry CPU seconds
   next to wall seconds, so units per CPU second stays comparable when the box is
   shared. A wall-clock speedup above the worker count means the baseline point
   was slowed by something else; it is never reported as scaling.
7. **The engine probe answers before the match does.** `engine_probe` plays one
   deal with trivial agents and returns the failure as a reason string; the CLI
   turns that into a `not_run` receipt and exit code 2. Never exit 0, and never
   substitute a stand-in driver, for a game the engine cannot play.

## API notes

- `environment_manifest()` records the loaded package version and its
  deterministic code and runtime-data digest. It reports a Git revision only
  when the loaded source checkout's recorded files match that commit.

- `MatchConfig` — `game`, `agents`, `n_deals`, `duplicate`, `seat_rotation`,
  `budget_ms`, `root_seed`, `experiment`, `rotation`, `bootstrap_resamples`,
  `confidence`, `sequential` (+ `sprt_delta`, `sprt_sigma`, `sprt_alpha`,
  `sprt_beta`), `strict_budgets`, `bit_generator`, `command`. Sequential testing
  requires a pre-registered `sprt_delta` and an assumed `sprt_sigma`.
- `EpisodeDriver` — `n_players`, `zero_sum`, `game_info`, and
  `play(deal_id=, agents=, streams=, seating=)`. `agents[seat]` is the agent in
  that seat; return a finite payoff per seat. The harness calls `reset` per seat
  and `end_episode` per agent.
- `run_match(cfg, driver, *, factories=None, workers=1)` — returns a
  `MatchReport`. Budget rows are keyed by the match's agent names. Paired
  bootstrap streams derive from the configured root seed, not an unused RNG
  argument.
- `Receipt.status` is `ran`, `not_run`, or `contended`; a non-ran receipt must
  carry a `reason`.
- `synthetic.py` is for protocol validation only: it has no game rules, and its
  agents only make sense against the two legal labels it defines.
- `DealStreams` carries the block `tree` next to the `registry`, both from
  `block_tree(tree, block_id)`. A driver that owns its own derivation (the engine
  deals from a seed tree) passes `streams.tree.child("deal", deal_id)`; the tree
  must not depend on the seat, which is what keeps duplicate dealing exact.
- `EngineDriver(spec, *, orchestrator_factory=..., zero_sum=False)` maps seats to
  the orchestrator's per-seat payoffs and passes one deal tree per episode.
  `engine_probe(spec)` plays one deal with `FirstLegalAgent` seats and returns
  `EngineProbe(available, reason, source)`; any failure becomes the reason.
- `read_game_metadata(game)` reads `games/<game>/game.yaml` (flat `key: value`
  only), checks that the declared name matches the registry key, and records the
  file digest. `GameMetadata` satisfies `api.GameSpec` for metadata-only callers.
  `load_game_spec` uses the shared game loader and forwards `games_root` and
  `players` so the selected declaration rules the match and its receipt.
- `python -m gnn_cards.bench.compare --game NAME --agents A,B --reference A
  [--model-json FILE | --model GNN] [--aif-options k=v] ... --out FILE --report
  FILE` runs one match and writes receipts. Exit 0 only when the match ran;
  exit 2 when it could not, with the reason in the receipt; 1 for an unexpected
  failure. AIF agents are built through factories with a fresh `DiscreteModel`
  per instance, so two agents in one match cannot share learning counts. Which
  ladder rung an agent is comes from its registry name: `--aif-options` accepts
  only `beta`, `gamma`, `deterministic`, `prior_strength`, `max_plan_nodes`.
- `gnn_cards.bench.flatten` reduces a declared multi-factor document to the
  single-factor `DiscreteModel` the ladder agents take: joint states and joint
  observations are row-major with the rightmost factor/modality fastest, `A` and
  `B` are exact products of the declared factors, `C` is the exact sum of the
  per-modality log preferences, `E` is the declared single-step prior (or the
  exact uniform first-step marginal of a uniform longer policy prior), and `D` is
  solved from the declared prior hook and verified on every observation that
  constrains it. `FlatteningNotEquivalent` means the rung is reported not run
  rather than approximated. `--flatten-model PATH [--flatten-action-names a,b]
  [--flatten-out FILE]` runs the CLI on the flattened equivalent and puts the
  ordering, the checks and `LEARNING_NOTE` into `results.model_source`.
- The equivalence checks are row-level, not marginal-level: `checks` carries
  `A_rows_compared`/`A_mismatched_rows`/`A_sample_mismatched_row` (and the `B`
  and `C` counterparts) next to `A_marginals_max_deviation`, and a single
  mismatching row raises `FlatteningNotEquivalent` because both sides come from
  the same declared tensors. The marginal keys alone cannot see a coupling term
  that cancels in every marginal; `tests/bench/test_flatten.py` injects one.
- `support_census(a_joint, b_joint, prior)` and `reachable_states(b_joint, prior)`
  record what the declaration's own joint covers and what its own dynamics can
  reach. Those censuses are **structural, never refusal triggers**: the Leduc
  document has 576 of 816 rows with no likelihood and 726 unreachable, the Kuhn
  document 31 of 45 and 35 of 45, and Kuhn's flat rungs ran.
- `gnn_cards.bench.published` probes what the *engine* publishes, which is the
  only question that separates the two games. `probe_flattened_consumption(...)`
  plays each `--flatten-model` rung over `--flatten-probe-deals` seeded deals
  (default 4, default root seed = `--root-seed`) at seat 0 against trivial
  opponents through the real orchestrator, recording every per-modality tuple the
  contract published and the first failure. The CLI records the probe under
  `results.flatten_probe` -- width, root seed, CRN experiment, censuses, rungs,
  `aif_options`, the failing tuple and its row -- and a refusal is a `not_run`
  receipt with exit 2 before the match: the Leduc `aif-full` rung fails on
  `[0, 0, 1, 0]` (joint row 17 of 816, 45 nonzero states of which 6 are
  reachable) on the first probe deal. `refused: false, error: null` means the
  rungs survived the probe's width, which is not a claim of equivalence;
  `error` records a probe that could not run at all and leaves that to the engine
  probe. Every tuple the probe saw is in the same record, so the cited tuple is
  checkable.
- `reference_family(episodes, agents, reference, ...)` orients every estimate as
  reference minus other, attaches a paired bootstrap p-value and a Holm-adjusted
  one across the reference's comparisons.
- `tests/bench/test_engine_driver.py` drives the **real** `engine.orchestrator`
  through `EngineDriver` with a test-only two-seat game (`_CoinDuelHooks`: one
  card each, one decision each, showdown), so the adapter, the deal tree and the
  harness are checked against the engine that landed without claiming a game
  result. It asserts duplicate dealing by reading payoffs back through the
  seating, and runs a `--model-json` AIF agent through the same path.
- `tests/bench/test_blackjack_end_to_end.py` runs the published blackjack
  comparison's own command through the CLI on the merged tree -- real loader,
  blackjack hooks, encoder, action map and declared document, no injected driver
  -- and pins the receipt digest (`fbae06de…` at `--deals 20 --root-seed 7`, the
  figure the benchmark report quotes), so that figure cannot rot without a test
  failing. The `not_run` fixture games in `test_engine_driver.py` stay: their
  subject is the refusal path, not this contract.
- `paired_bootstrap_pvalue(differences, rng=, resamples=)` is two-sided and
  add-one smoothed, so a strong effect reports `1 / (resamples + 1)` rather than
  zero.
- `tournament.py`: `DEFAULT_POLICIES = ("gnn", "rule-informed", "rule-stochastic",
  "random", "neural-rl")`. `TournamentConfig(game, players, policies, opponents,
  reference, deals, root_seed, resamples=2000, confidence=0.95, budget_ms=None,
  strict_budgets=False)` raises `ValueError` unless the game is a decision game,
  there is one opponent per non-focal seat, the policies are at least two and
  distinct, the reference is among them, `deals >= 2`, and every name is
  available for that game. `run_tournament(config, *, workers=1)` accepts 1 to 16
  workers (else `ValueError`). Each deal block draws its deal key from the seed
  tree `focal-substitution-evaluation-v1/<game>/<players>/<block>`, then plays
  every candidate in every focal seat on that one deal with the peers filling the
  other seats clockwise; a nonfinite payoff raises `ValueError`. The resampling
  unit is the whole deal block, contrasts are candidate minus reference, and
  Holm adjusts across them within the game. Worker count never changes the
  payoff digest or summaries (`tests/bench/test_tournament.py`).
  `war_baseline(deals, root_seed)` measures War, which has no decisions, as an
  automatic rules kernel and raises `ValueError` below two deals.
- `study.py`: `StudyConfig` defaults to every decision game, `DEFAULT_POLICIES`,
  reference `rule-informed`, peer `rule-stochastic`, `focal_deals=64`,
  `h2h_deals=0`, `root_seed=7`. It raises `ValueError` for duplicate or unknown
  games, a root seed outside 0 to 2^256 - 1, `h2h_deals` of 1 or below zero, or
  non-positive `rating_resamples`. `run_study(config, *, workers=1, progress=None)`
  runs the focal arm for every seat count, then, only when `h2h_deals > 0`, a
  head-to-head arm for the two-seat games in `RATED_GAMES`. The arms use
  separate seed domains (`tests/bench/test_study.py` asserts disjoint deal
  keys); each head-to-head deal
  plays every unordered policy pair in both seats on the same deal and requires
  finite zero-sum payoffs (`ValueError` otherwise). Ratings are within-game
  only; `rating_scope` records why each configuration is or is not eligible.
- `ratings.py`: `summarize_ratings(policies, score_blocks, payoff_blocks, *, rng,
  resamples, confidence)` takes `[deal, unordered pair, seat of A]` arrays whose
  scores are exactly 0, 0.5 or 1, and returns `(ratings, pair_rows)`. It raises
  `ValueError` for fewer than two distinct policies, fewer than two deals, a
  shape mismatch, a score outside those three values, nonfinite payoffs,
  `resamples < 1`, or a confidence outside (0, 1). The ridge (`RATING_RIDGE =
  1.0`) fit is centred at `ELO_CENTER = 1500`, so the mean rating is 1500 and
  all-draw data rates every policy 1500; intervals resample whole deals.
  `ArithmeticError` signals a Newton fit that did not converge.
- `learning_study.py`: `LearningStudyConfig(game, training_seeds, checkpoints,
  deals=32, root_seed, players=None, resamples=1000, confidence=0.95)` raises
  `ValueError` for a game without player decisions, for a held-out root that
  repeats a training root or fewer than two training roots, for checkpoints
  that do not increase from zero, and for fewer than two deals or resamples.
  `run_learning_study(config, *, workers=1)` returns `(receipt, raw)`: one
  training run per learner and seed, snapshots at each checkpoint, then every
  frozen snapshot evaluated on the same held-out deals with the focal policy
  rotated through all seats. Training and held-out deals come from the
  separate seed domains `TRAIN_DOMAIN` and `EVAL_DOMAIN`; intervals use
  `BOOTSTRAP_DOMAIN`. `combine_shards(shards)` merges per-configuration runs
  and refuses shards whose configuration or sources differ. The CLI writes
  the compact receipt (`--out`) and the ordered payoff blocks (`--raw-out`);
  `scripts/manuscript/build_gnn_learning_evidence.py` verifies the shards
  against those blocks before it writes the packaged record.
- `robustness.py`: `load_checkpoints(directory, game)` reads `seed-<root>.json`
  files, rejects symlinks and any file whose name, schema, feature version, seed
  manifest, seat counts or training-source hashes disagree with the current
  code, and requires at least two checkpoints with distinct seeds and weights and
  equal training episodes (`ValueError`). `RobustnessConfig(game, deals,
  root_seed, resamples=1000, rating_resamples=500, confidence=0.95,
  players=None)` requires `deals >= 2` and both resample counts of at least two.
  `run_robustness(config, checkpoints, *, workers=1, progress=None)` returns
  `(evidence, raw)` and raises `ValueError` when the held-out root equals any
  training root. Within a deal, every roster, policy and checkpoint shares one
  deal key and an identical ordered lineup is played once, so differences are
  paired. Ratings run only for two-seat `RATED_GAMES` and are fit separately per
  checkpoint over a common fixed-policy set. `evidence["ordered_blocks_sha256"]`
  is the digest of `raw` and does not depend on `workers`.
  `crossed_interval(values, *, rng, resamples, confidence)` bootstraps a
  `[checkpoint, deal]` matrix with one checkpoint draw and one common deal draw
  per resample (`ValueError` unless it is finite, two-dimensional and at least
  2 by 2).
- `train_neural.py`: `TRAINING_ROOT = 202611080910`, `DEFAULT_EPISODES = 48`.
  `train_game(game, episodes, seeds)` rotates every (seat count, focal seat)
  pair of the game's declared player range, plays the learner against
  `RuleInformedAgent(temperature=0.22)` peers through the engine, and raises
  `ValueError` when `episodes` is below the number of pairs or no update fired.
  `training_record(episodes, seed)` returns the schema-1 record for every
  decision game with the seed manifest and source hashes that `robustness.py`
  and `agents/neural.py` check on load.
- `policy_costs.py`: `CostConfig(deals=12, warmup_deals=2, root_seed=7)` raises
  `ValueError` for fewer than two deals or a negative warm-up or seed.
  `measure_game(game, players, config)` raises `ValueError` for a game with no
  decision workload. A `rule-stochastic` driver chooses every move while each
  policy in `DEFAULT_POLICIES` is timed in shadow on the identical observation,
  in an order that rotates per decision; the GNN is timed through `advise` with
  its forced-action commit timed apart. The `context_sha256` covers the
  decisions only, so it does not change with the warm-up count or any timing.
  War is reported as an automatic baseline with no policy rows.
- `policy_cost_inventory.py`: `policy_inventory(agent, game, *, checkpoint=None)`
  reads the arrays of an already-reset agent and labels it
  `fixed_generative_tensors` (GNN; `TypeError` unless it uses the NumPy
  renderer), `learned_neural_checkpoint`, `hand_written_heuristic` or
  `uniform_legal_sampler`; the runtime trainable parameter count is zero for
  all. `policy_complexity(game, policy)` returns symbolic work strings whose
  symbols are defined in `COMPLEXITY_SYMBOLS`.

## Checks

```bash
uv run pytest tests/bench -q
uv run pytest tests/bench/test_tournament.py tests/bench/test_study.py -q   # focal and rating arms
uv run pytest tests/bench/test_robustness.py tests/bench/test_policy_costs.py -q
uv run python -m gnn_cards.bench.compare --game blackjack \
    --agents aif-full,blackjack-basic --model src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md \
    --deals 20 --root-seed 7 \
    --out docs/_build/cards-bench/compare-blackjack.json \
    --report docs/_build/cards-bench/compare-blackjack.md   # exit 0; digest pinned in tests/bench
uv run python -m gnn_cards.bench.scaling --workload shuffle \
    --items 16 --shuffles 4000 --worker-counts 1,2,4 \
    --out docs/_build/cards-bench/scaling-shuffle.json \
    --report docs/_build/cards-bench/scaling-shuffle.md
uv run ruff check . && uv run mypy
```
