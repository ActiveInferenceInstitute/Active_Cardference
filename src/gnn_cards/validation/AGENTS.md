# `gnn_cards.validation` — golden records and the independent solver oracle

Local rules and API notes for the validation lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md),
[`docs/architecture.md`](../../../docs/architecture.md) (§11 golden validation
suite), [`docs/testing.md`](../../../docs/testing.md), and the handoff
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) (§11) first;
this file adds only module-local detail. The data directory has its own short
note, [`golden/README.md`](golden/README.md).

## Files

| File | Responsibility | Status |
|---|---|---|
| `baccarat_golden.py` | §11.5 record: exact eight-deck baccarat edges by enumeration, checked against `eval.baccarat_exact`, plus an engine receipt | implemented |
| `blackjack_golden.py` | §11.4 record: exact dealer distributions, Monte Carlo house edge, Hi-Lo slope | implemented |
| `kuhn_golden.py` | §11.9 record: Kuhn value `-1/18`, oracle exploitability, sampled estimate, engine check | implemented |
| `leduc_golden.py` | §11.9 record: Leduc CFR+ value and exploitability, sampled estimate, engine check | implemented |
| `poker_frequencies_golden.py` | §11.1/§11.2 record: exact five- and seven-card class counts, enumeration, classifier sample, chi-square | implemented |
| `war_golden.py` | §11.6 record: War length distribution and cycle (non-termination) rate | implemented |
| `reference_solvers.py` | engine-independent CFR+ oracle and exact best response for Kuhn and Leduc | implemented |
| `golden/` | committed JSON records, each with its generating command and acceptance rules; `golden/__init__.py` reads them | data |

## Local rules

1. **A golden record is produced by executed code and never hand-edited.** Every
   record carries `generated_by`, the command that wrote it, plus `root_seed`
   and `bit_generator`. Regenerate through the owning module's `main`; a number
   with no command behind it does not belong in `golden/`.
2. **`--check` is the drift detector.** Each module's `main(--check)` rebuilds
   the record and compares fixed top-level keys with the committed file,
   returning `0` on a match and `1` on any difference. A rebuild must reproduce
   the file exactly as data.
3. **Randomness comes from the core RNG service.** The Monte Carlo halves draw
   from `SeedTree(seed)` streams (`CRNRegistry` for the game records), so a
   record is reproducible from its seed and sample size alone.
4. **The oracle is independent.** `reference_solvers.py` imports nothing from
   `gnn_cards`, uses no repository RNG, and enumerates chance nodes exactly.
   The engine is compared against it; it is never derived from the engine.
5. **Acceptance rules are recorded with their observation.** Each record has
   `checks.acceptance`, a list of `{rule, observed, passed}`. Statistical bounds
   are labelled regression bounds, not hypothesis tests. The baccarat record is
   exact enumeration with no Monte Carlo at all.
6. **"Not run" is recorded, never faked.** The blackjack `not_run` list and the
   poker `monte_carlo.full_scale` entry hold the command and the reason for
   work that was deliberately not executed.
7. **Kuhn policies cross the engine boundary by name.** The oracle orders the
   facing-a-bet actions `(call, fold)`; the engine orders them `fold` first.
   Translate with `kuhn_policy_from_names`, never positionally.
8. **Record shape is a contract with the dashboard.** `gnn_cards.dashboard.evidence`
   reads these files by name and by key. Change a record's schema and its view
   together, and run `tests/dashboard/test_dashboard_evidence.py`.
9. **Slow rebuilds are marked.** The blackjack and Leduc rebuild tests carry
   `@pytest.mark.slow`, so the fast arm skips them.

## API notes

### `golden/` (`golden/__init__.py`)

- `GOLDEN_DIR` is the directory itself. `record_path(name)` returns
  `GOLDEN_DIR / f"{name}.json"` and raises `ValueError` for an empty name, a
  name containing `/`, or a name starting with `.`.
- `load_record(name)` returns the parsed JSON object and raises
  `FileNotFoundError` when the record is not committed.
- `parse_record_args(parser, argv, golden)` adds output flags for a producer.
  It allows writes to an external path or the owning tracked fixture in a
  source checkout. `write_record(path, record)` atomically writes JSON.
- Records that no module here writes (`benchmark_study`, `policy_cost_study`,
  `strategy_robustness`, `gnn_learning_study`, `strategy_tournament_smoke`,
  `model_inference_audit`, `rng_validation`) name their own generators
  in `generated_by`, under `scripts/manuscript/` or `gnn_cards.core`.

### Record modules (common shape)

- Each exposes `RECORD_NAME`, `GOLDEN_PATH`, `DEFAULT_SEED` (`20261102`) and
  `build_record(...)`, which returns the record dictionary. Run a CLI as
  `python -m gnn_cards.validation.<module>`. It accepts `--seed`, `--out PATH`,
  and `--check`. Omitting `--out` compares against `GOLDEN_PATH`. Use
  `--check --out PATH` to compare an external fixture and `--out PATH` to write.
- `kuhn_golden`, `leduc_golden`, `blackjack_golden`, `war_golden` and
  `baccarat_golden` raise `ValueError` from `build_record` for a non-positive
  sample, iteration, round or deal count.
- `kuhn_golden.py`: `build_record(*, seed, samples=DEFAULT_SAMPLES (20_000),
  iterations=DEFAULT_ITERATIONS (5_000))`; `summarise(lines, payoffs)`;
  `EXACT_VALUE = -1/18`. `--check` compares `summary`, `example`, `oracle`,
  `engine_check`.
- `leduc_golden.py`: same signature with `iterations=2_000`;
  `summarise(lines, payoffs, *, cards, oracle_value, ranks)`. `--check` compares
  the same four keys. The engine check drives both paths with one policy object.
- `baccarat_golden.py`: `build_record(*, seed, deals=ENGINE_DEALS)`;
  `exact_probabilities(decks=8)`, `exact_edges(*, decks, commission,
  tie_payout, probabilities=None)`, `value_counts(decks=8, *, shoe=SHOE)`;
  `TARGETS` holds `(bet, target, tolerance)`. `value_counts` raises `ValueError`
  unless `decks` is the committed eight. `--deals` replaces `--samples`;
  `--check` compares `enumeration`, `analyzer`, `engine_check`, `checks`,
  `example`.
- `blackjack_golden.py`: `build_record(*, seed, samples=DEFAULT_SAMPLES
  (1_000_000))`; `dealer_report()`, `house_edge(deck, seed, rounds)`,
  `counting_measurement(deck, seed, rounds, penetration=0.75)`. The counting
  measurement raises `ValueError` unless `0 < penetration < 1`. `--check`
  compares `dealer`, `estimate`, `counting`, `example`, `rules`.
- `poker_frequencies_golden.py`: `build_record(*, seed, sample=2_000,
  deals=200_000)`; `comparable(record)` normalises a record through JSON;
  `PUBLISHED_FIVE_CARD`, `PUBLISHED_SEVEN_CARD`, `ALPHA = 0.001`. The CLI flags
  are `--sample` and `--deals`; `--check` compares every top-level key.
- `war_golden.py`: `build_record(*, seed, samples=5_000, max_battles,
  face_down, detect_cycles=True)` and `summarise(outcomes)`; the CLI exposes
  only `--seed` and `--samples`. `--check` compares `summary` and `example`.

### `reference_solvers.py`

- `kuhn_solution(iterations=50_000)` and `leduc_solution(iterations=2_000)`
  run alternating CFR+ with linear averaging and return a frozen
  `SolverResult(iterations, game_value, exploitability, strategy, history)`;
  both raise `ValueError` for a non-positive iteration count. `strategy` is
  keyed by information set; Kuhn keys are `(player, card, history)`.
- `kuhn_evaluate(policy)` returns a `KuhnEvaluation(value, best_response,
  exploitability)` with `to_dict()`; `kuhn_exploitability(policy)` returns its
  `exploitability`. Both enumerate all pure strategies, so the answer is exact
  for any policy. They raise `KeyError` for a missing information set and
  `ValueError` for a row that is the wrong length, negative or not summing to 1.
- `kuhn_policy_from_names(policy)` converts rows keyed by action name into
  positional rows in `KUHN_ACTIONS` order. It raises `KeyError` for a missing
  information set or action name and `ValueError` for an unknown name, a
  negative probability or a row not summing to 1. `KUHN_ACTION_ORDER` gives the
  same order with names.
- Constants: `KUHN_CARDS`, `LEDUC_RANKS`, `LEDUC_ANTE`, `LEDUC_BET`,
  `LEDUC_BET_ROUND2`, `LEDUC_MAX_RAISES`.

## Checks

```bash
uv run pytest tests/validation -q                 # this lane
uv run pytest tests/validation -q -m "not slow"   # without the slow rebuilds
uv run pytest tests/dashboard/test_dashboard_evidence.py -q   # record consumers
uv run python -m gnn_cards.validation.war_golden --check
uv run python -m gnn_cards.validation.kuhn_golden --check
uv run python -m gnn_cards.validation.baccarat_golden --check
uv run python -m gnn_cards.validation.poker_frequencies_golden --check
```

The Leduc and blackjack `--check` rebuilds are the slow ones; their tests
(`test_golden_leduc.py`, `test_golden_blackjack.py`) carry the `slow` marker
and run in `./run.sh test-full`, not in the fast arm.
