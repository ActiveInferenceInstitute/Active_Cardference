# `gnn_cards.eval` — hand evaluators, exact analyzers, equity

Local rules and API notes for the evaluation lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md),
[`docs/architecture.md`](../../../docs/architecture.md) (§5), and the handoff
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) (§11.1
to §11.5) first; this file adds only module-local detail.

## Files

| File | Responsibility | Status |
|---|---|---|
| `card_ids.py` | French 52 id convention, symbolic translation, deck layout guard | implemented |
| `evaluators.py` | five- and seven-card hand keys, class names, five-card counting by formula, enumeration and sampling | implemented |
| `poker_counts.py` | exact five- and seven-card class counts by rank-pattern decomposition, starting-hand totals | implemented |
| `equity.py` | exact two-hand Hold'em equity by board enumeration | implemented |
| `blackjack_exact.py` | exact dealer final-total distribution by dynamic programming over shoe composition | implemented |
| `baccarat_exact.py` | exact player/banker/tie probabilities and house edges by enumeration | implemented |

## Local rules

1. **Ids are rank-major French 52 type ids.** `id = rank_index * 4 +
   suit_index` over ranks `2..A` and suits `c, d, h, s`, so `2c = 0` and
   `As = 51`. `card_ids.py` is the one place that translates ids to symbols;
   golden records store symbolic cards, never bare ids.
2. **Guard a deck before trusting its ids.** Evaluators take type ids.
   Callers holding a deck map physical instances through `french52_type_ids`,
   which calls `require_french52_layout` and raises `ValueError` for any other
   layout, including a 54-type deck over a larger id space.
3. **Exact means no sampling.** `poker_counts`, `equity`, `blackjack_exact` and
   `baccarat_exact` return integer counts or exact-weight sums. The only random
   path is `monte_carlo_five_card_counts`, and the caller supplies the
   `np.random.Generator` from the repository RNG service.
4. **Hand keys are the total order.** A larger key tuple is a stronger hand;
   `evaluate_five` / `evaluate_seven` return only the class rank. Use
   `five_card_key` / `seven_card_key` whenever tie-breakers matter.
5. **Validate inputs, never coerce.** Card ids must be integers (a `bool` is
   refused), in range, and distinct; wrong counts raise `ValueError`.
6. **Layering.** This package imports `gnn_cards.core.deck` (in `card_ids.py`
   only) and NumPy; it has no game, engine or agent dependency.
7. **Every number has a command.** Golden values live in `tests/validation/`
   and in `gnn_cards.validation`; do not paste results into docs by hand.

## API notes

### `card_ids.py`

- Constants: `FRENCH52_RANKS`, `FRENCH52_SUITS`, `N_RANKS` (13), `N_SUITS` (4),
  `N_FRENCH52` (52), `RANK_INDEX`, `SUIT_INDEX`, `ACE_HIGH_INDEX` (12),
  `ACE_LOW_INDEX` (0).
- `french52_id(rank, suit)` raises `KeyError` outside the domains;
  `french52_rank_suit(card_id)`, `french52_rank_index`, `french52_suit_index`
  raise `ValueError` outside `[0, 52)`; `french52_cards(*cards)` maps symbolic
  pairs in argument order.
- `require_french52_layout(deck)` checks type count, the `rank` and `suit`
  attribute domains, and every type id's decoded face.
  `french52_type_ids(deck, instances)` maps instances to type ids in order.

### `evaluators.py`

- `HAND_CLASS_NAMES` (weakest `high_card` to strongest `straight_flush`),
  `HAND_CLASS_RANK`, `N_HAND_CLASSES`. The A-5 wheel ranks as a five-high
  straight.
- `five_card_key(card_ids)` and `seven_card_key(card_ids)` (best five of seven)
  validate with the rules above; `evaluate_five` and `evaluate_seven` return
  `key[0]`.
- `combinatorial_five_card_counts()` is the closed form;
  `enumerate_five_card_counts()` visits all `C(52, 5)` hands via
  `iter_five_card_hands()`; `monte_carlo_five_card_counts(n_deals, rng, *,
  batch_size=20_000)` raises `ValueError` for non-positive `n_deals` or
  `batch_size`.

### `poker_counts.py`

- `five_card_class_counts()` and `seven_card_class_counts()` call
  `hand_class_counts(n_cards)`, which decomposes by rank pattern
  (`iter_rank_patterns`, `suit_assignments`, `flush_assignments`,
  `class_without_flush`) and raises `AssertionError` if the classes do not
  sum to `C(52, n)`.
- `hand_class(hand)` classifies one concrete hand of at least five cards and
  raises `ValueError` for fewer cards, duplicates, or ids out of range; it
  returns a class name only, with no tie-breakers.
- `starting_hand_totals()` returns `classes`, `pair`, `suited`, `offsuit` and
  `combos`; constants `N_STARTING_COMBOS` and `N_STARTING_CLASSES`.

### `equity.py`

- `holdem_equity(hand_a, hand_b, *, board=())` returns an `EquityResult`
  (`wins`, `ties`, `losses`, `boards`, `equity`, a tie counting half) over every
  completion of up to five board cards. It raises `ValueError` for hands that
  are not two cards, a board over five cards, ids outside `[0, 52)`, or
  repeated cards. `preflop_equity(hand_a, hand_b)` returns the float.

### `blackjack_exact.py`

- `dealer_distribution(upcard, rules=None)` maps `17..21` and `BUST_TOTAL` (22)
  to probabilities. `upcard` is a rank index `0..12` over `2..A`; `rules` reads
  `decks` (default 6), `s17` (default `True`) and `infinite` (default `False`;
  `decks=0` also selects the infinite-deck limit). An out-of-range upcard raises
  `ValueError` (`rank_class`).
- `shoe_class_counts(decks)` raises `ValueError` for `decks <= 0`;
  `hand_total(values)` returns `(total, soft)` with an ace as `11`.
  `TOTAL_BUCKETS` and `DEFAULT_DECKS` are exported constants.

### `baccarat_exact.py`

- `outcome_probabilities(decks=8)` returns `player`, `banker`, `tie`;
  `shoe_value_counts(decks)` raises `ValueError` for `decks <= 0`.
- `edges(rules=None)` returns house edges for `banker`, `player`, `tie`; `rules`
  reads `decks` (8), `banker_commission` (0.05) and `tie_payout` (8.0). A
  positive edge favours the house.

## Checks

```bash
uv run pytest tests/validation/test_eval_card_ids.py -q
uv run pytest tests/validation/test_poker_counts.py \
    tests/validation/test_golden_poker_frequencies.py \
    tests/validation/test_holdem_equity.py -q
uv run pytest tests/validation/test_golden_baccarat.py \
    tests/validation/test_golden_blackjack.py -q
uv run pytest -m "not slow" -q                 # repository gate
uv run ruff check . && uv run mypy
```
