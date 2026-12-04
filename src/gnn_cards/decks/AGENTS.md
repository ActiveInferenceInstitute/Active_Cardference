# `gnn_cards.decks` — deck schemas, composition recipes, and views

Local rules and API notes for the core-engine lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md) and
[`docs/architecture.md`](../../../docs/architecture.md) first; this file adds
only module-local detail.

## Files

| File | Responsibility |
|---|---|
| `*.yaml` | one deck per file: `attributes`, `composition`, optional `multiplicity`, loaded by `core/deck.py` |
| `views.py` | per-game views of a deck: rank orders, point values, suit colors |

## Local rules

1. **Decks describe cards; games describe what cards are worth.** A deck file
   declares attributes, domains, and composition — never point values, scoring,
   or game rules. Blackjack/baccarat/cribbage values and poker order live in
   `views.py` (classical card facts) or in `games/`/`eval/` (game scoring); the
   two must not drift, so a game table belongs in exactly one of them.
2. **Ids are fixed by the declared attribute order.** `product` enumerates
   rank-major; `filter` keeps the surviving order and renumbers densely. The
   published ids are asserted in `tests/core/test_deck_loader.py` and recorded
   in `docs/architecture.md` §5; never change a committed deck's ids without
   telling the other lanes.
3. **Views are indexed by card-type id**, never by instance id: they are
   `(n_types,)` read-only arrays, and a shoe (`repeat(D, n)`) keeps the same
   `n_types` types, so callers use `view[deck.type_of(instance)]`.
4. **Subsets are fine, nonsense is not.** A deck declaring only some classical
   labels is fine (`kuhn3`, `leduc6`: J/Q/K). A label outside a table raises
   `DeckViewError` naming the attribute and the value; pass `overrides=` for
   genuinely non-classical labels (jokers) and `colors=` for other suit domains.
5. **Deck files stay readable.** One deck per file, explicit domain order, a
   short comment where the composition is not obvious, and no new composition
   syntax without a loader change, a test, and an architecture §5 note.

## API notes (`views.py`)

- `blackjack_value(deck)` → `hard`/`soft`/`aces` arrays; `blackjack_total` and
  `BlackjackValues.total(counts)` are the only places an ace flexes.
- `baccarat_value`, `baccarat_total`, `baccarat_natural(total, n_cards=...)`; the
  third-card tableau is game policy, not a view.
- `poker_rank_order(deck, ace_low_allowed=True)` → `high` (ace 14) and `low`
  (ace 1, the A-5 wheel); hearts, war, and euchre comparisons use `high`.
- `cribbage_value` (fifteens), `cribbage_rank_order` (A = 1 .. K = 13),
  `suit_colors` (red/black, for klondike alternation).
- `rank_values(deck, mapping, overrides=...)` is the generic form of all of
  them; `card_counts(deck, card_ids)` builds the count vector the totals take.
- Every view is a pure function of the `DeckSpec`, returns read-only arrays,
  never mutates the deck, and raises `DeckViewError` (a `ValueError`) with the
  attribute and the offending value named.

## Checks

```bash
uv sync --locked --extra dev
uv run --extra dev pytest tests/core/test_views.py tests/core/test_deck_pins.py -q
uv run --extra dev pytest tests/core/test_deck.py tests/core/test_deck_loader.py -q
uv run ruff check . && uv run mypy
```

`tests/core/test_deck_pins.py` pins every committed deck (counts, landmark ids,
copies, one attribute distribution, view outputs, and the views that must raise)
and fails when a deck file is added without a pin — update its table whenever a
deck changes.
