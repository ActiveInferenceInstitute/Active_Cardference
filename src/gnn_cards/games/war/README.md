# war

Priority: P0. Perfect-information 2-player war; canonical throughput benchmark.

Module API (kept stable for the orchestrator and the benchmark harness):

- `game.yaml` — flat declaration: `game: war`, `deck: french52`, `players: 2`,
  `phases: deal, battle, settle`, `max_battles`. Read by `gnn_cards.games.load_game`
  and by the benchmark harness, which digests the file into every receipt.
- `rules.py` — the rule core: `play_out(piles, ranks, ...)`, `deal_piles`,
  `rank_keys`, `card_faces`, `WarOutcome`, `RULES`. No engine import; this is the
  oracle the golden record's numbers come from.
- `hooks.py` — `build_hooks(params)` returns `WarHooks`, the engine path; also
  exports `zones(deck, params)`, `phases(params)`, `observation_encoder`, and
  `action_map` for the AIF/GNN binding.

## Rules as implemented

1. 52 cards, one uniform shuffle, dealt alternately (seat 0 takes the first card
   off the top of the shoe, then seat 1, and so on) so each seat holds 26.
2. A battle flips the next card of each pile face up. Ranks compare in the deck's
   declared rank order, so the ace is high.
3. The higher rank takes the whole table and places it at the bottom of its pile,
   in play order (own card first, then the card it just took). This is the
   deterministic pickup order the record documents.
4. Equal ranks start a war: each seat adds three cards face down, then one face
   up; the higher decides, and a further tie repeats the war.
5. A seat that cannot complete a war (fewer than four cards) loses immediately.
   If both seats are short, the larger pile wins and equal piles draw.
6. A game that repeats a pre-battle position is a cycle: with a deterministic
   pickup order it never terminates. `play_out` detects that exactly and reports
   `reason="cycle"`; the engine path has no memory of positions, so it runs to
   `max_battles` and settles as a draw.

Payoffs: win `+1`, loss `-1`, and an undecided game (cap or draw) `0` for both.
Phases: `deal`, `battle` (repeated), `settle`.

## Two paths, one rule set

- The engine path (`hooks.py` through `gnn_cards.engine.orchestrator`) records an
  event log per battle, replays exactly, and is the correctness path.
  `tests/games/test_war.py` compares it deal by deal against the rule core: same
  battle count, same winner, same replayed state.
- The rule core (`play_out`) is the throughput and statistics path: no events, no
  engine, exact cycle detection. The golden record is built from it.

## Measured numbers (§11.6)

Command (run from the repository root, after `uv sync --locked --extra dev`):

```
PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.war_golden \
    --seed 20261102 --samples 5000 \
    --out src/gnn_cards/validation/golden/war.json
```

Recorded run, root seed 20261102, 5000 deals, PCG64DXSM: 1583 games ended by an
empty pile, 2888 by a seat unable to complete a war, and 529 (10.58%) are cycles
that never terminate. Battles of terminating games: min 11, mean 539.95, median
394, p90 1185, p99 2179, max 3875. Every cycle length in that sample is a
multiple of 52.

These are this rule set's own numbers, not a published table. The variant
analysed in the literature is the stochastic one (Ben-Naim & Krapivsky 2010);
Lakshtanov & Roshchina (2010) is the reference for finiteness questions. Both are
named in the record, and the acceptance rules there are regression bounds on our
numbers rather than literature comparisons.

## What the engine path does not do

- It does not detect cycles (see above).
- It does not ask any seat to act: `actor` is always `None`, so no observation
  ever becomes a decision. The AIF surface exists for uniformity:
  `observation_encoder` returns the seat's next-card rank (`0..12`, or
  `EMPTY_PILE_INDEX=13` for an empty pile) and `action_map` raises, because there
  is nothing to map.
