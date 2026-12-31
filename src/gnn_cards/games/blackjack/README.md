# blackjack

Priority: P0. Six-deck blackjack with the repository's ruleset: S17, peek on ten
or ace, double after split, late surrender, 3:2 naturals, up to four hands per
seat (handoff §11.4, §15.1).

Module API (kept stable for the orchestrator and the benchmark harness):

- `game.yaml` — flat declaration: `game: blackjack`, `deck: repeat(french52,6)`,
  `players: 2`, `phases: deal, play, settle`. Read by
  `gnn_cards.games.load_game` and by the benchmark harness, which digests the
  file into every receipt.
- `rules.py` — the rule core: `Hand`, `SettledHand`, `SeatResult`,
  `BlackjackRound`, `player_options`, `settle_hand`, `play_out`, `hand_total`,
  `hand_is_soft`, `dealer_value`, `dealer_upcard`, `dealer_hits`,
  `dealer_must_peek`, `BLACKJACK_RULES`. No engine import; this is the fast path
  the golden record's numbers come from.
- `hooks.py` — `build_hooks(params)` returns `BlackjackHooks`, the engine path;
  also exports `zones(deck, params)`, `phases(params)`, `observation_encoder`,
  `action_map`, `action_map_for`, `model_observation_index` and
  `model_observation_indices` for the AIF/GNN binding.
- `__init__.py` — re-exports both surfaces plus `GAME_NAME`.

## Rules as implemented

1. The shoe is the expression `repeat(french52, 6)`: 52 types, 312 instances,
   contiguous ids 0..311, `type_of(instance) = instance % 52`. There is no
   blackjack deck file, and the shoe is never counted down in the rules.
2. Two cards each to every seat, then the dealer's upcard, then the hole card,
   dealt round robin. The dealer peeks when the upcard is an ace or a ten-value
   card; a dealer natural ends the round at once and all bets except a seat
   natural are lost.
3. Actions are `hit`, `stand`, `double`, `split`, `surrender`, and
   `ACTION_ORDER` is their canonical order. The options a hand is offered are
   always a subsequence of that order: a natural, a busted hand and a split ace
   offer `stand` alone, so a policy always has something to return; `double`
   needs exactly two cards (double after split is implicitly allowed); `split`
   needs two cards, fewer than four hands and two cards of equal shown value, so
   a ten and a jack split; `surrender` needs the seat's first hand, two cards and
   no earlier split.
4. Splitting moves the pair's second card into the seat's next free hand, deals
   one card to each and re-asks the same hand, so a hand can split again. A split
   ace gets one card and no further decisions. A doubled hand takes exactly one
   card.
5. The dealer stands on all seventeens and draws only while some hand is neither
   busted nor surrendered. A hand is compared by total, with every natural
   settling at 3:2 against a non-natural dealer; equal totals push.

Payoffs: per hand, from the seat's point of view, so the seats are settled
against the house rather than against each other. A natural pays +1.5, a win
+1 or +2 according to the stake, a push 0, a loss the negative stake, a bust the
negative stake, and a late surrender -0.5. Phases: `deal`, `play`, `settle`.

## Two paths, one rule set

- The engine path (`hooks.py` through `gnn_cards.engine.orchestrator`) deals from
  the shoe's bottom in the same order the rule core reads a shuffled shoe, tracks
  one slot per (seat, hand) as `slot = seat * 4 + hand` with `LIVE`, `STOOD`,
  `DOUBLED`, `SURRENDERED` or `FINISHED` status, reveals the hole card as its own
  event, and draws for the dealer one card per auto step.
- The rule core (`play_out`) is the fast path: no events, no engine, one policy
  object per seat called with `(seat, hand index, hand, upcard value, options)`.
- `tests/games/test_blackjack.py` drives both paths with the same policy objects
  over five profiles and twenty-four seeded deals and compares every seat's
  hands, the dealer's hand, the payoff and the decision count. That comparison
  found a real defect: the hooks used to put a split hand's new slot beside the
  hand that split it, while the rule core appends it after the seat's existing
  hands, so a hand that split twice scrambled the shoe order and settled
  different cards (a seat payoff off by two units on some deals) without raising
  anything. The new hand now takes the seat's next free slot.
- The AIF surface: `private` carries `player_total`, `soft`, `dealer_upcard` and
  an optional `pair_rank`, present exactly while the hand's total is 21 or less,
  plus `model_observation_index` and `model_observation_indices =
  [hand, upcard, outcome]` over the declared blackjack document's three
  modalities: the hand factor (hard 4..21, soft 12..21, bust = 28, settled = 29),
  the upcard (2..A) and the outcome (ongoing, win, lose, push, neutral). The
  joint index is row-major over 30 x 10 x 5 = **1500** states, and a decision
  observation is `[hand, upcard, 0]`; a settled round reports win/lose/push.
  `pair_rank` stays in `private` as the agents lane's view key but is not a model
  modality: the declared model has no pair factor and only hit/stand controls.
  `observation_encoder` refuses a list of the wrong length or a value outside its
  modality. `action_map` decodes the policy's action axis against the current
  decision point's table (the last entry, `ACTION_AXIS = -1`; an index never
  shifts with the history), and `BlackjackHooks.action_map_for(state)` is the
  pure variant.
- The Hi-Lo view supplies `known_card_values` to the acting seat. Each
  visible card contributes once, including cards moved between split hands.
  The public shoe depth gives `decks_remaining`. Dealer hole cards and other
  seats' private cards stay outside the count while hidden.

## Measured numbers (§11.4)

Command (run from the repository root, after `uv sync --locked --extra dev`),
with the record's committed run recorded in `validation/golden/blackjack.json`
(sha256 `812d2a9d7fc2878c16b9e693a795d6ac6f98d97d7ba5a43367def8007f621645`):

```
PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.blackjack_golden \
    --seed 20261102 --samples 1000000 \
    --out src/gnn_cards/validation/golden/blackjack.json
```

All seven acceptance rules pass in the committed record, and a separate
`--seed 20261102 --samples 1000000 --check` rebuild reports `dealer matches,
estimate matches, counting matches, example matches, rules matches`.

- The dealer's final-total distribution by upcard, exactly, for the
  infinite-deck model, the six-deck shoe and the single-deck game
  (`eval/blackjack_exact.py`'s DPs). The classical published S17 bust table is
  the **single-deck** one: the maximum absolute difference is 0.000146 against
  single deck, 0.012496 against the infinite-deck limit and 0.010494 against the
  six-deck shoe. The record keeps the published digits unchanged, stores all
  three computed models, and sets `published_model = single_deck` to mark which
  one the acceptance check compares against.
- The basic-strategy house edge for this ruleset, measured on the rule core with
  the agents lane's chart: **−0.4488 %** ± 0.1143 % (95 % CI −0.6728 % to
  −0.2247 %) over 1,000,000 rounds, **z = −0.43** against the published −0.4 %.
  Win/loss/push rates 0.4235/0.4917/0.0848, surrender rate 0.0448. The chart the
  number depends on was repaired three times, in three change sets. First the hard 12–14
  vs dealer 7 cells were made to hit and the surrender test was moved after the
  soft/hard branch, without which the same run measured −1.2367 % ± 0.1141 %.
  Then the 4,4 pair row, which split against a 4 and hit against a 6, was
  measured on paired shoes and corrected (#46), moving this figure from
  −0.4548 % to −0.4612 %; the record was rebuilt with it. Last, hard 15 against
  a dealer ace, which surrendered, was measured on paired shoes and made to hit
  (#43): under S17 with the dealer's peek, hitting beats the −0.5 surrender by
  0.009 to 0.020 units per hand depending on the composition, which moved the
  figure to the −0.4488 % above and the surrender rate from 0.0486 to 0.0448;
  the record was rebuilt again. The
  500,000-round run taken after the first repair and before the second measured
  −0.4706 % ± 0.1614 %; its interval overlaps this one and both sit inside the
  published band.
- A Hi-Lo true-count slope of **+0.6141 %** ± 0.0483 % per true count (95 % CI
  +0.5195 % to +0.7088 %) over the same million rounds, against the classical
  ≈ +0.5 %.
- The engine-versus-core comparison described above (5 profiles x 24 deals,
  exact agreement).
- The ≥ 10^9-round house-edge run is recorded as `not_run` with its exact command
  and reason (about 0.22 ms per round, on the order of days).
- `--check`, which rebuilds the record from its own seed and sample and compares
  it against the committed file.

Cards in the record are symbolic (`{"rank": "A", "suit": "s"}`), never bare ids.

## References

- Griffin (1999), The Theory of Blackjack — the dealer distributions and the
  basic-strategy edge ranges the record's acceptance rules are drawn from.
- Baldwin et al. (1956) and Thorp (1962/1966) — the counting scales and the
  ten-count the Hi-Lo measurement is compared against.
