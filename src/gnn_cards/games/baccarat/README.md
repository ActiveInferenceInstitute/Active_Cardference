# baccarat

Priority: P1. Fixed-rule baccarat (Punto Banco); exact edge validation.

## Rules as implemented

One episode is one coup from a freshly shuffled `repeat(french52,8)` shoe (416
cards, ten value classes). Every seat places one bet before the deal -- `banker`,
`player` or `tie` (`rules.BETS`) -- and that bet is the only decision the game
offers. The coup then deals player, banker, player, banker.

A two-card total of 8 or 9 is a natural and ends the coup. Otherwise the player
draws on 0..5 and stands on 6..7, and the banker draws on 0..2 always; on 3
unless the player's third card is an 8; on 4 against 2..7; on 5 against 4..7; on
6 against 6..7; and never on 7..9. When the player stood, the banker draws on
0..5. Totals are card values summed modulo ten, with ten and the face cards worth
0 and an ace 1 (`decks/views.baccarat_value`).

Settlement per unit staked: a banker win pays 0.95 (5 % commission), a player win
pays 1.00, a tie pays 8.00, and a tie pushes the banker and player bets.

Phases (`game.yaml` and `hooks.phases`): `bet` (each seat bets), `deal` (the hook
deals one card per step and resolves the tableau), `settle` (payoffs).

## Two paths, one rule set

`rules.py` is the fast path and the validation oracle's counterpart: pure rules,
no engine import. `hooks.py` is the engine path the orchestrator drives. The
tests play engine episodes and resolve the same shoes through the rule core, so
the two paths cannot disagree silently -- `tests/games/test_baccarat_game.py`
(named that way because pytest imports test modules by basename, and the AIF
lane's `tests/aif/test_baccarat.py` already holds the plain name).

## Numbers

The exact eight-deck edges, enumerated over the ten value classes -- no Monte
Carlo, about one second:

| bet | house edge | §11.5 target |
|---|---|---|
| banker | 1.0579 % | ~1.06 % |
| player | 1.2351 % | ~1.24 % |
| tie (8:1) | 14.3596 % | ~14.4 % |

Exact outcome probabilities: banker 0.458597, player 0.446247, tie 0.095156.

Two independent checks pin those numbers: the rules-driven enumeration equals the
independent analyzer `gnn_cards.eval.baccarat_exact` (probabilities and edges) to
1e-12, and the tableau is pinned cell by cell (10x10) against the analyzer's own
tableau. §11.5 publishes the tie edge to one decimal (14.4 %), so the record
checks it at 5e-4 while the banker and player edges are checked at 1e-4.

The golden record (`gnn_cards/validation/golden/baccarat.json`) carries the
enumeration, the tableau, the analyzer comparison, a worked coup, and an engine
receipt of 24 deals whose cards, payoffs and settlement indices are replayed
through the rule core:

```
PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.baccarat_golden          # write
PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.baccarat_golden --check  # rebuild and compare
PYTHONPATH=src uv run pytest tests/games/test_baccarat_game.py tests/validation/test_golden_baccarat.py -q
```

## AIF/GNN binding

`hooks.py` publishes `MODALITY_DIMS = (6,)`: the declared document
(`gnn_cards/gnn/templates/baccarat_aif_p1.gnn.md`) has one observation modality,
the settlement of the seat's own bet -- 0 ongoing (what the seat observes when it
places its bet, because the coup is unresolved), 1 lose, 2 push, 3 banker bet
pays, 4 player bet pays, 5 tie bet pays -- matching the document's `C_m0`.
`action_map` translates the model's control axis (banker, player, tie) by name
against the table the decision offers, so a reordering of either side cannot
silently change what an index means.
