# leduc

Priority: P0. Leduc Hold'em: the two-round betting game whose exploitability
falls under CFR+ (handoff §11.9, §15.1).

Module API (kept stable for the orchestrator and the benchmark harness):

- `game.yaml` — flat declaration: `game: leduc`, `deck: leduc6`, `players: 2`,
  `phases: deal, play, settle`. Read by `gnn_cards.games.load_game` and by the
  benchmark harness, which digests the file into every receipt.
- `rules.py` — the rule core: the betting tree (`NODES`, `SUCCESSORS`,
  `NODE_INDEX`, `TERMINAL`), `terminal_payoffs`, `play_out(cards, board, policy_zero,
  policy_one, ranks)`, `Line`, `LEDUC_RULES`. No engine import; this is the fast
  path the golden record's numbers come from.
- `hooks.py` — `build_hooks(params)` returns `LeducHooks`, the engine path; also
  exports `zones(deck, params)`, `phases(params)`, `observation_encoder`,
  `action_map`, and `model_observation_index` for the AIF/GNN binding.
- `__init__.py` — re-exports both surfaces plus `GAME_NAME`.

## Rules as implemented

1. `leduc6` is `explicit(J, J, Q, Q, K, K)`, two copies of each rank, so instance
   ids are copy-major: 0 J, 1 Q, 2 K, 3 J, 4 Q, 5 K, and `type_of(instance)` is
   `instance % 3`. Each seat gets one private card, one board card is dealt face
   down, and the board is turned face up when the first betting round ends.
2. Both seats ante 1. A bet or raise is 2 in round 1 and 4 in round 2, and a
   round allows at most two raises counting the opening bet. Eight chips
   separate the round-1 paths: `cc` and `rc` end with 1 each, `crc`, `rrc` and
   `crrc` with 3 each.
3. Action names are the bench contract, and the index of an action is its
   position in the decision point's own table, so an index never shifts with the
   history. Facing no bet the table is `check`, `bet`; facing a bet it is
   `fold`, `call`, `raise`; a round that has spent its raises offers `fold`,
   `call`. `fold` is illegal when there is nothing to call.
4. The tree is built, not written out: the two rounds share one betting
   structure, so the builder walks the rules once and the round-2 nodes hang off
   the five round-1 endings. It has 85 nodes: 36 decisions, 24 folds and 25
   showdowns, with 84 successors. `NODE_INDEX[(round, path, history)]` is a
   node's public identity, and `symbols(...)` spells a history in the oracle's
   one-letter alphabet (`f`, `c`, `r`).
5. A showdown compares pairs first (a card matching the board beats any high
   card) and then ranks in the deck's declared order; two equal ranks push. A
   fold leaves the folder with its own contribution: the other seat wins that
   much.

Payoffs: zero-sum, from seat 0's point of view. A round-1 fold after `rc` is
`+1`/`-1`; a called round-1 bet is a showdown for 3 each (`±3`); a round-2 bet
and call is `±7`. Phases: `deal`, `play`, `settle`.

## Two paths, one rule set

- The engine path (`hooks.py` through `gnn_cards.engine.orchestrator`) deals,
  asks the acting seat for an action, records the node counter and the board
  reveal as its own event, and replays exactly.
  `tests/games/test_leduc.py` drives it along every line and compares it against
  the rule core on the same deals.
- The rule core (`play_out`) is the fast path: no events, no engine. The golden
  record's estimate comes from it.
- The AIF surface follows the declared document
  `gnn_cards/gnn/templates/leduc_aif_p1.gnn.md`: four observation modalities,
  `MODALITY_DIMS = (3, 4, 4, 17)` — own card, opponent action, board, outcome.
  `observation` carries `model_observation_indices`, one entry per modality in
  that order, and `model_observation_index`, the joint row-major index with the
  rightmost axis fastest:
  `((own * 4 + opponent_action) * 4 + board) * 17 + outcome`.
  - Own card is the deck's declared rank index (`J=0, Q=1, K=2`).
  - Opponent action is the document's `o_m1`: `0` none, `1` fold, `2`
    check-or-call, `3` bet-or-raise. `fold` appears on the public states where
    this seat's opponent folded; every other state carries `none`.
  - Board is the document's `o_m2`: `none=0, J=1, Q=2, K=3`, so a face-down
    board is `0` and a revealed rank is its index plus one.
  - Outcome is the document's `o_m3`: `0` ongoing, `1` split pot, `2` neutral
    after payment, then the paid-out payoffs in `C_m3` order (`3` is `-1`,
    `4` is `+1`, through `16` is `+13`).

  `observation_encoder` returns that list and refuses a list of the wrong length
  or a value outside its modality, so a renderer cannot silently truncate or
  misread the observation. `action_map(action_indices)` translates the model's
  control axis — `fold`, `call`, `raise` — into the current engine action by
  *meaning*, never by position: `call` is `check` with nothing to call and
  `call` facing a bet, `raise` is `bet` with nothing to call and `raise` facing
  a bet. An action the current table does not offer is returned under its engine
  name for the caller to mask. The engine asks for the legal actions and the
  observation before the action, so the context is exactly the current decision;
  `LeducHooks.action_map_for(state)` is the pure variant for callers that hold a
  state.

## Measured numbers (§11.9)

Command (run from the repository root, after `uv sync --locked --extra dev`):

```
PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.leduc_golden \
    --seed 20261102 --samples 20000 --iterations 2000 \
    --out src/gnn_cards/validation/golden/leduc.json
```

Recorded run, root seed 20261102, 20000 deals, PCG64DXSM, about 26 s:

- The independent oracle (`gnn_cards.validation.reference_solvers`, alternating
  CFR+ with exact chance enumeration over the 120 deals, its own tree, no engine
  import) reaches a value of **-0.0856027288** with exploitability
  **8.379e-05** at 2000 iterations. The per-iteration value trace has a span of
  2.6e-05 over its last tenth, and the value agrees to four decimals with the
  roughly -0.0856 quoted for Leduc's first player in the CFR literature.
- Playing that average strategy through the rule core, one CRN stream per seat
  per deal, estimates the value at -0.035 (standard error 0.024518, so 2.06
  standard errors from the oracle's value; two 100000-deal reruns on seeds
  20261102 and 7 sit 1.19 and 0.97 standard errors away, so the gap at 20000
  deals is sampling noise, not an offset). Endings: 12433 folds (8104 in round 1,
  4329 in round 2), 7567 showdowns of which 1667 had a paired hand, 2962 ties.
- The engine check plays five deterministic profiles over eight deals each
  (first-legal versus first-legal, and preferred actions with a first-legal
  fallback). They reach five terminal nodes, the engine's payoffs and terminal
  node agree with the rule core's hand for hand, and the board is face up exactly
  when the hand reached round 2.

The acceptance rules in the record are regression bounds on these numbers: the
oracle's exploitability, the flatness of its value trace, three standard errors
for the estimate, exact agreement between the two paths, and the reveal rule.
`--check` rebuilds and compares `summary`, `example`, `oracle` and
`engine_check` against the committed file.

## References

- Southey et al. (2005), Bayes' bluff: opponent modelling in poker, UAI 2005 —
  the Leduc benchmark.
- Neller & Lanctot (2013), An introduction to counterfactual regret
  minimization — the CFR+ schedule the oracle uses.
