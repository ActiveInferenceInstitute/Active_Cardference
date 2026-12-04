# kuhn

Priority: P0. Three-card Kuhn poker; exact equilibrium and active inference
clarity (handoff §11.9, §15.1).

Module API (kept stable for the orchestrator and the benchmark harness):

- `game.yaml` — flat declaration: `game: kuhn`, `deck: kuhn3`, `players: 2`,
  `phases: deal, play, settle`. Read by `gnn_cards.games.load_game` and by the
  benchmark harness, which digests the file into every receipt.
- `rules.py` — the rule core: the betting tree (`HISTORIES`, `DECISIONS`,
  `NEXT_NODE`, `TERMINAL_NODES`), `terminal_payoffs`, `outcome_index`,
  `play_out(cards, policy_zero, policy_one, ranks)`, `Line`, `KUHN_RULES`. No
  engine import; this is the fast path the golden record's numbers come from.
- `hooks.py` — `build_hooks(params)` returns `KuhnHooks`, the engine path; also
  exports `zones(deck, params)`, `phases(params)`, `observation_encoder`, and
  `action_map` for the AIF/GNN binding.
- `__init__.py` — re-exports the rule core plus `GAME_NAME`, `CARD_LABELS`,
  `TYPE_PRIOR` and `OUTCOME_ORDER`, the constants the GNN document
  `specs/kuhn_aif_p1.gnn.md` is checked against by `tests/test_gnn_spec.py`.

## Rules as implemented

1. `kuhn3` is `explicit(J, Q, K)`, one copy of each; the deck is shuffled, one
   card goes to each seat, and the third is never seen.
2. Both seats ante 1. There is a single bet of 1, so a called bet makes the stake
   2. The game is nine histories: four decision moments and five terminals.
3. Action names are the bench contract, and the index of an action is its
   position in the decision point's own table, so an index never shifts with the
   history:

   | node | history | seat | table |
   |---|---|---|---|
   | 0 | `()` | 0 | `pass` (check), `bet` |
   | 1 | `(pass,)` | 1 | `pass` (check), `bet` |
   | 2 | `(bet,)` | 1 | `fold`, `call` |
   | 4 | `(pass, bet)` | 0 | `fold`, `call` |

   Terminals: 3 `(pass, pass)`, 5 `(bet, fold)`, 6 `(bet, call)`,
   7 `(pass, bet, fold)`, 8 `(pass, bet, call)`.
4. Showdowns compare ranks in the deck's declared order (J < Q < K). A fold
   leaves the folder with the ante: the other seat wins 1. A called bet is a
   showdown for the whole stake: the winner takes 2.
5. The third card is never revealed, so a seat's information set is (own card,
   public history) and nothing else.

Payoffs: zero-sum, `+1`/`-1` for an ante and `+2`/`-2` for a called bet, from
seat 0's point of view. Phases: `deal`, `play`, `settle`.

## Two paths, one rule set

- The engine path (`hooks.py` through `gnn_cards.engine.orchestrator`) deals,
  asks the acting seat for an action, records an event log, and replays exactly.
  `tests/games/test_kuhn.py` drives it by hand along every line and compares it
  against the rule core on the same cards.
- The rule core (`play_out`) is the fast path: no events, no engine. The golden
  record's estimate and the profile sweep come from it.
- The AIF surface: `observation` carries `model_observation_index` (own card) and
  `model_observation_indices = [own card, opponent card, outcome]`, the three
  modalities of the GNN document. `observation_encoder` returns that list, and
  `action_map(action_indices)` decodes the policy's action axis against the
  current decision point's table — the engine asks for the legal actions and the
  observation before it asks for the action, so the context is exactly the
  current decision. `KuhnHooks.action_map_for(state)` is the pure variant for
  callers that hold a state.

## Measured numbers (§11.9)

Command (run from the repository root, after `uv sync --locked --extra dev`):

```
PYTHONPATH=src .venv/bin/python -m gnn_cards.validation.kuhn_golden \
    --seed 20261102 --samples 20000 --iterations 5000 \
    --out src/gnn_cards/validation/golden/kuhn.json
```

Recorded run, root seed 20261102, 20000 deals, PCG64DXSM:

- The independent oracle (`gnn_cards.validation.reference_solvers`, alternating
  CFR+ over the six deals, its own tree, no engine import) gives a game value of
  -0.0555555663 against the exact -1/18 = -0.0555555556, an absolute error of
  1.07e-08, with exploitability 2.769e-05 at 5000 iterations.
- Playing the oracle's average strategy through the rule core, one CRN stream per
  seat per deal, estimates the value at -0.05215 (standard error 0.00913, so
  0.37 standard errors from the exact value). Line distribution: 6638 check-check,
  4669 check-bet-fold, 2809 check-bet-call, 4228 bet-fold, 1656 bet-call.
- The engine check plays five deterministic profiles (first-legal versus
  first-legal, and preferred actions with a first-legal fallback) over ten deals
  each. They reach all five terminal lines, and the engine's payoffs and terminal
  node agree with the rule core's hand for hand.

The acceptance rules in the record are regression bounds on these numbers: the
oracle's distance from -1/18, its exploitability, three standard errors for the
estimate, and exact agreement between the two paths.

## References

- Kuhn (1950), A simplified two-person poker, *Contributions to the Theory of
  Games* 1, 97-103 — the game and its value.
- Neller & Lanctot (2013), An introduction to counterfactual regret minimization
  — the CFR+ schedule the oracle uses.
