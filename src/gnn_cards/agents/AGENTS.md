# `gnn_cards.agents` — L4 strategy zoo

Read the repository [`AGENTS.md`](../../../AGENTS.md) and
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) first. This
file adds only module-local rules and API notes.

## Files

| File | Responsibility |
|---|---|
| `trivial.py` | `FirstLegalAgent`, `LastLegalAgent`, `FixedActionAgent` baselines |
| `random.py` | uniform-random legal action from the agent's own stream |
| `aif.py` | `DiscreteModel`, `ActiveInferenceAgent` (one-step and horizon EFE, Dirichlet learning), `DirichletLearner`, `ladder_status` |
| `registry.py` | name-addressed factories for the zoo |
| `neural.py` | `NeuralPolicyAgent` (`neural-rl`): masked eight-unit MLP policy, frozen packaged weights or REINFORCE training |
| `registered_gnn.py` | `RegisteredGNNAgent` (`gnn`): seat-aware adapter that builds the shipped GNN agent at `reset` |
| `rules/blackjack_basic.py` | six-deck S17 DAS LS chart plus the view reader |
| `rules/blackjack_counting.py` | Hi-Lo count, true count, bet ramp, index plays |
| `rules/baccarat.py` | fixed banker/player/tie wagers |
| `pimc.py`, `ismcts.py` | search agents: declarations only, not implemented |

## Local rules

1. **Information parity.** An agent reads the game only through its
   `Observation`. Anything beyond `obs.visible`/`obs.private` is a leak.
2. **No global randomness.** Every stochastic choice comes from the generator
   passed to `reset`, which the harness addresses per seat.
3. **Rule agents carry game knowledge by design.** The engine core must not, so
   hand totals, dealer upcards and baccarat sides live here.
4. **Declared budgets.** Every agent exposes a `ComputeBudget`; the harness
   measures decisions against it.
5. **Not implemented is a status.** `ladder_status()` reports every §8.3 rung as
   `implemented`, `partial` or `not-implemented`. Rung 6 (hierarchical) is named as
   missing; PIMC and ISMCTS are declarations that raise. Rung 5
   (`sophisticated=True`) is implemented: it branches on the observations the model
   predicts and recurses into the agent's own posterior updates, so it pays for
   information a future observation would reveal. `horizon=k` without
   `sophisticated=True` propagates the belief and samples no observations: it
   charges every plan the same continuation, so its ranking is decided by the first
   step alone, and it is exact enumeration under a node cap rather than MCTS.

## API notes

- `DiscreteModel(..., positional_actions=True)` indexes the action axis by the
  *position* of a legal action at this decision rather than by a fixed action
  name, which is the convention a declared GNN model's control axis uses;
  `action_names` then labels positions and `batch_act` refuses (its mask is over
  the model axis). Set by `gnn_cards.bench.flatten`.
- `DiscreteModel.build(...)` normalises the stochastic axes of `A`/`B`/`D`/`E`
  and validates shapes; direct construction requires them already normalised.
  `C` holds raw log preferences scaled by the agent's `beta`.
- `ActiveInferenceAgent(model, beta=, gamma=, epistemic=, deterministic=)` scores
  a legal action subset by `G = risk + ambiguity`, where `risk` is a KL
  divergence toward `softmax(beta * C)` and `ambiguity` is the expected entropy
  of the predicted observations. `epistemic=False` drops ambiguity: with a
  *soft* preference distribution the risk term is minimised by matching that
  distribution, so the ablation and the full score can rank differently (see
  `tests/agents/test_aif_agent.py`).
- Observation contract for the AIF agent: an integer `model_observation_index`
  in `obs.private` or `obs.visible`. The games lane owns the encoder that
  produces it.
- `ActiveInferenceAgent(..., horizon=1, sophisticated=False, learn_a=False,
  learn_b=False, prior_strength=1.0, max_plan_nodes=4096)`: `horizon > 1` scores
  each legal action by the sum of per-step EFE along its best continuation, with
  the belief propagated along the plan and `PlanTooLargeError` raised past the node
  cap. `sophisticated=True` replaces that continuation with the expectation over
  the observations the model predicts, taking the agent's own posterior after each
  observation, so the plan is conditioned on what the agent will learn; it is only
  consulted above one step, and it is exhaustive, so the cap binds sooner.
  `learn_a`/`learn_b` turn on `DirichletLearner`: counts start from a prior centred
  on the supplied model, updates weight states by the filtered belief, and the
  posterior means replace `A`/`B` from the next decision. Learning survives
  `reset()` (episodes reset beliefs, not knowledge); `forget()` returns to the
  prior. `batch_act` is one-step and stateless and raises for a horizon or a
  learner rather than pretending.
- Measured caveats worth knowing before quoting learning results: the likelihood
  update is exactly supervised under one-hot beliefs, and the transition update
  recovers the truth to within 0.036 when beliefs are sharp. Through the agent
  loop, a decided preference concentrates visits in one state and the sparsely
  visited transition column can move *away* from the truth (measured 0.200 ->
  0.366 for the sparse column against 0.200 -> 0.025 for the visited one in
  `tests/agents/test_aif_learning.py`). Learning inherits the policy.
- `neural.py`: `NeuralPolicyAgent(*, training_weights=None, evaluation_weights=None)`
  is a `FirstLegalAgent` named `neural-rl` with `ComputeBudget(wall_ms=25)`. It
  scores each enabled action with a one-hidden-layer tanh MLP (`HIDDEN = 8`
  units over `action_features` from `rules/decision.py`) and samples from the
  softmax with the generator passed to `reset`; a decision with one enabled
  action returns it without scoring. Passing both weight arguments raises
  `ValueError`, as does a weight vector whose shape is not `(WEIGHT_COUNT,)` or
  that is not finite. With neither, `reset` loads the packaged
  `checkpoints/decision_policies.json` and raises `ValueError` when the game has
  no entry, the table's seat count is not in the checkpoint, or its `updates` is
  below one. `evaluation_weights` are copied and read-only; `training_weights`
  enable REINFORCE in `end_episode(payoff)` (clipped payoff plus an observed
  progress bonus in Hanabi and Klondike, running baseline), and `updates` counts
  the episodes that moved the weights. `initial_weights(rng)` draws the
  starting vector from a normal with scale 0.25; `checkpoint_identity(game)`
  returns the checkpoint's `sha256`, `feature_version`, `training_seed`,
  `episodes`, `seat_counts` and `opponents`. `FEATURE_VERSION` is checked
  against the checkpoint schema on load.
- `registered_gnn.py`: `RegisteredGNNAgent()` takes no arguments and defers its
  binding to `reset(seat, game_info, rng)`, which builds
  `gnn_cards.aif.build_game_gnn_agent(game_info.name, seat=seat,
  players=game_info.n_players)`, resets it, and adopts its `compute_budget`.
  `act`, `observe`, `end_episode` and `batch_act` delegate, so the agent is only
  usable after `reset`. The registry builds it as `gnn`; benchmark rosters
  rotate it through seats without a per-seat constructor.
- Blackjack observation contract: `player_total` (int), `soft` (bool),
  `dealer_upcard` (2..11 or a rank letter), optional `pair_rank`. Pairs are
  played as pairs only when `pair_rank` is present.
- The blackjack chart's surrender cells are measured, not copied: the gaps
  between standing and the late-surrender baseline are in the module docstring
  and re-derived by `tests/agents/test_blackjack_chart.py` (marked `slow`). The
  cells whose answer changes with the variant are pinned by name in
  `tests/agents/test_blackjack_variant_cells.py` -- 26 cells, each with the
  multi-deck answer and a one-line reason, of which 8 disagreed before the chart
  repair (hard 12/13/14 against a dealer 7, soft 15 against 10/A, soft 16 against
  9/10/A) -- and the count assertions there keep the table from being quietly
  trimmed to a size that passes. A third repair of that class is measured and
  already in: the 4,4 pair row sat one dealer left (it split against a 4 and hit
  against a 6), which #46 fixed, and
  `tests/agents/test_blackjack_chart.py::test_the_pair_row_plays_four_fours_where_splitting_wins`
  pins the two changed cells by playing both arms on one assembled shoe so the
  gap is paired: split loses against a 4 by 3.9 standard errors and wins against
  a 6 by 5.1, with dealer 5 as the unchanged control (`uv run pytest
  tests/agents/test_blackjack_chart.py -m slow` prints the table). The golden
  record was rebuilt with it.

## Checks

```bash
uv run pytest tests/agents -q
uv run pytest tests/agents/test_aif_learning.py tests/agents/test_aif_planning.py -q  # ladder rungs 3-7
uv run pytest tests/agents/test_decision_strategies.py -q       # neural-rl determinism and masked training
uv run pytest tests/agents/test_blackjack_chart.py -m slow -s   # chart receipt
uv run ruff check . && uv run mypy
```
