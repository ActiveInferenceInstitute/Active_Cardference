# `gnn_cards.aif` — L5 GNN binding, derived A/B, renderers

Local rules and API notes for the GNN/AIF lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md),
[`docs/architecture.md`](../../../docs/architecture.md), and the handoff
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) (§9, §10.5,
Appendix B) first; this file adds only module-local detail.

## Files

| File | Responsibility | Status |
|---|---|---|
| `model.py` | `DerivedModel`: renderer-independent container, layout validation, policy table, conditioned priors | implemented |
| `derive_ab.py` | exact `A`/`B`/`C`/`D`/`E` for `kuhn` and `blackjack`, plus the `derive_model` dispatch to the Leduc and baccarat modules; `ModelDims`; opponent policies; shoes; `WAR_NON_MODEL_REASON` | implemented |
| `derive_leduc.py` | Leduc public betting machine: 51 states (24 decision), exact `A`/`B`/`C`/`D` derivation, opponent policy presets | implemented |
| `derive_baccarat.py` | exact eight-deck baccarat outcome distribution and the three-bet agent derivation | implemented |
| `render_numpy.py` | NumPy renderer that mirrors the pymdp 1.0.x equations exactly | implemented |
| `render_pymdp.py` | pymdp renderer (optional `aif` extra); x64 enabled before any array | implemented |
| `equivalence.py` | cross-renderer comparison required by handoff §9.4 | implemented |
| `gnn_binding.py` | `load_gnn_model`/`load_gnn_agent`, `GNNPOMDPAgent`, Appendix B `derive_ab` | implemented |
| `decision_models.py` | seat-relative categorical play profiles: `DecisionProfile`, `ControlProfile`, the observation and action codecs, `decision_model_from_spec`, `build_game_gnn_agent` | implemented |
| `seat_decision_profiles.py` | `SEAT_PLAY_PROFILES`: seat-relative play codecs for `kuhn`, `leduc`, `blackjack` and `baccarat` | implemented |
| `projected_decision_profiles.py` | `PROJECTED_PLAY_PROFILES`: information-set codecs for `draw5`, `holdem`, `uno`, `hearts`, `hanabi` and `klondike` | implemented |
| `learning.py` | opt-in Dirichlet fitting of a play profile's A and B: `ABParameterLearning`, `parameter_inventory`, terminal payoff bins, the checkpoint format | implemented |

## Local rules

1. **The NumPy renderer is the reference.** It has no optional dependencies and
   is pinned to pymdp 1.0.x semantics: single-factor models take the exact
   one-pass `softmax(log_likelihood + log_stable(prior))` update, multi-factor
   models run `num_iter` mean-field sweeps; expected free energy is
   `info_gain + utility` per timestep with `info_gain = H[qo] - E_qs[H(A)]` and
   `utility = qo . C`; the policy posterior is `softmax(gamma * neg_efe + log E)`.
   Any change here must keep `tests/aif/test_renderers.py::test_numpy_and_pymdp_renderers_agree`
   green.
2. **Keep backend imports lazy.** The upstream GNN distribution includes JAX
   and pymdp dependencies. Cardference's default inference uses NumPy.
   `render_pymdp` imports `pymdp` only when selected. CI requires the selected
   analytical and fixed-play equivalence cases to execute. Keep `pymdp`
   imports inside the optional backend.
3. **The document declares structure; the game module supplies numbers.**
   `derive_model(..., dims=...)` takes the declared factor/modality/control
   dimensions from the GNN document and refuses a contradiction with the game's
   template instead of silently reinterpreting it.
4. **Conditioned priors are declared, not implicit.** A model with an
   `initial_prior` hook (Kuhn's "condition on the observed card, no replacement",
   blackjack's "condition on the observed hand and upcard") is reached through
   `DerivedModel.prior_for(observations)`; renderers must call it rather than
   reading `D` directly, or the posterior is a mixture instead of an update.
5. **Every number has a command.** Tests record the command that produced each
   value; "not run" is a valid status. The blackjack expected-value checks
   enumerate independently in-file (`tests/aif/test_blackjack_sanity.py`) rather
   than reusing derivation helpers, so a shared bug cannot cancel out.
6. **`C` is a log-preference vector.** It is shape- and finiteness-checked, never
   normalized and never treated as a probability. Scaling `C` by `beta` scales
   only the pragmatic term: the epistemic term stays unscaled, which is why
   Bayes-optimal play appears at large `beta`, not at `beta = 1`.
7. **Learning is opt-in and never the default.** `build_game_gnn_agent` binds
   the declared arrays unless `learning` names `"a"`, `"b"` or `"ab"` (or a
   checkpoint supplies the mode). A learning variant uses the NumPy renderer
   and needs the source document's SHA-256; both conditions raise `ValueError`
   when unmet rather than degrading to the fixed profile.
8. **A fit never changes support.** Only supported cells of a column with more
   than one supported outcome receive counts. Structural zeros and
   deterministic columns keep their declared values, and a checkpoint whose
   support, fixed cells, or concentration means disagree with the declared
   model is refused.
9. **One model per episode.** Counts wait in a pending buffer until `finish`
   applies them at settlement; `reset` discards them. Do not apply a count
   mid-episode: the event log would no longer replay under a single model.
10. **Counts use seat-visible evidence only.** The inputs are the agent's own
   posteriors, its committed controls, and the seat's settled payoff category.
   Engine-side hidden state must not reach `record` or `finish`.

## API notes

### `model.py`

- `DerivedModel` is frozen; `readonly()` returns a copy with read-only arrays and
  `with_metadata(**items)` a copy with extra metadata.
- Layout: `A[m][o, *factor_dims[f] for f in a_dependencies[m]]`,
  `B[f][next, *factor_dims[g] for g in b_dependencies[f], action]`,
  `C[m][o]` (log-preferences), `D[f][s]`, `E[pi]` (both probability vectors).
  Every `B[f][..., u]` block and every `A[m]` column is column-stochastic.
- `policy_table(policy_len=None)` is the exact `pymdp.control.construct_policies`
  ordering: row-major product over `control_dims` repeated `policy_len` times,
  rightmost factor fastest. Do not re-derive the ordering elsewhere.
- `validate()` runs in `__post_init__`; `ModelValidationError` is a `ValueError`.
- `prior_for(observations)` / `has_conditioned_prior` are the only supported way
  to reach the model's initial belief.

### `derive_ab.py`

- `derive_model(game, seat, abstraction, *, opponent_policy=None, method="exact",
  n_samples=10**6, dims=None)` recognises the abstraction keys `beta` (≥ 0,
  default 1.0), `policy_len` (≥ 1, default 1), `shoe` (a `BlackjackShoe`, or
  `"infinite"`/`"eight_deck"` depending on the game) and `opponent` (a name or a
  game-specific opponent policy object).
  `method="mc"` raises `NotImplementedError`; it is never silently approximated.
  Games without a derivation raise `ValueError` naming the game; `war` raises
  `ValueError(WAR_NON_MODEL_REASON)` because it has no decision to model.
- Kuhn: factors `(3, 3, 6)`, modalities `(3, 3, 5)`, controls `(1, 1, 2)`.
  `KUHN_CARD_LABELS`, `KUHN_NODE_NAMES`, `KUHN_OUTCOME_VALUES` mirror
  `gnn_cards.games.kuhn`. The node factor is the coarse public node
  (`start`, `p1_check`, `p1_bet`, `p2_bet_after_check`, `terminal_fold`,
  `terminal_showdown`); the illegal action `(_P2_AFTER_CHECK, 0)` is a
  placeholder self-loop.
- Blackjack: factors `(30, 10, 8, 3)` = hand (hard 4..21, soft 12..21, bust,
  settled), upcard 2..A, dealer (`not_played`, 17..21, bust, settled), phase
  (`playing`, `settling`, `reported`); modalities `(30, 10, 5)` = hand, upcard,
  outcome; controls `(2, 1, 2, 2)`. Only the all-hit `(0, 0, 0, 0)` and all-stand
  `(1, 0, 1, 1)` rows are coherent; for `policy_len=2` the coherent policies are
  indices `(0, 7, 56, 63)` → (hit, hit), (hit, stand), (stand, hit), (stand, stand).
- The phase factor depends on the action sequence alone, and `A_m2` does not
  depend on the phase, so the mean-field EFE is exactly the expected payoff.
  Bust and settled hand states are absorbing, and the payoff is paid once, on the
  action that plays the dealer out or busts the hand.
- `BlackjackShoe(kind=...)`: `"infinite"` (default), `"peeked"`
  (`next_card`, `dealer_total`) and `"given"` (`card_distribution`,
  `dealer_distribution`, both over 17..21 and bust).
- Declared simplifications are in `model.metadata["simplifications"]`: S17, no
  double/split/insurance/surrender, no natural-blackjack bonus, no hole-card
  peek (a dealer ace is not an immediate 21).
- `derive_model` dispatches `"leduc"` and `"baccarat"` to the modules below and
  refuses `"war"` with `WAR_NON_MODEL_REASON`. An unknown game raises
  `ValueError("no derivation for game ...")`, never a default model.

### `derive_leduc.py`

- `LEDUC_STATES` is the full public betting machine as data: 51 states, of which
  24 are decision nodes, 16 folds, 7 showdowns, 3 round transitions and 1
  absorbing paid state. Every decision node's legal actions are a subset of
  `LEDUC_ACTIONS = ("fold", "call", "raise")`.
- `LEDUC_DIMS`: factors `(3, 3, 4, 51)` (own rank, opponent rank, board, public
  state), modalities `(3, 4, 4, 17)` (own card, opponent action, board, outcome),
  controls `(1, 1, 1, 3)` — only the public-state factor is controllable.
- `leduc_model(dims, *, policy, beta, policy_len)` derives the exact
  `A`/`B`/`C`/`D`; all four arguments are required (the document supplies
  `dims`, and the derivation defaults come from the document's declared horizon
  and beta) and the dims are validated against `LEDUC_DIMS`.
  `LeducOpponentPolicy` presets (`always_call`, `always_raise`,
  `fold_facing_a_bet`, ...) set the opponent's per-state action distribution;
  `resolve_leduc_policy(name_or_object)` resolves a name or returns an object.
- The payoff is paid once, at the absorbing `paid` state; the board factor is
  hidden until the round transition. The pragmatic EFE therefore equals the exact
  expected payoff of the policy under the declared opponent, verified to 4.4e-16
  by independent enumeration in `tests/aif/test_leduc_sanity.py`.

### `derive_baccarat.py`

- `baccarat_outcome_distribution(shoe="eight_deck")` returns the exact
  `(banker, player, tie)` probability of the resolved coup by full enumeration of
  the eight-deck drawing rules, including the third-card rule and natural 8/9.
  `resolve_baccarat_shoe(value)` validates the shoe argument.
- `BACCARAT_DIMS`: factors `(3, 3, 2)` (outcome, bet, phase), modality `(6,)`
  (settlement: ongoing, lose, push, banker/player/tie bet pays), controls
  `(1, 3, 1)` — only the bet factor is controllable. `BACCARAT_BETS =
  ("banker", "player", "tie")`; `BACCARAT_OUTCOMES` names the three results.
- `baccarat_model(dims, *, beta, policy_len, shoe="eight_deck")` derives the
  model (`dims`, `beta` and `policy_len` are required);
  `baccarat_edges(distribution=None)` returns the classical house edges as a
  plain mapping for tests and reports. Play is fixed by rule, so the decision the
  game offers is the bet placed before the deal.
- Declared abstraction: the bet is chosen before the deal and the settlement is
  observed once; there is no card-counting state and no mid-coup decision. The
  pragmatic EFE of each bet is exactly its classical expected value.

### `render_numpy.py`

- `NumPyRenderer(model, gamma=1.0, use_utility=True, use_states_info_gain=True,
  num_iter=16)`; `policies` is an `ndarray` property, everything else is a method.
- `infer_states(observations, prior=None)` uses `model.prior_for(observations)`
  when no prior is supplied; `empirical_prior(actions, qs)` is the
  `B[..., action]` push used between steps; `infer_policies(qs)` returns
  `(q_pi, neg_efe)`; `step_terms(qs, policy_index)` returns
  `(info_gain, utility)` summed over the rollout.
- `one_hot_observations` accepts a scalar index or an explicit distribution per
  modality; an out-of-range index raises `ValueError` (never wraps).
- `receipt(qs=None)` is the JSON-safe renderer record used in reports.

### `render_pymdp.py` and `equivalence.py`

- `enable_x64()` must run before any JAX array is created; `PymdpRenderer` calls
  it through `_require_pymdp()`. `pymdp_available()` catches broadly so a broken
  JAX install degrades to "not available" instead of an import error.
- `compare_backends(model, observations, ...)` and
  `compare_sequence(model, [(observations, previous_action), ...], ...)` return
  an `EquivalenceReport` (`ok`, `worst`, `to_json()`, `summarize()`);
  `assert_equivalent(report)` raises with the offending quantity named.
  Default tolerance `DEFAULT_TOLERANCE = 1e-6`; measured agreement is at float64
  noise level (~1e-15).

### `gnn_binding.py`

- `load_gnn_model(path, *, abstraction=None, opponent_policy=None, pin=None)` and
  `load_gnn_agent(path, game, backend="numpy", *, observation_encoder=None,
  action_map=None, pin=None, **renderer_options)`. Both raise `GNNBindingError`
  (a `RuntimeError`) for a document that does not bind; `pin` reads the document
  from a commit of its own repository.
- `GNNPOMDPAgent` implements `gnn_cards.api.Agent`: `compute_budget` is a plain
  attribute (the protocol declares it settable), `reset` clears the posterior and
  the decision history, `act` needs an `observation_encoder`, `choose_action`
  walks policies in posterior order and takes the first legal one, and
  `batch_act` decides sequentially because the model keeps a single posterior.
- `agent.receipt["document"]` is the document's `binding_receipt`, so an agent
  always carries the evidence of what it was rendered from.

### `decision_models.py` and the profile tables

- `game_play_profile(game)` returns the `DecisionProfile` from
  `SEAT_PLAY_PROFILES` or `PROJECTED_PLAY_PROFILES`; an unknown game raises
  `ValueError`. `profile_codec(game)` returns the
  `(observation_encoder, action_encoder)` pair the agent binds.
- Every play model has the same shape: factors `(3, 3)` (latent outlook,
  predicted consequence), modalities `(3, 3)` (context signal, predicted
  consequence), controls `(1, n_controls)` where `n_controls` is three evidence
  levels per semantic control. `PROFILE_VERSION` names the layout.
- `decision_model_from_spec(spec, *, policy_len=1)` reads the complete A–E
  arrays from the document's declared parameters and refuses a deck or control
  order that disagrees with the codec, or any `policy_len` other than `1`.
- `build_game_gnn_agent(game, *, seat, players=None, backend="numpy",
  learning=None, checkpoint=None, adapt_checkpoint=False,
  prior_strength=DEFAULT_PRIOR_STRENGTH, **renderer_options)` validates the
  seat count against the game declaration and returns a `GNNPOMDPAgent` whose
  receipt carries the document binding and the play profile. A checkpoint with
  `learning` unset takes its mode from the checkpoint; `"fixed"` with a
  checkpoint, `adapt_checkpoint` without one, and an unknown mode each raise
  `ValueError`.

### `learning.py`

- `LEARNING_MODES = ("fixed", "a", "b", "ab")`;
  `LEARNING_CHECKPOINT_VERSION` names the checkpoint schema and
  `DEFAULT_PRIOR_STRENGTH` scales the declared columns into initial
  concentrations.
- `terminal_payoff_bins(game)` and `terminal_payoff_index(game, payoff)` map a
  settled seat payoff to one of three declared consequence categories. Payoff
  sign is the default; `hearts`, `hanabi` and `klondike` declare their own
  bins. A non-finite payoff raises `ValueError`.
- `parameter_inventory(model, mode="fixed", *, adaptive=False)` partitions the
  stored A–E cells into fixed and learnable, counts independent simplex
  coordinates (`k - 1` per column with `k` supported outcomes), and reports
  `runtime_learnable_cells` as zero unless `adaptive`.
- `ABParameterLearning(model, *, game, document_sha256, mode, prior_strength,
  checkpoint=None, adapt_checkpoint=False)` owns the fit. `record(decision)`
  adds the likelihood count for modality 0 and, from the second decision on,
  the context-transition count; `finish(payoff)` adds the terminal count on
  the predicted-consequence factor, applies the pending counts, and returns
  the model for the next episode; `reset()` clears pending counts;
  `checkpoint()` serializes estimates, concentrations and update counters;
  `inventory()` is the bound `parameter_inventory`. Recording after `finish`
  without a `reset` raises `ValueError`.
- A loaded checkpoint is frozen (`adaptive` is false) unless
  `adapt_checkpoint=True`. The prior strength must be a finite normal float64;
  a checkpoint's own strength replaces the argument.
- `GNNPOMDPAgent` exposes `parameter_inventory()` and `learning_checkpoint()`,
  stamps each decision of an adaptive agent, and raises `GNNBindingError` when
  advice computed before an update or an episode change is committed.

## Checks

```bash
uv run pytest tests/aif -q                  # this lane
uv run pytest tests/aif/test_play_learning.py -q   # opt-in A/B fitting
uv run pytest -m "not slow" -q              # repository gate
uv run ruff check . && uv run mypy
uv run pytest tests/aif -q -k "pymdp"       # needs the 'aif' extra
uv run python scripts/validate_gnn_spec.py --spec src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md \
    --gnn-root <checkout> --python <checkout>/.venv/bin/python --json
uv run python scripts/validate_gnn_spec.py --spec src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md \
    --gnn-root <checkout> --python <checkout>/.venv/bin/python --json
uv run python scripts/validate_gnn_spec.py --spec src/gnn_cards/gnn/templates/baccarat_aif_p1.gnn.md \
    --gnn-root <checkout> --python <checkout>/.venv/bin/python --json
```

The pinned-parser conformance test (`tests/gnn_binding/test_multi_game_documents.py::test_pinned_parser_validates_every_agent_file`)
is parametrized over the Kuhn, blackjack, Leduc and baccarat documents and is
marked `gnn_runtime`; it skips unless `GNN_RUNTIME_PYTHON` or `GNN_ROOT` is
provisioned, and a skip is not a pass. CI provisions the pinned runtime before
that lane and rejects skips in its JUnit receipt. It also installs `aif` and
requires both pymdp equivalence tests to execute rather than skip.
