# `gnn_cards.engine` — L3 thin orchestrator, phase machine, legality, scoring

Local rules and API notes for the engine lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md),
[`docs/architecture.md`](../../../docs/architecture.md), and the handoff
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) (§5.6,
§7.1, §7.2) first; this file adds only module-local detail.

## Files

| File | Responsibility | Status |
|---|---|---|
| `hooks.py` | `GameHooks` protocol, `HOOK_METHODS`, and the `EngineError` hierarchy | implemented |
| `legal.py` | validated legal-action lookup, membership and mask helpers | implemented |
| `phases.py` | declarative `Phase` record and index-based `PhaseMachine` | implemented |
| `scoring.py` | payoff settlement with contract checks, digest and vector helpers | implemented |
| `replay.py` | state/log digests and replay of a recorded event log | implemented |
| `orchestrator.py` | `Orchestrator`: episode loop, streaming, batches, interactive episodes | implemented |

## Local rules

1. **No game knowledge in `engine/`.** Legality, setup, payoffs, observations and
   phase names come from the hook object the game supplies. The engine only
   validates what the hooks return.
2. **Hooks are pure.** `apply` and `auto_step` never mutate the incoming state
   and draw randomness only from the RNG the orchestrator passes in. Every hook
   result must be a `(State, events)` tuple (`Orchestrator._checked`).
3. **Contract violations are `HookContractError`.** A malformed hook answer
   (bad seat, non-`LegalActions`, missing or non-finite payoff, undeclared
   phase, wrong return type) fails loudly in the engine; it is never repaired.
4. **Streams are key-addressed.** Deck randomness is `CRNRegistry.deck(deal_id)`,
   in-game chance is `CRNRegistry.stream(deal_id, "chance")`, and each seat's
   agent stream is `CRNRegistry.agent(deal_id, seat)`. The same `deal_id`
   yields the same episode regardless of call order.
5. **Replay never re-draws.** Replay folds the logged after-images
   (`EventLog.replay`); it is independent of any RNG.
6. **Information stays projected.** Agents receive `hooks.observation(state,
   seat)`, never raw state; streamed events go through `event.projection`, and
   private bodies reach only their owner (`tests/engine/test_orchestrator.py`).
7. **Batches are sequential.** `play_batch` visits deal ids in order so corpora
   compare by identical deck orders; parallel execution belongs to
   `gnn_cards.parallel`.
8. **Layering.** This package imports `gnn_cards.api` and `gnn_cards.core`; it
   must not import `games`, `agents`, `aif` or `bench`.

## API notes

### `hooks.py`

- `GameHooks` is a `Protocol` with attributes `name`, `n_players` and methods
  `setup(state, rng, deal_id)`, `is_terminal(state)`, `actor(state)` (seat or
  `None` when the hook advances itself), `legal_actions(state, seat)`,
  `apply(state, seat, action, rng)`, `auto_step(state, rng)`,
  `payoffs(state)`, `observation(state, player)` and `phase(state)`.
- `HOOK_METHODS` lists the eight methods the orchestrator requires; `phase` is
  not among them and is read optionally (`_track_phase`).
- Errors: `EngineError` (a `RuntimeError`) with subclasses `HookContractError`,
  `IllegalActionError`, `EpisodeStepLimitError`, `ComputeBudgetError`.

### `legal.py`

- `legal_actions(state, seat, hooks)` raises `HookContractError` for a seat that
  is not a non-negative `int` (a `bool` is refused), for a seat at or past
  `state.n_players`, and for a hook answer that is not a `LegalActions`.
- `is_legal(action, legal)` honours `legal.mask`; `require_legal(action, legal,
  *, seat, phase=None)` returns the action or raises `IllegalActionError`.
- `action_names(legal)` returns the actions as strings; `mask_array(legal,
  actions)` projects `legal` onto a fixed vocabulary without renumbering it.

### `phases.py`

- `Phase` is a frozen dataclass: `name`, `actor`, `actions`, `ops`, `loop_until`,
  `hook`, `policy`, `cond`.
- `PhaseMachine(phases)` raises `ValueError` for an empty sequence or duplicate
  names; `PhaseMachine.from_records(records)` builds one from parsed `game.yaml`
  records and raises `HookContractError` for a record without `name`. The tokens
  `""`, `none`, `null`, `~` read as no value.
- `advance()` raises `StopIteration` on the last phase; `goto(name)` and
  `phase(name)` raise `KeyError` for an undeclared name; `begin(name)` resets
  and positions on `name` when it is declared.

### `scoring.py`

- `settle(state, hooks)` returns `dict[int, float]` for seats `0..n_players-1`
  and raises `HookContractError` for a missing seat, a non-finite value, or an
  unknown seat.
- `total`, `is_zero_sum(payoffs, *, tolerance=1e-9)`, `payoff_vector(payoffs,
  n_players)` and `payoff_digest(payoffs)` (SHA-256 over `seat:%.10f`).
  `is_zero_sum` and the `Payoffs` alias are not re-exported by the package.

### `replay.py`

- `LOG_KEY = "log"` is the `EpisodeResult.metadata` key for the serialized log.
- `log_text(result)` raises `EngineError` when the result carries no log;
  `replay_result(result, deck)` and `replay_log(text, deck)` return the final
  `State`; `replay_observation_history(text, player)` returns one seat's history.
- `state_digest(state)` and `log_digest(text)` are SHA-256 hex digests.

### `orchestrator.py`

- `Orchestrator(game, agents, seeds, *, hooks=None, record_log=True,
  record_seed=True, stream_events=True, perfect_recall=True,
  enforce_budget=False, max_steps=None)`. It requires one agent per seat
  (`ValueError`), a hook object with every `HOOK_METHODS` entry whose
  `n_players` and `name` match the game (`HookContractError`), and a usable
  deck (`EngineError`). `max_steps` falls back to the game's
  `params["max_steps"]`, then `DEFAULT_MAX_STEPS` (100,000).
- `play_episode(deal_id)`, `run_episode(deal_id)` (also returns state and
  `EventLog`), `play_batch(deal_ids)` (`BatchResult` with `payoff_totals` and
  `batch_digest`), `replay(result)`, `initial_state()`. A `deal_id` that is not
  a non-negative integer raises `EngineError`.
- Exceeding the step cap raises `EpisodeStepLimitError`; with `enforce_budget`,
  a decision slower than the agent's `compute_budget.wall_ms` raises
  `ComputeBudgetError`.
- `interactive_episode(deal_id, *, seat, pause_automatic=False)` returns an
  `InteractiveEpisode` generator that yields `EpisodeDecision` records for the
  selected seat and accepts the action via `send()`. With `pause_automatic`,
  each chance step pauses with the single legal action `"advance"`. Use one
  orchestrator per active episode.
- With `perfect_recall`, a decision whose observation carries no history gets the
  seat's projected log; `stream_events` sends projected events to each agent's
  optional `observe`.

## Checks

```bash
uv run pytest tests/engine -q                  # this lane
uv run pytest tests/games tests/bench -q       # hook contracts and the engine driver
uv run pytest -m "not slow" -q                 # repository gate
uv run ruff check . && uv run mypy
```
