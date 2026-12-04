# `gnn_cards.games` — L3 game rule modules

Local rules and API notes for the games lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md), [`docs/architecture.md`](../../../docs/architecture.md),
and [`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) §7 and
§15 first; this file adds only module-local detail.

## Files

| File | Responsibility |
|---|---|
| `__init__.py` | `GAME_REGISTRY`, `available_games()`, and the loader re-exports |
| `loader.py` | `load_game(name, *, games_root=None, players=None)` → `LoadedGame` (deck, zones, phases, hooks, digest) |
| `decode.py` | deck-backed card decoding: `card_attributes`, `card_faces`, `rank_index`, `rank_keys` |
| `<game>/game.yaml` | the game's flat declaration; `game` must equal the registry key |
| `<game>/hooks.py` | `build_hooks(params)`, optional `zones(deck, params)` and `phases(params)`, plus the AIF surface |
| `<game>/rules.py` | the rule core: pure rules, no engine import, the validation oracle |
| `<game>/README.md` | rules as implemented, payoffs, phases, and the command that produced each recorded number |

## Local rules

1. **`game.yaml` stays flat `key: value`.** The benchmark harness reads and
   digests the same file with a reader that rejects nested blocks, so a game's
   static metadata is declared and its *rules are code*. Do not move rules into
   the declaration to avoid Python; move them into `hooks.py`/`rules.py`.
2. **The declared name must equal the registry key**, and any declared
   `phases: a, b, c` must equal the module's phase records in order. The loader
   checks both, so the file and the code cannot drift.
3. **`hooks.py` exports, in this order of importance:** `build_hooks(params)` →
   hook object satisfying `gnn_cards.engine.hooks.GameHooks`; `zones(deck, params)`
   → `tuple[Zone, ...]`; `phases(params)` → `tuple[Phase, ...]`;
   `observation_encoder(obs, legal)` and `action_map(action_indices)` for the AIF
   binding. `load_game` validates the first three; the bench CLI fails early with
   exit 2 naming the last two when a game cannot serve the AIF rung.
4. **Two paths per game.** `hooks.py` is the correctness path (events, replay,
   one engine step per decision or battle); `rules.py` is the fast path the
   validation and throughput numbers come from, and it must not import the
   engine. A game whose two paths disagree is worse than a game that is slow:
   `tests/games/` compares them on the same deals.
5. **No deck knowledge in `games/`.** Rank order, suit, card labels and per-card
   values come from the deck's declared attributes (`DeckSpec.view`,
   `DeckSpec.card_labels`) or from `gnn_cards.decks.views` once the shared views
   land. Never hardcode a rank table, a blackjack value table, or a baccarat
   total here: those are views, not rules.
6. **Records use symbolic cards.** A receipt, golden record, or worked example
   names `{"rank": "A", "suit": "s"}`, never a bare integer id.
   `decode.card_faces` decodes instances through `DeckSpec.card_attributes`.
7. **The observation contract is one key or a declared list.** An AIF-bindable
   game puts either an integer `model_observation_index` or a list
   `model_observation_indices` in `Observation.private` or `.visible`, and
   `observation_encoder` reads exactly that key. A list game declares its
   modalities in a module-level `MODALITY_DIMS` and the encoder refuses a list
   whose length or values fall outside those axes, so a renderer cannot silently
   truncate the observation. `action_map` maps a policy's action indices to a
   game action; a game whose model control axis differs from its engine tables
   translates by meaning and documents the mapping. A game with no decisions
   raises `HookContractError` from both rather than inventing an action.
   `tests/games/test_observation_contracts.py` asserts every published contract
   against its declared document, so the two cannot drift apart again.
8. **No shared `tests/conftest.py`.** Game tests live in `tests/games/`, one file
   per game, with a `NoDecisionAgent`-style stub where a seat must never act.
   Test module basenames must be unique across `tests/`: the repository sets no
   import-mode override, pytest imports test modules by basename, and two files
   called `test_baccarat.py` in different lanes cannot both be collected in one
   run. If the plain name is taken, use a unique one and say why in the file.

## API notes

- `load_game(name, *, games_root=None, players=None)` resolves the registry entry, reads the flat
  declaration, checks it against the module, loads the deck, builds zones and
  phases from the game module, resolves the hooks object, and returns
  `LoadedGame` with `source` and `digest` for receipts. Failures raise
  `UnknownGameError` (not registered) or `GameLoadError` (anything else), and the
  messages name the file and line.
- `LoadedGame` satisfies `api.GameSpec` and also carries `spec` (the `DeckSpec`),
  `rules`, `zones`, `phases`, `hooks`. The orchestrator accepts it directly:
  `Orchestrator(load_game("war"), agents, seeds)`.
- `bench/game_spec.py::load_game_spec` uses the shared `load_game` path and
  forwards both `games_root` and `players` so a match receipt binds the selected
  declaration. `read_game_metadata` remains available for callers that need
  only the flat declaration.
- `decode.py` is the one import for card decoding; it restates no id
  convention, rank order or label. `card_attributes(deck, instance)` returns the
  declared attribute values of one physical instance as strings, and
  `card_faces(deck, instances)` does so for a sequence, in order.
  `rank_index(deck, instance, *, attribute="rank")` returns the position of the
  instance's label in that attribute's declared domain and raises `KeyError`
  naming the deck when the attribute is not declared. `rank_keys(deck, *,
  attribute="rank")` maps every instance id the deck contains to that index, in
  ascending id order. Ids need not be contiguous (`uno108` runs to 215 for 108
  cards), so a game must iterate this map rather than `range(n_instances)`. An id
  the deck does not contain raises from `DeckSpec` (`ValueError` or `KeyError`)
  instead of decoding a neighbouring card; `tests/games/test_decode.py` pins both.
- **Core zone/op conventions that bite game authors** (learned the hard way in
  War): for a stack the core's `top` is the *last* element and `move` appends to
  the destination's end. A pile played from one end and collected at the other is
  therefore a FIFO queue: take the next card with `where="bottom"` (index 0), and
  collect with a plain `move` into the pile, which appends at the end.
- Phase tracking: `phase(state)` must return a name declared in the machine, or
  the orchestrator raises `HookContractError`.

## Checks

```bash
uv run pytest tests/games tests/validation -q
uv run pytest tests/games/test_decode.py -q   # sparse-id decks and decoding errors
uv run pytest -m "not slow" -q
uv run ruff check . && uv run mypy
```
