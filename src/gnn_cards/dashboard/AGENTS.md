# `gnn_cards.dashboard` — loopback table, model inspector, evidence views

Local rules and API notes for the dashboard lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md) and
[`docs/architecture.md`](../../../docs/architecture.md) first. The user-facing
behaviour and the endpoint list live in
[`docs/dashboard.md`](../../../docs/dashboard.md), and the visual and layout
rules live in [`DESIGN.md`](DESIGN.md); this file covers the Python modules and
the files under `web/` and does not repeat either document.

## Files

| File | Responsibility | Status |
|---|---|---|
| `__main__.py` | `python -m gnn_cards.dashboard`: stdlib HTTP server, request validation, response headers | implemented |
| `session.py` | `TableStore` and `TableSession`: bounded in-memory tables over the engine's interactive episodes; `TableError` | implemented |
| `presentation.py` | `faces` and `table_view`: format one seat's `Observation` into panels, facts and result text | implemented |
| `live_inference.py` | `decision_view`: serialize the human seat's GNN decision (prior, posterior, candidate policies) | implemented |
| `strategy.py` | `PokerHeuristic`: visible-card agent for the `heuristic` strategy | implemented |
| `model_inspection.py` | byte-locked read-only inspection of shipped GNN documents and their tensors | implemented |
| `evidence.py` | typed measurement and plot views over the committed golden records | implemented |
| `web/index.html` | page shell with the Play table, GNN models and Methods & results tabs | static asset |
| `web/table.css`, `web/table.js` | felt palette and the play view (catalog, start, act) | static asset |
| `web/lab.css`, `web/lab.js` | the models and methods views (model list, tensors, evidence) | static asset |

## Local rules

1. **Loopback only.** `TableServer` binds `("127.0.0.1", port)` and nothing
   else; `main` rejects a port outside 0..65535.
2. **Every request checks `Host`.** Only `127.0.0.1:<port>` and
   `localhost:<port>` pass; anything else is a `TableError` with status 403.
3. **Mutations require same origin.** A `POST` must carry
   `Origin: http://<Host>` and a single JSON object body: `application/json`,
   one decimal `Content-Length` of at most `_BODY_LIMIT` (4096; larger is 413),
   no `Transfer-Encoding`. Field types are checked exactly (`type(x) is int`),
   so a boolean is not an integer, and unknown keys are refused.
4. **Only exact paths are served.** Static files are the five names in
   `_STATIC`, read from the package's `web/` directory; model routes must match
   `_MODEL_ROUTE`. Responses carry `Cache-Control: no-store`, `nosniff`,
   `Referrer-Policy: no-referrer` and the `_CSP` policy, which allows only
   same-origin scripts, styles, images and connections. Web assets therefore use
   no inline script, inline style or foreign origin.
5. **The browser gets a seat projection, never engine state.** Only
   `TableSession.snapshot()` crosses HTTP, built from the seat's `Observation`.
   `tests/dashboard/test_dashboard.py` asserts that keys such as `seed`,
   `deck_order`, `events`, `log`, `state`, `zones`, `private` and `history` never
   appear. Opponents' beliefs stay in their own seats; only the human seat's
   decision analysis is serialized.
6. **Moves are validated against the revision.** A stale `revision` is a 409
   that returns the current table, an unavailable action is a 400, and a batch
   (`steps` from 1 to `_MAX_BATCH`) is allowed only at an automatic decision.
7. **Sessions are bounded and in memory.** `_MAX_SESSIONS` tables, each expiring
   after `_SESSION_SECONDS` of inactivity and pruned lazily on table requests;
   a full store answers 503 unless the request replaces an existing table.
   Nothing is written to disk and request data is never logged
   (`log_message` is a no-op).
8. **Errors are safe and typed.** User-readable failures are `TableError`.
   Unexpected failures become a fixed message with status 500 and only the
   exception type goes to stderr.
9. **Inspected documents are byte-locked.** `model_inspection` reads a document
   only when its SHA-256 equals the digest in `_DOCUMENTS` (research models) or
   `play_document_hashes()` (play models) and it is at most 64 KiB. Updating a
   shipped document means updating its digest and re-running the pinned-parser
   conformance gate.
10. **Evidence is read, never computed.** `build_evidence` parses the committed
    records through `gnn_cards.validation.golden.record_path`, rejects non-finite
    JSON numbers, runs no simulation, and raises `EvidenceError` for an
    unreadable or malformed record. A record's schema and its view change
    together (see [`../validation/AGENTS.md`](../validation/AGENTS.md)).

## API notes

### `__main__.py`

- `TableServer(port, store=None)` is an `HTTPServer` holding a `TableStore`
  (`.store`); `TableHandler` implements `do_GET` and `do_POST`. `main(argv=None)`
  takes `--port` (default 8765, `0` picks a free port), prints the loopback URL
  and returns `0`.
- `POST /api/start` answers 201 and `POST /api/act` answers 200. A missing
  route is 404. A model or tensor the inspector does not know is a 404
  (`UnknownModelError`/`UnknownTensorError`); an `OSError`, `RuntimeError` or
  `ValueError` while reading is a 500.
- `/api/start` fields: `game`, `strategy`, optional `replaces`, `players`,
  `seat`, `roster`, `advisor`. `/api/act` fields: `id`, `revision`, `action` (string or
  integer), optional `steps`.

### `session.py`

- `TableError(message, *, status=400, table=None)` is a `ValueError`; `status`
  is the HTTP code and `table` the current snapshot on a 409.
- `TableStore(*, seed=None, catalog=None)` builds the catalog once;
  `metadata()` returns games, decks and strategies;
  `start(game, strategy, replaces=None, *, players=None, seat=None,
  roster=None, advisor="gnn")` returns the first snapshot; `act(table, revision, action, *,
  steps=1)` returns the next. `act` answers 404 for an unknown or expired id and
  closes the table with a 500 when the engine fails.
- Lineup rules (`_lineup`): the seat count must lie in the game's
  `players_min`..`players_max`; the human seat defaults to `1` when `strategy`
  is `gnn` or one of its learning variants and `0` otherwise; the roster must have one entry per seat and
  `None` at the human seat; each peer must name a strategy allowed for the game.
  War and Klondike take no peer strategy (`_strategies_for` returns `()`), and
  their `strategy` field is the literal `none`.
- The advisor is `gnn` or a learning variant (`gnn-learn-a`, `gnn-learn-b`,
  `gnn-learn-ab`); an unknown advisor, or a learning advisor for War, raises
  `TableError`. A new deal that replaces a finished one with the same game,
  seat, roster and advisor imports that deal's completed checkpoints and keeps
  adapting; any other change starts from the declared arrays. An unfinished
  deal contributes no checkpoint (`completed_checkpoints`).
- A snapshot carries `advisor_training_deals` and `advisor_parameter_change`:
  the total absolute change of the advisor's A and B from the declared arrays,
  `None` for a family the advisor does not fit, and `None` overall for the
  fixed profile and automatic games.
- `TableSession(game, strategy, seed, deal, *, roster, seat, advisor="gnn",
  checkpoints=None)` wraps
  `Orchestrator.interactive_episode`. `advance(revision, action, *, steps=1)`
  commits the advisor's belief update for the chosen action before the engine
  moves; `snapshot()` returns the browser view; `close()` ends the episode.
  `timeline` keeps the last 12 rows and `analysis_choices` the last 8.

### `presentation.py`, `live_inference.py`, `strategy.py`

- `faces(value)` returns `[{"rank": ..., "suit"?: ..., "color"?: ...}]` and
  silently drops malformed items. `table_view(game, obs, payoff)` returns
  `hand`, `panels`, `facts`, `result_text` and `action_labels`; it has branches
  for blackjack, baccarat, war, hearts, hanabi, uno and klondike and reads those
  games' `visible` keys directly.
- `decision_view(game, agent, decision, obs)` returns `factors`,
  `observations`, `candidates` (each with `policy`, `action`, `label`,
  `negative_efe`, `probability`, `legal_probability`), `selected_policy`,
  `selected_action`, `model_id` (`<game>-play`), `legal_policy_mass`,
  `document_sha256`, and `runtime_parser` from the agent's binding receipt.
- `PokerHeuristic.act(obs, legal)` picks from `legal.enabled_actions()` and
  falls back to the first enabled action; `batch_act` raises
  `NotImplementedError`.

### `model_inspection.py`

- `list_models()`, `inspect_model(model_id)` and `inspect_tensor(model_id,
  tensor_id)` return JSON-ready dictionaries; `inspect_tensor` adds the full
  `values`. `load_inspected_model(model_id)` returns a fresh `DerivedModel` from
  the same locked bytes.
- Tensor ids are `A_m<i>`, `B_f<i>`, `C_m<i>`, `D_f<i>` and `E`. The model
  catalog and detail report their reader as `runtime_parser`. The separate
  conformance pin is reported with `validation: "not_run"`.
- `UnknownModelError` and `UnknownTensorError` are `KeyError`s.
  `ModelInspectionError` is a `RuntimeError` for a failed byte lock, an
  unavailable document, a binding failure or missing axis labels.

### `evidence.py`

- `build_evidence()` returns `schema_version` (`cardference-evidence-v1`),
  `reports` (one per `_REPORTS` row) and a `benchmark` method summary.
- A view is `(record) -> (measurements, plots)`. Register a report as a
  `(record name, title, description, view)` row in `_REPORTS`; the record must
  carry `generated_by`, `root_seed`, `bit_generator` and `checks.acceptance`.
- `Measurement.kind` is `exact`, `sampled` or `diagnostic`: an exact measurement
  may not carry a `Sample` or `Uncertainty`, a sampled one must carry a
  `Sample`, and all numbers must be finite (`ValueError` otherwise).

## Checks

```bash
uv run pytest tests/dashboard -q
uv run pytest tests/dashboard/test_dashboard.py -q            # table, server, origin
uv run pytest tests/dashboard/test_model_inspection.py -q     # byte lock, tensors
uv run pytest tests/dashboard/test_dashboard_evidence.py -q   # evidence views
uv run python -m gnn_cards.dashboard --port 0                 # run it locally
```
