# `gnn_cards.gnn` — GNN agent files and document binding

Local rules and API notes for the GNN/AIF lane. Read the repository
[`AGENTS.md`](../../../AGENTS.md),
[`docs/architecture.md`](../../../docs/architecture.md), and the handoff
[`docs/design/handoff-v0.1.md`](../../../docs/design/handoff-v0.1.md) (§9, §17)
first; this file adds only module-local detail.

## Files

| Path | Responsibility | Status |
|---|---|---|
| `binding.py` | `CardGameBinding`, declared structure, conformance checks, `model_from_spec`, `load_document` | implemented |
| `templates/blackjack_aif_p1.gnn.md` | blackjack agent file (this lane's original anchor document) | implemented |
| `templates/leduc_aif_p1.gnn.md` | Leduc Hold'em agent file: 51-state public betting machine | implemented |
| `templates/baccarat_aif_p1.gnn.md` | baccarat agent file: bet choice over the exact eight-deck outcome | implemented |
| `templates/README.md` | coverage table: modelled games and the war non-model decision | implemented |
| `play_documents.py` | `PLAY_TEMPLATES`, `play_document_hashes`, `read_play_document`: byte-locked `templates/<game>_play.gnn.md` documents for interactive play | implemented |

`specs/kuhn_aif_p1.gnn.md` is the Kuhn anchor, written by the core-engine lane
but semantically owned here: this lane added its policy-intent paragraph at the
orchestrator's direction (2026-11-02), and a later document change that alters
what the model means is this lane's to make. War has no agent file: it is a
documented non-model (`templates/README.md`, `WAR_NON_MODEL_REASON`), because
neither the action nor the hidden state exists to model.

## Local rules

1. **Identify the model bytes and the parser revision.** The shipped model
   files live in Cardference. The play factory checks their manifest digests
   before passing their bytes through `gnn_cards.spec.parse_gnn` to the pinned
   upstream package. Use `parse_gnn_local` for the diagnostic comparison.
   `load_document(path, pin=<40-hex>)` reads a document from its Cardference
   repository at that commit via `git show`. Binding receipts record the
   document digest and any requested document commit. `specs/gnn-pin.json`
   selects the external GNN package for the conformance checks.
2. **A mismatch is a failure, not a warning.** `model_from_spec` raises
   `BindingError` when the document and the derivation disagree, and
   `conformance_failures` returns the human-readable list. Never downgrade a
   conformance failure to a log line.
3. **Bind each declared tensor source.** `structure_from_spec` supplies
   factor, modality, and control dimensions. Play profiles bind literal
   A, B, C, D, and E values from their documents. The analytical profiles
   derive tensors under the declared game assumptions. A dimension that
   contradicts the bound model is a binding error.
4. **Under-declaration is allowed, contradiction is not.** A document may stay
   silent about a dependency the derivation needs (the committed Kuhn document
   declares only `u_c2`; the missing uncontrollable control factors are
   synthesised with dimension 1), but it may not declare an edge the model does
   not have.
5. **Check pinned parsing and model execution.** A new or changed template
   must pass `scripts/validate_gnn_spec.py` in the pinned environment. The
   validator binds upstream-parsed values and compares the resulting arrays
   and NumPy inference steps. The `gnn` arm requires exit code 0 and rejects
   skips in `gnn_runtime` tests.
6. **Document layout quirk.** Single-group parameters must be written
   `{(v1,v2,...)}`: the pinned parser splits a group's inner text on top-level
   commas and drops rows that do not start with `(`, so a flat `{a, b, c}` list
   parses to an empty group. See `D_f1`/`D_f3` in the blackjack template.

## Document contract

`CardGameBinding` requires six keys, all checked by `CardGameBinding.from_spec`:

| Key | Meaning | Blackjack template |
|---|---|---|
| `cards:game` | game module name | `blackjack` |
| `cards:deck` | deck name resolved by `gnn_cards.core.deck.load_deck` | `french52` |
| `cards:focal_seat` | the seat the agent plays | `0` |
| `cards:A_source` | how the likelihood is obtained | `derived(shoe=infinite)` |
| `cards:B_source` | how the transition is obtained | `derived(shoe=infinite,dealer=S17)` |
| `cards:C_source` | how preferences are obtained | `payoff_to_logpref(beta=1.0)` |

Declared defaults: `cards:C_source`'s `beta` and the `Time` section's
`ModelTimeHorizon` supply the derivation parameters; anything in the
`abstraction` argument overrides them.

Variables: `s_f*` hidden-state factors, `o_m*` observation modalities, `u_c*`
control factors, `A_m*`/`B_f*`/`D_f*`/`C_m*` parameters, plus the `G`/`t`
declarations the pinned parser expects. Factor and modality indices must be
contiguous from zero; a control factor may be omitted for an uncontrollable
factor.

## What the Kuhn document's policy is meant to express

`specs/kuhn_aif_p1.gnn.md` declares an **exploring best response**, not a Kuhn
equilibrium. Its `cards:B_source=derived(opponent=learned_dirichlet(alpha=1.0))`
makes the opponent a uniform Dirichlet prior, and its
`cards:C_source=payoff_to_logpref(beta=1.0)` leaves the pragmatic term at
`beta = 1`, so the rendered policy is the expected-free-energy best response to a
uniform opponent with exploration weighted equally to payoff. The analytic Kuhn
value of `-1/18` is a **Nash-equilibrium** value; a best response to a
non-equilibrium opponent is not expected to attain it. Self-play measurements of
the document should therefore be read as a property of the declared policy, not
as evidence that the derivation or the renderer is wrong. The measured seat-0
self-play value is `-0.3445 [-0.4186, -0.2704]` against `-0.0485 [-0.1054,
+0.0084]` for the CFR+ average strategy on the same deals; the measurement path
was verified against the equilibrium policy and is sound. Play is invariant to
`beta` = 1, 4, 16 because the policy argmax is stable while the pragmatic term is
too weak to reorder the actions; at `beta` = 64 the pragmatic term dominates and
the policy changes. A reader who needs equilibrium play should change the
declared opponent prior and the beta, or accept the document as a different
policy — but should not read the deviation as a bug.

The statement now lives in the document itself: `specs/kuhn_aif_p1.gnn.md`'s
`ModelAnnotation` carries the policy-intent paragraph, so a reader meets it next
to the declaration. The benchmark lane's exact best-response harness measures
the declared policy's exploitability at `1/3` at `beta = 1` and `1/6` at the
`beta = 64` plateau, against `2.77e-05` for the CFR+ oracle — that is the
declared distance from Nash (their measurement, recorded in their receipts), not
a derivation or renderer fault.

## What the Leduc document's policy is meant to express

`templates/leduc_aif_p1.gnn.md` declares an **exploring best response** to its
declared opponent, not Leduc equilibrium play. Its
`cards:B_source=derived(opponent=always_call)` fixes the opponent's per-state
action distribution, and `cards:C_source=payoff_to_logpref(beta=1.0)` leaves the
pragmatic term at `beta = 1`, so the rendered policy is the expected-free-energy
best response to that opponent. The derived dynamics follow the declared
opponent policy (`B_f3` is the opponent's policy marginal, `A_m1` is the
opponent-action likelihood), so an engine opponent that deviates from it is a
**declared misspecification**, not a derivation fault. The document's own
`ModelAnnotation` says so; a reader who needs equilibrium play must change the
declared opponent and beta.

Cross-layer observation contract (games lane): the declared model has four
observation modalities — `o_m0[3]` own rank, `o_m1[4]` opponent action,
`o_m2[4]` board, `o_m3[17]` outcome — so the engine's `observation_encoder` must
publish one index per modality and translate action names by semantics. The
model's `("fold","call","raise")` means fold / check-or-call / bet-or-raise,
which is not the engine's table order; a positional join is a bug.

## What the blackjack document's policy is meant to express

`templates/blackjack_aif_p1.gnn.md` declares an **exploration-weighted** policy
over a simplified hit/stand model, not an expected-value-maximising blackjack
policy. There is no opponent prior in its derivation: the "opponent" is the shoe
(`cards:A_source=derived(shoe=infinite)`) and a deterministic S17 dealer
(`cards:B_source=derived(shoe=infinite,dealer=S17)`), and
`cards:C_source=payoff_to_logpref(beta=1.0)` leaves the pragmatic term unscaled
relative to the epistemic term at `beta = 1`; Bayes-optimal play appears at
large `beta`, not at `beta = 1`. The declared rules are hit/stand only, with no
double, split, insurance, surrender, natural-blackjack bonus, hole-card peek, or
finite shoe. A measured gap between this policy and canonical basic strategy
therefore compares objectives and action sets, not the performance of the agent.
The document's own `ModelAnnotation` carries the paragraph.

## API notes

- `CardGameBinding.from_spec(spec)` → frozen dataclass with `game`, `deck`,
  `focal_seat`, `a_source`, `b_source`, `c_source`, `document`, `model_name`,
  `extra`; `.to_json()` is the report form. `REQUIRED_BINDINGS` lists the keys.
- `structure_from_spec(spec)` → `gnn_cards.aif.derive_ab.ModelDims`.
- `connection_failures(spec, model)` → declared `s_f*-A_m*`/`s_f*-B_f*` edges
  that contradict the model's dependencies.
- `conformance_failures(spec, model)` → the full list: factor/modality/control
  dimensions, per-variable `A_m*`/`B_f*`/`D_f*`/`C_m*` shapes, then the
  connection check.
- `model_from_spec(spec, *, abstraction=None, opponent_policy=None)` →
  `DerivedModel`, or `BindingError` listing every failure.
- `binding_receipt(spec, model)` → JSON-safe record (document, model name, GNN
  section, binding, structure, derived summary, conformance failures).
- `source_arguments(value)` parses `key=value` tokens out of a source
  expression, keeping only the outermost call's arguments
  (`derived(opponent=learned_dirichlet(alpha=1.0))` → `{"opponent":
  "learned_dirichlet"}`).
- `declared_horizon(spec)` reads `ModelTimeHorizon`; `declared_beta(spec)` reads
  `beta` from `cards:C_source`.
- `read_gnn` and `GNNSpec` are re-exported here so callers need one import.
- `play_documents.py`: `PLAY_TEMPLATES` maps ten game names (every game except
  war) to `templates/<game>_play.gnn.md`, and `PLAY_MANIFEST` is
  `templates/play_documents.json`. `play_document_hashes()` returns the manifest's
  SHA-256 per game; the manifest is capped at 65,536 bytes and must key exactly
  the `PLAY_TEMPLATES` games with 64-hex digests, else `ValueError`.
  `read_play_document(game)` returns the document's bytes after checking the same
  size cap and the manifest digest, raising `ValueError` on any mismatch (and
  `KeyError` for a game outside `PLAY_TEMPLATES`). Editing a play document means
  updating its manifest entry. `PLAY_TEMPLATES` and `play_document_hashes` are
  re-exported from `gnn_cards.gnn`; `tests/gnn_binding/test_play_profiles.py`
  checks the shipped agents' receipts against these digests.
- `binding.py` imports the derivation layer lazily (inside functions) because
  `gnn_cards.aif` imports this module; keep it that way or the package import
  becomes circular.

## Checks

The binding tests live in `tests/gnn_binding/`, not `tests/gnn/`: the repository
sets `src = ["src", "tests"]`, so a `tests/gnn/` directory shadows the pinned
runtime's top-level `gnn` package and makes `ruff check .` reclassify
`scripts/gnn_parser_probe.py`'s imports. Keep the directory name distinct from
any top-level module the repository imports.

```bash
uv run pytest tests/gnn_binding -q
uv run pytest tests/gnn_binding/test_play_profiles.py -q   # play documents against their manifest
uv run pytest tests/gnn_binding -m gnn_runtime -q      # needs GNN_ROOT / GNN_RUNTIME_PYTHON
uv run python scripts/validate_gnn_spec.py \
    --spec src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md \
    --gnn-root <checkout> --python <checkout>/.venv/bin/python --json
uv run ruff check . && uv run mypy
```

CI runs `./run.sh gnn` (the `gnn conformance (pinned)` check). Its
`scripts/gate.py` `_arm_gnn` runs `scripts/validate_gnn_spec.py` over every
document returned by `_specs()`: `specs/*.gnn.md` plus
`src/gnn_cards/gnn/templates/*.gnn.md` — 14 documents today (1 in `specs/`, 13
in `templates/`), blackjack included. A new `*.gnn.md` placed in either
directory is validated without a workflow change.

One test checks the consumption contract for every shipped document:
`tests/gnn_binding/test_multi_game_documents.py::test_renderer_consumes_exactly_the_declared_structure`.
It exists because two shipped encodings disagreed with their own documents —
Leduc published three indices (own, board, round) against four declared
modalities (own, opponent action, board, outcome), and blackjack published four
axes against three — and neither surfaced until a consumer tried to use it. The test asserts, per document, that the declared modality count and
sizes are what the derivation and the NumPy renderer consume, that the factor
posteriors come back at the declared sizes, that the policy table is the
declared controls at the declared horizon, and that a wrong-length encoding is
refused with both counts named rather than truncated. Its companion
`test_every_shipped_agent_file_is_examined` names the four shipped files and
fails if that set moves, so a silently shrinking loop cannot pass. Deleting
either test should mean deleting this paragraph.
