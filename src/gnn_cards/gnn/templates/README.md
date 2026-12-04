# Shipped GNN models for play and research

The dashboard and tournament runner share the seat-relative play documents.
Each registered decision game uses one complete GNN parameterization for all
of its supported table sizes and seats. The model and codec consume the active
seat's projection and legal actions.

| Game | Play document | Seat-visible evidence |
|---|---|---|
| Baccarat | `baccarat_play.gnn.md` | Available wager before the shared coup |
| Blackjack | `blackjack_play.gnn.md` | Hand, dealer upcard, and allowed actions |
| Five-card Draw | `draw5_play.gnn.md` | Hand class, betting cost, and retained cards for each exchange mask |
| Hanabi | `hanabi_play.gnn.md` | Clue-compatible card multiplicities, team resources, and visible partner cards |
| Hearts | `hearts_play.gnn.md` | Own cards, current trick, and penalty points |
| Texas Hold’em | `holdem_play.gnn.md` | Own cards, public board, and price to call |
| Klondike | `klondike_play.gnn.md` | Exposed piles, remaining moves, stock, and redeals |
| Kuhn | `kuhn_play.gnn.md` | Own rank and available betting actions |
| Leduc | `leduc_play.gnn.md` | Own rank, board pairing, and available betting actions |
| UNO | `uno_play.gnn.md` | Own hand, public hand counts, and remaining colors for wild choices |

Each play document contains all likelihood, transition, preference, and prior
arrays in `InitialParameterization`. The runtime loads those numeric values
and checks dimensions and dependencies. The control axis is ordered by
semantic move class, then adverse, neutral, and favorable evidence. The
codec scores every enabled engine action through this axis. Actions that
have the same modeled evidence receive the same score, with ties resolved in
the engine's legal action order. The selected action sets the control used
for the next empirical prior.

The context and consequence factors each have three states. One observation
reports a coarse context signal from the seat projection. The second is a
forecast modality, with a uniform evidence vector that contributes the same
log likelihood to each consequence state during perception. In planning the
consequence likelihood contributes predicted outcome entropy and expected log
preferences. The transition tables are declared forecast assumptions. Their
probabilities describe the model's local ordinal consequences, so empirical
win rates and payoffs belong to the separate tournament records.

## Research reference documents

The Kuhn, Leduc, Blackjack, and Baccarat research models retain their
original derivations and assumptions. The inspector identifies them separately
from the complete-action play profiles. Their likelihoods and transitions
have dedicated checks against the documented betting trees, abstract dealer
rules, or exact coup probabilities.

| Research reference | Scope |
|---|---|
| `specs/kuhn_aif_p1.gnn.md` | Six-state public node and first-to-act policy |
| `leduc_aif_p1.gnn.md` | First-to-act policy with a 51-state public betting machine |
| `blackjack_aif_p1.gnn.md` | Hit and stand with the declared dealer and shoe assumptions |
| `baccarat_aif_p1.gnn.md` | Three wagers over exact eight-deck coup outcomes |

## War as an automatic control game

War is the documented **non-model** for player decisions. At each battle both
piles resolve by rule. Its engine and replay remain useful throughput and
randomization controls. A policy comparison becomes meaningful when a
different game declaration introduces a player choice.

## Reproduce and check the play documents

```sh
uv run python scripts/generate_play_gnn.py
uv run pytest tests/gnn_binding -q
```

The generator's check mode compares the shipped documents and byte-lock
manifest with deterministic source profiles. Use `--write` when editing those
profiles. The pinned conformance tests run with `GNN_RUNTIME_PYTHON` pointing
to the installed pinned runtime. Runtime checks cover document parameters,
seat compatibility, policy probabilities, and enabled-action selection.
