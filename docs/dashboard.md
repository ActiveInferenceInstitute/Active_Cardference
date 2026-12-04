# Cardference dashboard

Run `python -m gnn_cards.dashboard` in an activated environment with the
wheel installed. In a synced Git checkout, run
`uv run --locked python -m gnn_cards.dashboard`. Open the loopback URL the
command prints. Use `--port 0` for an available port when another table is
running.

The dashboard has separate views for play, GNN model inspection, and methods
and results. Model inspection and validation reports are independent of the
state of the table.

## Compose a table from a game declaration and seat roster

Select a game from **Play table**. The catalog resolves its deck recipe, rule
hooks, phases, default seat count, and supported range. Pick your seat and a
default peer strategy. Open **Customize peer seats** to assign each peer its own
strategy. The roster takes effect when you deal the table. Seat labels in the
browser start at one.

| Game | Seats | What the table shows |
|---|---:|---|
| Texas Hold’em | 2 | Fixed-limit betting, community cards, and showdown |
| Five-card Draw | 2 | Fixed-limit betting and a selectable exchange mask |
| Kuhn and Leduc | 2 each | Private rank, betting history, and Leduc’s board card |
| Blackjack | 2 | Your split hands, dealer upcard, revealed total, and allowed actions |
| Baccarat | 2 | Your wager and the shared Player and Banker hands |
| Hearts | 4 | Pass direction, selected pass, current and previous tricks, and seat penalties |
| UNO | 2–4 | Your hand, active color, discard, direction, and seat card counts |
| Hanabi | 2–5 | Partners’ faces, clues for your own slots, fireworks, hints, and lives |
| Klondike | 1 | Visible tableau, covered-card counts, waste, foundations, and redeals |
| War | 2 | Pile counts and controls to advance one or twenty automatic battles |

Decision games support a GNN peer in any configured peer seat. The common
strategy roster includes deterministic rule-informed play, stochastic
rule-informed play, uniform random, action-order baselines, and a trained
neural RL policy. Blackjack also offers basic strategy and Hi-Lo, and
Baccarat offers fixed Banker, Player, and Tie wagers. Klondike has one
human seat and can play its GNN recommendation. War’s pacing advances
automatic transitions.

The browser pauses the same replayable engine used by headless runs. It
receives a seat’s cards and explicit public summaries from the rule module,
and can submit only enabled actions for the current revision. Hanabi’s own
slots show possible colors and ranks, while its partners’ cards are visible.
The session stays in memory. Switching between play, models, and methods
keeps the current table.

## Follow the model as your seat plays

Every human decision runs the play model on the same seat projection that the
table receives. **Live GNN beliefs** shows the predictive prior, the posterior
after observing the current signal, and the score and posterior weight for
each enabled action's modeled policy. Multiple actions can share one policy
when they produce the same control and evidence tier. The legal posterior
conditions on distinct available policies.

Playing your own move carries its actual modeled control into the next
belief update. Choosing **Play GNN recommendation** submits the recommended
move through the same legal action endpoint. Opponent agents use their own
seat projections, and their private beliefs stay in their own seats.

**Your GNN advisor** selects the fixed profile or a learning variant that
fits likelihood A, transition B, or both after each completed deal. Learned
counts carry into the next deal only while the game, seat, advisor, and peer
lineup stay the same; changing any of them starts again from the declared
arrays, and an unfinished deal contributes nothing. The belief panel names
the advisor, the number of local training deals it has completed, and the
total absolute change of each fitted family from the declared arrays.

## Inspect the executable GNN model for a declared game

The model browser includes a play document for every decision game and
analytical models for Kuhn, Blackjack, Leduc, and Baccarat. Each play model
binds a bounded seat-relative categorical forecast to the game's available
actions through a small decision abstraction. The inspector exposes the
complete executable
A, B, C, D, and E tensors from the same byte-verified document as the
table. The dashboard uses the pinned upstream parser for the documents and
Cardference's NumPy renderer for play. The pinned GNN gate checks the parsed
models and their inference against an independent diagnostic reader.
[GNN integration](architecture.md#gnn-integration-spine)

The model catalog, model detail, and live decision responses include
`runtime_parser` with the distribution, version, and commit. The model
detail's `parser_pin.validation` describes the separate conformance gate.

The parameter inventory distinguishes dense fixed tensor cells, scalars fitted
during training, and scalars updated during evaluation. It shows the fixed
subtotal for each tensor family, including structural zeros. The subtotal
describes stored values. Independent degrees of freedom depend on constraints
such as probability normalization.

In the shipped GNN profiles, inference updates the posterior belief while
the model arrays stay fixed. Dirichlet fitting of likelihood A and
transition B is opt-in: `build_game_gnn_agent(..., learning="a" | "b" | "ab")`
binds a play profile whose eligible columns are re-estimated after each
settled episode, and the separate single-factor active-inference agent has
its own online option. The robustness study evaluates the fixed GNN
profiles, frozen neural checkpoints, and rule policies. The neural count covers fitted weights and biases. The rule
policies encode knowledge in code, outside the model tensor inventory.

Each matrix keeps the ordering of the executable model.

| Family | Indexed axes | Interpretation |
|---|---|---|
| A | Observation, then the current states of the modality's conditioning factors | Likelihood of that observation given a state assignment |
| B | Next state, the current states of the factor's transition dependencies, then its control | Probability of the next state for the given conditioning assignment and control |
| C | Observation | Log preference for that outcome, in the score's native units |
| D | Initial state of the factor | Base initial-state prior. A decision can use an observation-conditioned prior instead. |
| E | Policy in the executable policy enumeration | Prior weight before scoring the policy for the current belief |

For A and B, fixing every axis after the first gives one categorical
conditional distribution. The first-axis sum should be one within the
model's numerical tolerance. A heatmap can keep one conditioning axis
visible and fix the others to selected levels. The matrix and numeric table
show the same slice. A vector has a single visible index. C can contain
negative entries because its values enter expected utility directly. D and E
are unconditional vectors and sum to one.

A base-prior prediction contracts each likelihood tensor against the D
marginals of its conditioning factors. The resulting distribution is over
the labeled outcomes of that modality. Its support is the number of
outcomes with positive probability. Its Shannon entropy in bits describes
dispersion in that distribution before conditioning on a specific decision.

A nominal state-space size is the product of the factor sizes. The game and
the initial prior can exclude some joint assignments. A state, outcome, or
control may also be a modeling abstraction. For example, the Blackjack research
model uses the declared hit-or-stand interface and shoe assumptions, while
the play model scores all engine actions using its declared local forecast.
Use the model's provenance when interpreting an array cell.
The model browser lists the shipped GNN declarations separately from the
games and rule strategies available in Play.

The likelihood and transition model connect observations and action choices
to belief updates and predicted policy outcomes.
[Da Costa and colleagues on discrete active inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC7732703/)

## Interpret a validation result in its experimental units

Open the GNN inference audit directly by appending
`#methods/model_inference_audit` to the dashboard URL.
The inference audit compares the runtime with independent joint enumeration,
transition-prior contraction, and policy arithmetic on fixed play trajectories.
The methods view reports committed records. The source path and digest identify
the exact evidence bytes. The report's generating command and, when present,
seed identify how to regenerate them. A method's assumptions travel with its
measures, including the deck or shoe, settlement rule, and sample unit.

- Exact enumeration covers the stated finite outcome space. Its reported
  decimal values can be rounded. A count of enumerated cases describes
  coverage, rather than the size of a Monte Carlo sample.
- A sampled estimate describes a stated quantity under a simulation design.
  When the source record provides a standard error or interval, the dashboard
  shows the method and units. Interval interpretation follows the sampling
  unit. A confidence interval on mean return is distinct from an acceptance
  band for a validation check.
- A diagnostic tests a particular property under the stated calibration.
  The shuffle discrepancy and its threshold are a diagnostic of the recorded
  test design, and do not provide an interval for payoff or a proof of general
  random-number quality.

## Compare strategies with the deal group as the replication unit

The benchmark harness couples policies through a shared deck order and
rotates seats inside each deal group. For each independent deal, average
the specified seat assignments and subtract the baseline payoff from the
configured reference payoff. The estimand is the expectation of that paired
difference in payoff units per episode. Resample whole deal groups for the paired
bootstrap to preserve the dependence from replaying a deal. Treat episodes
inside a group as repeated measurements of the same chance assignment.

A standardized paired effect divides the average deal-group contrast by the
sample standard deviation of those contrasts. It is undefined when fewer than
two blocks are available or when that standard deviation is zero. The
unstandardized contrast remains interpretable in payoff units. Pairing can
change estimator variance through the covariance between the compared
policies. [Glasserman and Yao on common random numbers](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.38.6.884)

For the all-configuration payoff study, head-to-head expected scores,
and decision costs, see the [benchmark interpretation guide](benchmarks/interpretation.md).
Keep the focal candidate-minus-reference contrast distinct from the table
comparison's reference-minus-baseline display.

**GNN likelihood and transition learning** under **Methods & results** plots,
for each game and seat configuration, the held-out payoff of every learner
at each training budget against the fixed profile, with the exact plotted
values and the stored, learnable, and independent parameter counts. See the
[learning study](benchmarks/learning.md) for the design and its limits. In
**GNN models**, **Learning capacity of this play model** lists the same
counts for the selected play document.

## Read the same model and evidence programmatically

- `GET /api/catalog` lists deck-to-game bindings and the permitted seats and strategies.
- `POST /api/start` starts a game with `game` and `strategy`. Optional `players`
  sets the seat count, `seat` selects the zero-based human seat, and `roster`
  gives one strategy ID per seat with `null` for the human. Send `strategy:
  "none"` for Klondike and War. An optional `replaces` session ID closes the
  previous table after the new table starts.
- `POST /api/act` sends `id`, `revision`, and an enabled `action`. War accepts
  `"advance"` with an optional `steps` from 1 through 32.
- `GET /api/models` lists the shipped declarations.
- `GET /api/models/<model-id>` gives the model's dimensions, assumptions, and tensor index.
- `GET /api/models/<model-id>/tensors/<tensor-id>` gives the axes and complete values of one tensor.
- `GET /api/evidence` gives the validation records' measurements and the paired comparison protocol.

The model browser's numerical checks apply to the executable tensor itself.
For independent document conformance, use the pinned parser workflow
described in the [project README](../README.md#gnn-pin).
