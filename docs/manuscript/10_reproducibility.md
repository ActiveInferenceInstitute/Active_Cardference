# Reproducing results and tracing their evidence to the archived artifacts {#reproducibility-and-research-artifacts}

## Which source artifacts support each kind of manuscript claim

A ruleset determines what an estimate means. A seed makes a stream
addressable. A receipt identifies the configuration and records a result.
A comparison depends on all three, as well as on the version of the
program that joined them.

| Artifact | What it fixes | Location |
|:---|:---|:---|
| Game and deck declarations | Starting deck, rules, zones and phases | `src/gnn_cards/games/` and `src/gnn_cards/decks/` |
| Model and parser pin | Model text, vocabulary and parser identity | `specs/` and `src/gnn_cards/gnn/templates/` |
| Golden records | Rules, seeds, commands, statistics and checks | `src/gnn_cards/validation/golden/` |
| Model inference audit | Fixed GNN trajectories, joint-reference marginals, and arithmetic checks | `src/gnn_cards/validation/golden/model_inference_audit.json` |
| Tournament integration | Recorded policy coverage and matched payoff block identities | `src/gnn_cards/validation/golden/strategy_tournament_smoke.json` |
| Table comparison receipt | Deal grouping, agents and measured outcomes | JSON produced by `gnn_cards.bench.compare` |
| Comparative study receipt | Frozen policy identities, focal configurations, payoff contrasts and head-to-head scores | JSON produced by `gnn_cards.bench.study` |
| Learning study archive | Training traces, frozen checkpoints, and ordered held-out payoffs | `output/benchmarks/learning-study-cee4b482/` |
| Decision-cost receipt | Visible-workload digest, policy inventories, timing summaries and environment | JSON produced by `gnn_cards.bench.policy_costs` |
| Kuhn tensor data | Ordered axes, declared values, and digests for the executable Kuhn play profile | `output/figures/kuhn_play_tensors.json` |
| Archived learning diagnostic | Per-seed Hanabi deal differences and componentwise payoff-vector agreement | `output/reports/archived_learning_diagnostics.json` |
| Figure receipt | Source hashes and plotted output hashes | `output/figures/figure_receipt.json` |
| Hydration binding | Digest and extraction rule for empirical prose | `docs/manuscript/hydration_bindings.json` |
| Render binding | Source tree, renderer and artifact hashes | `output/reports/render_binding.json` |

Table: Artifact inventory for reproducing the reported Cardference
results. Each row names the evidence or configuration a reader can
check and its repository path or producing command. {#tbl:reproduction-artifacts}

## Reproduce a result from its rules, randomness, and recorded command

Begin with an identified repository revision and its locked dependencies.
Select a golden record, read its rule options and generation command, and
invoke that command in a fresh output location. Compare the evidence fields
and acceptance tests. For numerical agreement, use the tolerance declared by
the test. For exact enumerations and replay checks, compare discrete outputs.

The archive supports computational reproducibility by recording the
generated data alongside the source revision and analysis command
[@peng2011reproducible].
Rebuilding a summary from archived blocks checks that the recorded data
support that summary. Running the engine again with the original sources
and dependencies checks the generation step. A new experiment with
independently seeded training runs or deals measures variation under the
specified design.

When examining a GNN agent, record the document digest, parser release and
revision, renderer, and model settings. Run the conformance validator on
the same bytes that the agent loader sees, then inspect the shapes,
normalization and action mapping of the executable model. The current
loader uses the pinned upstream parser. For an archived benchmark, recover
its recorded source revision and environment first. Agreement between
parser bindings supports the current model interpretation.
Reproducing a latency, training, or payoff result calls for the recorded
workload and its matching execution conditions
[@sec:gnn-binding; @morris2019simulations].

For a new comparative run, specify the agent configuration, opponent,
seat design, independently keyed deal groups, budget and estimator before
looking at outcomes. Keep training and evaluation streams distinguishable.
Store the machine-readable receipt with the text or graphic that interprets
it, and record any failures or skipped comparisons.

## Recheck comparative outcomes and repeat timing under the declared workload

Run the study and cost commands recorded in their receipts from the identified
source revision and locked environment. Save outputs to fresh paths. To
recheck play, compare game and policy digests, deal settings, block outcomes,
and the reported summaries. Use the raw payoff and pair scores to recompute
statistics when evaluating a change to the estimator. Preserve the deal as the
replication unit, including both seat assignments in a head-to-head block.

For poker studies, include the betting limits, permitted actions, and
settlement units when specifying a matched rerun. Also record which policy
weights or beliefs carry between hands and which are reset. A best-response
check needs the precise fixed policy, the information available to the
responder, and its legal action set. A pairwise competition needs the
specific opponent, score convention, and seat schedule. These choices fix
the quantity each command can reproduce.

For a cost replay, compare model and fixture identities before comparing
the sampled latency distributions. Hold the timer boundary, worker settings,
warmup, thread configuration and runtime constant. Report the environment
with each new timing sample. The figure and hydration receipts identify the
recorded measurement used in the release.

## Inspecting a hand through the same seat interface

Run `uv run --locked python -m gnn_cards.dashboard` and open the
loopback URL printed by the server. Choose a game, then choose the
available seat count, position, and automated policies where applicable.
Start the session to play a hand or inspect automatic play. A dashboard
action has the same meaning as the engine's
corresponding legal action. For Five-card Draw, the browser converts the
selected discards into the subset action offered at the draw decision.
For Hold'em, it displays the current board and betting street.

Select **GNN models** to inspect runtime tensors, including the full axis
order, a heatmap and exact table for a selected slice, and a JSON export.
The document digest identifies the declared model. The tensor digest
identifies the numeric array in the byte encoding reported by the inspector.
See [@sec:gnn-supplement] for the shipped model files and executable examples
of tensor inspection and fitting an agent.
In the Play view, the advisor displays the prior, posterior, and policy
scores for the human seat. The next decision uses the control associated
with the move the human actually took. The view excludes opponents'
private beliefs during play. Select **Methods & results** to trace a measurement to its evidence record,
sampling unit, and command. The inference audit appears alongside the
classical records as a separate implementation diagnostic.

The catalog is available programmatically through `gnn_cards.catalog`.
The figure producer rebuilds the deck-to-game map from those declarations
and joins the game catalog to shipped models and committed records for
the capability matrix. It records input digests alongside figure bytes.
To repeat a hand
deterministically for a test, use the engine with the declared rules,
an explicit deal key and agent streams, and the recorded action sequence.
The browser's interactive sessions are ephemeral demonstrations. They do
not expose the stock order or a seed that would reveal it.

## Regenerate source-bound figures and the locked manuscript release

Regenerate the trajectory audit into a fresh file and compare it with the
committed record before rebuilding the figures.

```{.text data-language="sh"}
uv run python scripts/manuscript/build_inference_audit.py --out /tmp/model_inference_audit.json
cmp /tmp/model_inference_audit.json src/gnn_cards/validation/golden/model_inference_audit.json
```

To reproduce the strategy integration run, use the tournament command
recorded in `strategy_tournament_smoke.json`. The report records native
payoffs, the ordered peer roster, and the independent deal-block count.
The compact manuscript receipt retains the payoff block digests while
omitting the timing fields. The recorded `--all-seat-counts` flag
includes every supported seat configuration in the comparison.

The likelihood and transition learning archive records the measured source
revision, shard pairs, and merged ordered evidence. Follow its verification
commands to rebuild the manuscript receipt from those shards and compare the
receipt and merged blocks with the archived files.
[Learning study archive](https://github.com/ActiveInferenceInstitute/Active_Cardference/tree/paper-v1/output/benchmarks/learning-study-cee4b482).

The archive-only diagnostic checks a narrower question using the
retained outcome blocks. Its producer verifies input digests, aligns
seed, deal, and seat identities, and writes the ordered differences and
the exact payoff-vector comparisons used in [@fig:gnn-learning-variation].
Run it against the retained archive and compare the resulting bytes
with `output/reports/archived_learning_diagnostics.json`.

```{.text data-language="sh"}
uv run --locked python scripts/archived_learning_diagnostics.py --check
```

The figure producer reads the committed JSON records and the derived
model arrays directly. For the tensor reference, `scripts/manuscript/build_figures.py`
exports the `kuhn-play` Model Lab tensors with ordered axes, full-precision
values, and digests. The tensor plate prints every entry with rounded decimal
labels. The exported JSON preserves the declared values and is bound by
the figure receipt. The model-tensor atlas displays separately derived
probability slices from the analytical Kuhn probe.
[Full-precision Kuhn play tensors](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/output/%66igures/kuhn_play_tensors.json).

<!-- The percent escape preserves the repository URL during figure-path rewriting. -->

The hydration
check verifies numeric substitutions against the digests declared in the
manuscript. The locked Template producer renders the cover, the ordered visual
front matter, and the body from the same source used for the web reader.

```{.text data-language="sh"}
uv run --extra plot python scripts/manuscript/build_figures.py
uv run python scripts/manuscript/hydrate.py --check
uv run python scripts/manuscript/render.py --template-root /path/to/locked/template
uv run python scripts/manuscript/render.py --require-current
```

The final check verifies the source tree and hashes of the rendered
artifacts. Verification of an estimate also requires inspecting its rules,
experimental design, and underlying receipt.
