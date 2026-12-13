# Manuscript figure catalogue

## Reading the opening sequence

The [page guide](../README.md#read-the-illustrated-source-edition) follows a private observation through legal policy scores, then changes the question to measured play. The focal matrix reports payoff changes in each game’s own units. The matchup matrix reports shares of points and preserves paired seat assignments. The underlying benchmark and model records remain separate.

The [figure receipt](../../../output/figures/figure_receipt.json) binds the generated cover and four figures by digest. The [opening-page test](../../../tests/test_opening_figures.py) verifies those bytes, page order, alternative text and unique figure labels before rendering.

## Figure inventory

Each link opens the full-size figure used in the paper. The [figure registry](../../../output/figures/figure_registry.json) records the figure labels and alternative text. The [figure receipt](../../../output/figures/figure_receipt.json) records the inputs, plotting environment, and output digests. The [rendering guide](rendering_pipeline.md) describes how the paper is rebuilt from these inputs.

## Orientation and methods

| Figure | What it shows |
| --- | --- |
| [Cover](../../../output/figures/graphical_abstract.png) | One audited Kuhn decision follows private evidence to the selected legal move. A separate archived comparison shows how matched deals evaluate policies in net chips. |
| [Engine overview](../../../output/figures/engine_atlas.png) | A shared rules engine projects legal choices and observations to the acting seat. |
| [Graphical abstract](../../../output/figures/inference_atlas.png) | Side-by-side audited Kuhn cases trace each private observation through belief, forecasts, and legal-policy scores. |
| [Deck and game map](../../../output/figures/deck_game_map.png) | Packaged games grouped by the decks on which their rules operate. |
| [Game capabilities](../../../output/figures/game_capabilities.png) | The catalog records which seat counts and play paths have been implemented and checked. |
| [Poker rounds](../../../output/figures/poker_rounds.png) | The decision and observation sequences in Kuhn and Leduc poker. |
| [Duplicate-deal design](../../../output/figures/duplicate_design.png) | Both seat assignments use the same deal. Paired comparisons use a deal block as the sampling unit. |
| [GNN execution paths](../../../output/figures/gnn_execution_paths.png) | The pinned parser, independent checks, and the rendered model used by the planner. |

## Models and numerical checks

| Figure | What it shows |
| --- | --- |
| [Model tensor atlas](../../../output/figures/model_tensor_atlas.png) | Declared likelihoods and transitions with conditioning states and probability scales shown. |
| [Play transitions](../../../output/figures/play_transition_atlas.png) | Selected transition columns trace how the declared model responds to controls. |
| [Prior prediction](../../../output/figures/base_prior_predictive.png) | Observation probabilities, entropy in bits, and the number of possible categories with positive probability before an episode updates the prior. |
| [Inference audit](../../../output/figures/model_inference_audit.png) | Independent enumeration checks scores and selected policies at the recorded precision for fixed decisions. |
| [Belief trajectories](../../../output/figures/model_belief_trajectories.png) | Fixed replay traces show when subsequent observations change the model's latent-state probabilities. |
| [Complete Kuhn model reference](../../../output/figures/kuhn_model_reference.png) | The supplement lays out the full declared arrays. The companion tensor data retains the exact numeric values. |

## Rule validation

| Figure | What it shows |
| --- | --- |
| [Validation overview](../../../output/figures/validation_atlas.png) | Exact reference calculations, replay comparisons, and seeded sampling checks address different parts of the engine. |
| [Baccarat tableau](../../../output/figures/baccarat_tableau.png) | Entries encode the rules for drawing or standing. The table is a rule reference. |
| [Blackjack dealer oracle](../../../output/figures/dealer_oracle.png) | Exact dealer outcome probabilities under the recorded rules. |
| [Poker outcome space](../../../output/figures/poker_space.png) | Exact hand counts and associated probabilities for the enumerated poker space. |
| [Kuhn and Leduc oracles](../../../output/figures/poker_oracles.png) | Reference values, observed differences, and the separate acceptance criteria applied by the golden check. |
| [War stopping times](../../../output/figures/war_stops.png) | Termination categories and the length distribution among the games that terminated. |

## Policy comparisons and learning

| Figure | What it shows |
| --- | --- |
| [Focal comparison overview](../../../output/figures/strategy_focal_abstract.png) | Differences from the designated rule baseline, shown in each game's native payoff units. |
| [Matchup overview](../../../output/figures/strategy_matchup_abstract.png) | Direct matchup scores and where five-policy ratings summarize the observed roster. |
| [Paired payoffs](../../../output/figures/study_paired_payoffs.png) | Matched-deal effect estimates and pointwise intervals, keeping game-specific units. |
| [Paired payoffs, continued](../../../output/figures/study_paired_payoffs_continued.png) | The remaining configurations use the same labelling for the sampling design and interval interpretation. |
| [Decision cost](../../../output/figures/study_compute_cost.png) | Measured time by policy family and the decision-cost diagnostics reported in the benchmark. |
| [Head-to-head comparisons](../../../output/figures/study_head_to_head.png) | Direct pair scores and the ratings derived from the common roster. |
| [Focal robustness](../../../output/figures/robustness_focal.png) | A second set of archived comparisons shows sensitivity to configuration and baseline. |
| [Focal robustness, continued](../../../output/figures/robustness_focal_continued.png) | The remaining focal robustness configurations in their native payoff units. |
| [Checkpoint variation](../../../output/figures/robustness_seeds.png) | Observed variation across selected neural checkpoints under the archived design. |
| [Roster sensitivity](../../../output/figures/robustness_ratings.png) | Ratings and transitivity diagnostics are conditional on the players included in the fit. |
| [Learning curves](../../../output/figures/gnn_learning_curves.png) | Held-out payoff contrasts against fixed GNN across checkpoint budgets. |
| [Learning curves, continued](../../../output/figures/gnn_learning_curves_continued.png) | The remaining learning configurations, with the same checkpoint and comparison definitions. |
| [Learning variation](../../../output/figures/gnn_learning_variation.png) | Seed and deal contrasts in three-seat Hanabi and exact seat-payoff ties in archived A-only blocks. |
| [Learned parameters](../../../output/figures/gnn_learning_parameters.png) | Stored scalar entries and independent trainable coordinates for likelihood-only, transition-only, and joint updates. |

The [benchmark documentation](../../benchmarks/README.md) defines the estimands and interval construction. The [learning archive](../../../output/benchmarks/learning-study-cee4b482/README.md) records the frozen checkpoints and held-out blocks. The [archived learning diagnostics](../../../output/reports/archived_learning_diagnostics.json) give the paired deal results behind the learning-variation figure. Regenerate them with `python scripts/archived_learning_diagnostics.py` from the repository root. The [Kuhn tensor data](../../../output/figures/kuhn_play_tensors.json) preserves full precision for the model example.
