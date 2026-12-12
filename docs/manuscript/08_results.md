# Rule checks, matched-deal policy comparisons, and held-out learning {#sec:classical-results}

These results come from the committed golden records. They exercise card valuation, chance,
settlement, and information-set accounting against quantities that can be checked
independently of a fitted active-inference model. Each record fixes a particular set of
rules and names its generating command. Exact enumeration, seeded simulation, and targeted
engine agreement answer separate questions even when one record includes all of them.

The dashboard's Methods & results view presents those same packaged records. An exact
result exhausts the specified chance or card space, or evaluates a fixed strategy across
its full game tree. It can still depend on a rule convention, numerical precision, or the
quality of the chosen strategy. A sampled estimate has an observation unit and a sample
size, with uncertainty displayed where the record supports it. A diagnostic tests a
particular property such as agreement on seeded paths or shuffled-card position counts.
Each report identifies the source JSON, the SHA-256 digest of the bytes read, and the
recorded generating command, root seed, and random-number generator. The digest identifies
the displayed artifact. The view reads those records without rerunning their commands.
The comparative payoff protocol in [@sec:benchmark-methods] produces a separate
match receipt for a specified roster.

The capability matrix [@fig:game-capabilities] indexes game-specific
records separately from shared card and shuffle checks. Poker class frequencies,
for example, characterize the French deck and hand evaluator, with no payoff or
opponent strategy in the estimand. The engine and dashboard also support Hearts,
Klondike, Hanabi, and UNO. These additions extend the set of runnable rule paths.
Their gameplay coverage is tracked by tests and the catalog, and the committed
records below concern the games and quantities they name.

The committed tournament exercises {{TOURNAMENT_POLICIES}} policy
families across all {{TOURNAMENT_CONFIGURATIONS}} declared seat
configurations of {{TOURNAMENT_GAMES}} decision games. It records
{{TOURNAMENT_EPISODES}} completed focal episodes, using
{{TOURNAMENT_DEAL_BLOCKS}} independent deal blocks per configuration and
rotating each candidate through all seats within each block.
The separate automatic War path uses the same recorded deal count.
The receipt retains configuration-specific payoffs and interval
calculations alongside exact GNN document and neural checkpoint
identities. These comparisons condition on the recorded peer roster,
checkpoints, and deal blocks. A general strategy ranking would require
a larger design that varies those conditions.

## Matched policy returns across every declared decision-game configuration

The comparative study evaluates {{STUDY_POLICIES}} policy families across
{{STUDY_CONFIGS}} declared decision-game configurations. Its focal
experiment uses {{STUDY_FOCAL_DEALS_PER_CONFIG}} independent deal blocks
per configuration and records {{STUDY_FOCAL_EPISODES}} completed focal
episodes. Each candidate occupies every seat in each deal, with the
declared clockwise peers occupying the others. The receipt records seat
means, absolute outcomes, candidate-minus-reference contrasts and their
marginal intervals. The integration run above checks breadth and
reproducibility with a smaller workload.

The focal matrix [@fig:strategy-focal-abstract] shows where the
candidate-minus-rule comparisons change direction. The native-unit plates
[@fig:study-paired-payoffs; @fig:study-paired-payoffs-continued]
retain the scale for each configuration. The
contrast measures a change in team score for Hanabi, a
difference in completion rate for Klondike, and a difference in native
settlement elsewhere. Read each cell together with its interval and
peer roster. An interval containing zero leaves a zero contrast
among the values compatible with the data under the bootstrap
approximation. The focal design compares particular frozen policy
implementations against a specified peer environment.

For the GNN, {{STUDY_GNN_HOLM_HIGHER}} positive and
{{STUDY_GNN_HOLM_LOWER}} negative contrasts against the rule-informed
baseline passed the within-configuration Holm threshold of
{{STUDY_HOLM_ALPHA}}. For the neural policy, the corresponding counts
were {{STUDY_NEURAL_HOLM_HIGHER}} positive and
{{STUDY_NEURAL_HOLM_LOWER}} negative contrasts. The counts describe the
directions of the reference tests under the sampled peer roster. In this
study the GNN beat the rule baseline in Five-card Draw and trailed it in
every Hanabi seat configuration under the within-configuration tests.
Those outcomes measure competitive settlement and cooperative team score,
respectively. They motivate inspecting policy behavior within a game rather
than pooling effect sizes over those outcomes.
In Leduc the pointwise interval for rule-stochastic minus rule-informed
payoff lies below zero while the adjusted test stays above its threshold.
The focal matrix marks the adjusted decision and the native-unit plates
show the pointwise intervals.

![Where does substituting a policy change the mean payoff relative to deterministic rules? Each cell is a candidate-minus-rule difference averaged over every focal seat in {{STUDY_FOCAL_DEALS_PER_CONFIG}} matched deal blocks for that configuration. Nonfocal seats use stochastic rules, with matched solo layouts for Klondike. Payoffs use the listed native units, including percentage points for completion. A dot marks a contrast that meets the within-configuration Holm threshold. The footer counts mean differences by sign across configurations with different outcomes. Pointwise intervals appear in the accompanying native-unit plates.](../../output/figures/strategy_focal_abstract.png){#fig:strategy-focal-abstract}

![Focal payoff differences from Baccarat through Hanabi. Each point averages the candidate's payoff minus deterministic rules across matched seats and {{STUDY_FOCAL_DEALS_PER_CONFIG}} deal blocks. Rows identify policies and each horizontal axis uses the named game's native unit. Bars are pointwise percentile intervals resampling complete deals. Other seats use stochastic rules. The continuation gives Hearts through UNO under the same comparison.](../../output/figures/study_paired_payoffs.png){#fig:study-paired-payoffs}

![Focal payoff differences from Hearts through UNO. Each point averages the candidate's payoff minus deterministic rules across matched seats and {{STUDY_FOCAL_DEALS_PER_CONFIG}} deal blocks. Rows identify policies and horizontal axes use native units, including completion percentage points for Klondike. Bars are pointwise percentile intervals resampling complete deals. Other seats use stochastic rules, with matched solo layouts in Klondike. Compare directions within the named configuration and roster.](../../output/figures/study_paired_payoffs_continued.png){#fig:study-paired-payoffs-continued}

## Head-to-head expected-score ratings within the eligible games

The head-to-head study uses {{STUDY_RATING_DEALS_PER_PAIR}} matched deals
per pair in each of {{STUDY_RATING_CONFIGS}} eligible configurations,
recording {{STUDY_RATING_EPISODES}} episodes. Both seat assignments of a
deal enter the same block. The Elo-scale summaries and marginal intervals
[@fig:study-head-to-head] are specific to each game's roster and
win, tie and loss scoring. The underlying pair outcomes allow readers to
inspect ties and check where a fitted common ordering compresses the
observed matchup differences. The direct matchup matrix
[@fig:strategy-matchup-abstract] shows those direct scores before fitting.
In Five-card Draw the GNN earned {{STUDY_DRAW_GNN_NEURAL_OBSERVED}}% of
available score against the neural policy. The
{{STUDY_DRAW_GNN_NEURAL_CONFIDENCE}}% pointwise deal-block interval is
{{STUDY_DRAW_GNN_NEURAL_LOW}}% to
{{STUDY_DRAW_GNN_NEURAL_HIGH}}%, using
{{STUDY_RATING_DEALS_PER_PAIR}} deals. The pool fit gives it
{{STUDY_DRAW_GNN_NEURAL_FITTED}}% expected score for the same pairing.
The two quantities favor different policies. The pair describes that
opponent interaction on the sampled deals, and the fit compromises across
the full roster. A score cycle appears in the sample. The GNN outscored the
neural policy, which outscored the rule-informed policy, which in turn
outscored the GNN. Inference about a population-level cycle would require
a joint procedure.

In the heads-up UNO pool, the GNN won {{STUDY_UNO_GNN_WINS}} seat-swapped
episodes and lost {{STUDY_UNO_GNN_LOSSES}} against the neural policy. The
focal UNO experiment instead compares each policy while keeping the
stochastic peer fixed. The two results answer different questions.

![How much score did each policy earn against a particular opponent? Rows identify the policy pair and columns the game. Dots give the first policy's observed share of points and lines give pointwise confidence intervals resampled by deal. A win earns full credit and a draw half. Both seat assignments from each of {{STUDY_RATING_DEALS_PER_PAIR}} matched deals remain in the same block. The highlighted GNN versus neural row changes across games. The arrows trace the directions of the observed Five-card Draw cycle. The displayed intervals describe individual pairings.](../../output/figures/strategy_matchup_abstract.png){#fig:strategy-matchup-abstract}

![Head-to-head results from the committed benchmark study. Points place each policy on the horizontal Elo scale using a separate Bradley–Terry fit for each eligible two-seat game. A win earns full credit and a tie half. Bars give pointwise confidence intervals from refitting after resampling complete deals with both seat assignments and all pairs. The dashed line marks the within-game rating center. Each fit summarizes its own roster.](../../output/figures/study_head_to_head.png){#fig:study-head-to-head}

## Robustness across independent checkpoints, held-out deals, and peer rosters

The extension compares {{ROBUST_TRAIN_SEEDS}} independently trained neural
checkpoints per game. Each checkpoint used
{{ROBUST_TRAIN_EPISODES_PER_GAME}} training episodes. The focal evaluation
used {{ROBUST_EVAL_DEALS}} held-out deal blocks per configuration across
{{ROBUST_CONFIGS}} game and seat configurations, with
{{ROBUST_ROSTERS}} named non-solo peer profiles and a separate solo layout
condition. It simulated {{ROBUST_FOCAL_EPISODES}} distinct focal episodes.
Reusing an identical lineup on the same deal preserves the match and avoids
counting it as an additional engine run. The deal and checkpoint counts
describe the replicated units used for inference.

The native-unit contrasts in
[@fig:robustness-focal; @fig:robustness-focal-continued] separate a change in
the effect across peer rosters from imprecision within a roster. The GNN
and stochastic heuristic each have a fixed implementation, so their
intervals reflect the matched deals. Neural RL uses the crossed estimate in
[@eq:robust-crossed-estimate]. The paired contrasts use the same rule
reference even when the nonfocal seats play a different strategy. Across
{{ROBUST_CONFIGS}} configurations, GNN contrasts against rules included both
a positive and a negative mean across tested rosters in
{{ROBUST_GNN_ROSTER_REVERSALS}} configurations. A solo configuration
contributes a single layout condition.

Texas Hold'em illustrates the size of the roster differences. The pooled
neural-minus-rule contrast was {{ROBUST_HOLDEM_NEURAL_RULE_PEERS}} net chips
with deterministic-rule peers, {{ROBUST_HOLDEM_NEURAL_STOCHASTIC_PEERS}}
with stochastic-rule peers, and {{ROBUST_HOLDEM_NEURAL_GNN_PEERS}} with GNN
peers. These are descriptive contrasts within the tested rosters. The
head-to-head rating arm below estimates a separate quantity from direct
competition.

![Peer-roster sensitivity from Baccarat through Hanabi. Each point is the seat-averaged candidate payoff minus deterministic rules on {{ROBUST_EVAL_DEALS}} shared held-out deals per configuration. Rows identify policies, and marker shapes and offsets distinguish peer rosters. Horizontal axes use native payoff units. Pointwise intervals resample complete deals for fixed policies and both the {{ROBUST_TRAIN_SEEDS}} training checkpoints and deals for neural RL. Compare roster estimates within the same rules and payoff scale.](../../output/figures/robustness_focal.png){#fig:robustness-focal}

![Peer-roster sensitivity from Hearts through UNO. Each point is the seat-averaged candidate payoff minus deterministic rules on {{ROBUST_EVAL_DEALS}} shared held-out deals per configuration. Rows identify policies, and marker shapes and offsets distinguish peer rosters or solo layouts. Horizontal axes use native payoff units. Pointwise intervals resample complete deals for fixed policies and both the {{ROBUST_TRAIN_SEEDS}} training checkpoints and deals for neural RL. The Klondike panel compares policies on solo layouts.](../../output/figures/robustness_focal_continued.png){#fig:robustness-focal-continued}

The seed comparison [@fig:robustness-seeds] retains checkpoint-level
directions. Each segment counts how many checkpoint means are below, equal
to, or above the indicated fixed comparator on the same deals. Of
{{ROBUST_FOCAL_CELLS}} configuration and roster combinations, neural
checkpoint contrasts changed sign in {{ROBUST_NEURAL_RULE_SEED_REVERSALS}}
comparisons against deterministic rules and in
{{ROBUST_NEURAL_GNN_SEED_REVERSALS}} comparisons against GNN.
A split cell exposes sensitivity to training even when a pooled mean has
one sign. The directions are descriptive, and a tie refers to the observed
mean difference. The dashboard retains the point estimate and deal interval
for each checkpoint.

![Checkpoint-level payoff directions from the committed strategy robustness study. Rows identify the game and seat count, and columns identify the fixed peer roster or solo-layout condition. Within each cell, labels count trained neural policies whose held-out mean was below, equal to, or above the fixed comparator, and segment widths show their shares. Means use each game's native payoff. Counts describe the tested checkpoints, and blank cells denote untested conditions.](../../output/figures/robustness_seeds.png){#fig:robustness-seeds}

## Head-to-head rating sensitivity at measured trainable parameter counts

The expanded head-to-head study simulated {{ROBUST_RATING_EPISODES}}
distinct seat-swapped episodes across {{ROBUST_RATING_GAMES}} eligible
two-seat games. [@fig:robustness-ratings] shows how the within-game ratings
change when the neural checkpoint changes. Every neural checkpoint has
{{ROBUST_NEURAL_PARAMETERS}} trainable scalar weights and biases. GNN,
rule, and random policies share the zero trainable coordinate. The count
of fixed GNN tensor cells is displayed separately for each game. Exact
coordinates keep a shared parameter count visible even where rating
markers overlap.

![Within-game rating sensitivity from the committed strategy robustness study. The horizontal axis counts trainable scalars, and the vertical axis gives Elo-scale Bradley–Terry ratings from seat-swapped play. Points come from separate fits, each combining one independent neural checkpoint with the fixed roster. Points can coincide. Segments show the observed minimum and maximum ratings across fits, and dashed lines mark the rating centers. The GNN's fixed tensor cell count appears separately.](../../output/figures/robustness_ratings.png){#fig:robustness-ratings}

## Held-out learning curves and the size of the adaptive model families

The study evaluates {{LEARNING_GAMES}} decision games and
{{LEARNING_CONFIGS}} game and seat configurations. Each trainable arm uses
{{LEARNING_SEEDS}} independent training runs per configuration, with
checkpoints through {{LEARNING_MAX_TRAIN}} training episodes and
{{LEARNING_HELDOUT}} separate held-out deals per configuration. The campaign
executed {{LEARNING_TRAIN_EPISODES}} training episodes and
{{LEARNING_EVAL_EPISODES}} distinct held-out episodes. Model identity,
training evidence, frozen evaluation checks, and ordered payoffs are
recorded alongside the curves.

The payoff curves [@fig:gnn-learning-curves; @fig:gnn-learning-curves-continued]
report each game's native
outcome against the fixed GNN reference. The comparison isolates the
configured array update for the GNN variants and evaluates a different
policy mechanism for neural RL. All variants face the same evaluation
design at each checkpoint. At the final checkpoint the signs of the
paired means and the pointwise intervals differ across configurations.
Each configuration contributes one comparison to each policy's counts.
The counts describe the tested budgets and peer policy.

| Policy | Positive mean | Zero mean | Negative mean | Interval includes zero |
|---|---:|---:|---:|---:|
| GNN, A only | {{LEARNING_A_POS}} | {{LEARNING_A_ZERO}} | {{LEARNING_A_NEG}} | {{LEARNING_A_INCLUDES}} |
| GNN, B only | {{LEARNING_B_POS}} | {{LEARNING_B_ZERO}} | {{LEARNING_B_NEG}} | {{LEARNING_B_INCLUDES}} |
| GNN, joint A/B | {{LEARNING_AB_POS}} | {{LEARNING_AB_ZERO}} | {{LEARNING_AB_NEG}} | {{LEARNING_AB_INCLUDES}} |
| Neural RL | {{LEARNING_RL_POS}} | {{LEARNING_RL_ZERO}} | {{LEARNING_RL_NEG}} | {{LEARNING_RL_INCLUDES}} |

Table: Final-checkpoint contrasts from the committed learning-study
receipt. Columns count game and seat configurations by the sign of each
candidate's native-payoff mean minus fixed GNN on shared held-out deals,
and by whether the pointwise crossed interval includes zero. The counts
describe the measured checkpoints and peer policy. {#tbl:learning-directions}

In three-seat Hanabi, the joint variant gains
{{LEARNING_HANABI_AB_EST}} team points against fixed GNN, with a
pointwise interval from {{LEARNING_HANABI_AB_LOW}} to
{{LEARNING_HANABI_AB_HIGH}}. That interval summarizes the pooled
contrast. The archived outcomes also let readers inspect each fitted
policy on the same held-out deals, as shown below.
A direct pairing with neural RL on the same deals gives the joint
variant {{LEARNING_AB_RL_POS}} positive and {{LEARNING_AB_RL_NEG}}
negative configuration means, with {{LEARNING_AB_RL_INCLUDES}}
intervals including zero. The dashboard shows all four checkpoint
series for this contrast.

![How does the held-out payoff contrast change with training exposure from Baccarat through Hanabi? The horizontal axis counts completed training episodes per policy and run. Points show seat-averaged payoff minus fixed GNN in each configuration's native unit. Ribbons give pointwise percentile intervals from resampling {{LEARNING_SEEDS}} training runs and {{LEARNING_HELDOUT}} shared held-out deals per configuration. Peers use stochastic rules. Overlapping curves can have coincident means.](../../output/figures/gnn_learning_curves.png){#fig:gnn-learning-curves}

![Held-out payoff contrasts from Hearts through UNO by training exposure. The horizontal axis counts completed training episodes per policy and run, and points show seat-averaged payoff minus fixed GNN in each configuration's native unit. Ribbons give pointwise percentile intervals resampling {{LEARNING_SEEDS}} training runs and {{LEARNING_HELDOUT}} shared held-out deals per configuration. Peers use stochastic rules, with matched solo layouts for Klondike. The intervals apply to individual checkpoints on this shared schedule.](../../output/figures/gnn_learning_curves_continued.png){#fig:gnn-learning-curves-continued}

### Archived payoffs by training seed and deal block {#recorded-payoffs-within-training-seeds-and-deals}

The archived learning diagnostic compares every recorded seat payoff
with the payoff of fixed GNN for the same configuration, seed, deal,
and focal seat. In all {{ARCHIVED_LEARNING_A_TIED_CONFIGS}} configurations
where A-only learning had zero mean contrast at the final checkpoint,
the entire payoff vector agreed with fixed GNN in each of the
{{ARCHIVED_LEARNING_SEED_DEAL_BLOCKS_PER_CONFIG}} recorded seed–deal
blocks per configuration. These exact recorded ties cannot be explained
by positive and negative payoff differences canceling across seats or
deals. Different actions can still settle to the same payoff, and a
forecast can change even when the outcome stays the same.

For the joint variant in three-seat Hanabi, each training run faces the
same {{ARCHIVED_HANABI_DEALS_PER_SEED}} held-out deals. The diagnostic
subtracts fixed GNN's team payoff for each focal seat and averages those
differences over the seats within a deal block. The rows below follow
the training seeds in the retained archive.

| Training seed in archive | Mean difference, team points | Deals with a negative difference |
|:---|---:|---:|
| First | +{{ARCHIVED_HANABI_JOINT_SEED_FIRST_MEAN}} | {{ARCHIVED_HANABI_JOINT_SEED_FIRST_LOSSES}} |
| Second | +{{ARCHIVED_HANABI_JOINT_SEED_SECOND_MEAN}} | {{ARCHIVED_HANABI_JOINT_SEED_SECOND_LOSSES}} |
| Third | +{{ARCHIVED_HANABI_JOINT_SEED_THIRD_MEAN}} | {{ARCHIVED_HANABI_JOINT_SEED_THIRD_LOSSES}} |

Table: Three-seat Hanabi outcomes for the final joint A/B checkpoint.
The denominator is {{ARCHIVED_HANABI_DEALS_PER_SEED}} aligned held-out
deals per training seed. Each deal contributes its seat-averaged
team-point contrast against fixed GNN. The rows describe the recorded
training runs and deal schedule. {#tbl:archived-hanabi-seed-deltas}

The seed means are positive in this archive, although each seed has
deals on which its mean across seats is lower. The reused deals link
the rows statistically. The display describes variation within the
retained experiment, alongside the pooled pointwise interval in
[@fig:gnn-learning-curves].

![Which parts of the pooled learning results vary across seeds and deals? In the upper panel, marks show joint A/B minus fixed GNN in team points, averaged over focal seats within each of {{ARCHIVED_HANABI_DEALS_PER_SEED}} aligned held-out Hanabi deals per training seed. Larger marks locate the seed means. The lower panel counts componentwise exact payoff-vector ties for A-only versus fixed GNN across {{ARCHIVED_LEARNING_SEED_DEAL_BLOCKS_PER_CONFIG}} seed–deal blocks per configuration. These are descriptive marks from the retained archive. The learning-curve plates show the pooled pointwise intervals.](../../output/figures/gnn_learning_variation.png){#fig:gnn-learning-variation}

The parameter inventory [@fig:gnn-learning-parameters] shows how many
stored cells are fixed, which families are enabled for learning, and how
many independent probability coordinates those cells represent. The
dashboard reports the corresponding scalars and array changes for each
game and checkpoint. Joint GNN learning exposes {{LEARNING_CELLS_MIN}}
to {{LEARNING_CELLS_MAX}} supported cells, corresponding to
{{LEARNING_DOF_MIN}} to {{LEARNING_DOF_MAX}} independent normalized
coordinates across profiles.

![Model inventory from the committed GNN learning-study receipt. Rows identify executable game profiles and the shared neural architecture. For joint A/B, the left panel counts stored scalars, separating fixed entries from supported learnable A and B cells. The right panel counts the independent learnable coordinates after column normalization. Each neural weight and bias is both a stored scalar and an independent parameter. Fixed GNN stores the same tensor cells as joint A/B and fits none.](../../output/figures/gnn_learning_parameters.png){#fig:gnn-learning-parameters}

## Decision latency and model size on matched visible workloads

The cost receipt profiles {{STUDY_COST_POLICIES}} policies over
{{STUDY_COST_CONFIGS}} configurations and records
{{STUDY_COST_DECISIONS}} policy decisions. Candidates within a
configuration receive the same visible inputs. The median wall time
for a GNN recommendation ranges from {{STUDY_COST_GNN_MEDIAN_MIN}} to
{{STUDY_COST_GNN_MEDIAN_MAX}} milliseconds across configurations.
[@fig:study-compute-cost] shows those medians alongside upper-tail
wall times, which describe the measured workload and runtime.

The GNN profiles contain {{STUDY_GNN_FIXED_MIN}} to
{{STUDY_GNN_FIXED_MAX}} fixed tensor cells per executable model.
The neural network has {{STUDY_NEURAL_WEIGHTS}} trainable scalar
weights and biases per game, frozen for evaluation. These storage
counts describe different classes of parameters. Readers can inspect
the declared tensors directly and repeat the timing protocol to
collect a fresh sample.

![Decision cost in the committed policy-cost study. In the upper panel, timing cells show median wall time above p95 wall time in milliseconds on shared projected decisions. Rows identify game and seat count, columns identify policies, and color encodes p95 on a logarithmic scale. Below, squares count fixed GNN tensor cells and diamonds count fitted neural weights and biases. Each count is shared across the studied seat counts of its game. The latency percentiles describe the warmed workload on the recorded machine.](../../output/figures/study_compute_cost.png){#fig:study-compute-cost}

## Dealer rules, shoe composition, and expected returns in Blackjack and Baccarat

Blackjack has two evidence paths. The dealer calculation enumerates draws with the
stand-on-soft-seventeen rule. Its finite-shoe calculation updates composition after each
draw. Its infinite-deck calculation keeps the draw probabilities fixed. The dealer oracle
[@fig:dealer-oracle] compares the resulting bust probabilities conditional on the upcard. A
table calibrated to one composition can fail as an oracle for another, even when the dealing
and settlement code is correct. The committed record tests the published single-deck table
against the single-deck calculation and preserves the differences for the other conditions
[@griffin1999theory].

![Blackjack dealer bust probability conditional only on the upcard. The upper panel shows exact percentages under the stand-on-soft-seventeen rule for each recorded shoe model, integrating over every possible hole card. The lower panel gives each finite-shoe probability minus the infinite-shoe probability in percentage points. These distributions condition on the upcard before any peek result.](../../output/figures/dealer_oracle.png){#fig:dealer-oracle}

The basic-strategy simulation in the validation snapshot uses
the player's net settlement, including doubles, splits, pushes, and surrender, per initial
unit at risk. An independent fresh shuffle for each round makes the per-round standard error
appropriate for that experiment. The normal interval describes sampling uncertainty in
the mean. The reference point and acceptance band specify comparison targets for that
simulation and use the same player-payoff sign convention. The same record includes an
exploratory least-squares slope of return on pre-round Hi-Lo true count in a separate set
of dealt-down shoes. Its unit is percentage points of player return per true-count unit.
Rounds share depletion and history within a shoe, and the recorded regression treats its
errors at the round level. The slope describes the association under the fixed chart and
wager. Shoe-level uncertainty would require accounting for dependence among rounds.

In baccarat, ordered draws can be aggregated into value classes without changing the rules.
For a value sequence $(v_1,\ldots,v_k)$, let $N$ be the initial shoe size, $m_v$ the number
of cards in class $v$, and $n_{j-1}(v)$ its occurrences before draw $j$. The weight of a
reachable sequence is

$$
P(v_1,\ldots,v_k)=\prod_{j=1}^{k}
\frac{m_{v_j}-n_{j-1}(v_j)}{N-j+1}.
$$ {#eq:baccarat-sequence}

The tableau determines which sequences stop and which require additional cards
[@fig:baccarat-tableau]. The pattern depends on both the banker's current total and the
value of the player's third card. This is a conditional decision grid. The probability of
reaching a cell depends on the opening deal and on the player's preceding rule. Weighting
the bettor's terminal payouts by [@eq:baccarat-sequence] gives an expected return for
each wager. The house edge is its negative per unit staked. The recorded
{{BACCARAT_DECKS}}-deck configuration charges {{BACCARAT_BANKER_COMMISSION}}% on a winning
banker wager and pays {{BACCARAT_TIE_PAYOUT}} to one on a winning tie wager. The resulting
house edges are {{BACCARAT_BANKER_EDGE}}% for banker, {{BACCARAT_PLAYER_EDGE}}% for player,
and {{BACCARAT_TIE_EDGE}}% for tie. These values come from exhaustive enumeration
evaluated numerically, so the displayed precision reflects rounding. An independently
implemented analyzer agrees with the rules-driven enumeration to the record's tolerance, and
the engine agrees with the rule core over {{BACCARAT_ENGINE_DEALS}} seeded coups. That
check compares dealt cards, both seats' payoffs, and the settlement index and observed
payout at seat zero. The seed applies to that engine check. The edges follow from the
enumeration.

![Banker draw and stand rules in Baccarat after the opening deal yields no natural. Rows give the banker's two-card total modulo ten. The main columns give the player's third-card value, with a separate column for a player stand. D and S mark draw and stand. The rule specifies the action upon reaching each cell. Expected wager returns also depend on the probability of reaching that cell and on terminal payouts.](../../output/figures/baccarat_tableau.png){#fig:baccarat-tableau}

## Small-game strategic oracles and exact poker hand-class frequencies

Kuhn poker has an analytic value of ${{KUHN_EXACT_VALUE}}$ for the first seat under the
recorded rules [@kuhn1950poker]. The independent tabular oracle uses alternating
counterfactual regret minimization with regret flooring and linear averaging
[@zinkevich2007regret; @tammelin2014cfr]. In this algorithm family, a decision's
counterfactual value weights histories by chance and the opponents' reach probabilities.
The averaged strategy is a finite-iteration result whose payoff and exploitability can
then be evaluated exhaustively. The Kuhn profile's value is {{KUHN_ORACLE_VALUE}} ante
units per hand and its exploitability is {{KUHN_EXPLOITABILITY}} in the same units.
Exploitability is half the sum of the players' best-response values in their own payoff
signs in this heads-up zero-sum convention. The oracle searches for a pure best response
that uses a single action at a given information set across all indistinguishable hidden
deals. Enumerating those deals gives the chance weights for evaluating a response
available to the player.

Playing the Kuhn average profile through the rule core yields {{KUHN_SAMPLE_VALUE}} ante
units per hand over {{KUHN_SAMPLE_DEALS}} deals, with standard error {{KUHN_SAMPLE_SE}}.
Leduc adds a public card and a subsequent betting round, so the decision information
contains both a private holding and public chance and betting history [@southey2005bayes].
Its oracle evaluates its own average profile at {{LEDUC_ORACLE_VALUE}} ante units per
hand, with exploitability {{LEDUC_EXPLOITABILITY}}. The matched rule-core simulation gives
{{LEDUC_SAMPLE_VALUE}} over {{LEDUC_SAMPLE_DEALS}} deals, with standard error
{{LEDUC_SAMPLE_SE}}. The Leduc comparison uses the oracle's evaluated profile as its
reference. Both simulations estimate the first seat's mean payoff under sampled play of
the average strategy. The dashed reference lines in [@fig:poker-oracles] have different
meanings. Kuhn uses the analytic equilibrium value and Leduc uses the exhaustively
evaluated profile. The normal intervals reflect Monte Carlo variation in rule-core play.
The committed acceptance rules use their own standard-error tolerances. The Leduc
profile's exploitability describes its remaining vulnerability to unilateral
best responses. The records separately compare engine and rule-core payoffs and terminal
nodes under selected deterministic profiles on shared deals.

The small-game oracles validate two parts of the evaluation. Agreement in
payoff checks the simulation of a specified average profile. Computing a
best response evaluates its strategic exposure under the game's full
information-set constraints. Efficient best-response algorithms for
larger poker games exploit public-state structure to aggregate private
hands during traversal. The local oracles use explicit finite
enumeration for the declared small games [@johanson2011accelerating].

![Poker oracle checks from the committed Kuhn and Leduc records. Points give the seeded rule-core estimate of first-seat payoff for each averaged strategy in ante units per hand. Horizontal bars show normal-approximation intervals from the recorded Monte Carlo standard errors. The dashed references mark the analytic Kuhn value and the exhaustively evaluated Leduc profile. The Leduc reference falls just outside the plotted interval. The discrepancy from the simulated mean falls within the receipt's wider regression tolerance.](../../output/figures/poker_oracles.png){#fig:poker-oracles}

The hand-frequency record covers {{POKER_FIVE_TOTAL}} five-card sets and
{{POKER_SEVEN_TOTAL}} seven-card sets by exact rank-pattern decomposition. A rank pattern
contributes its number of suit assignments, with assignments that reach a flush or straight
flush counted separately. The five-card totals agree with closed-form class counts and a
full concrete-hand enumeration. For seven cards, the independent classifier check compares
the decomposition against the evaluator on {{POKER_CLASSIFIER_HANDS}} sampled hands. The
check records agreement and retains a limited set of counterexamples if it finds
disagreements. The class-frequency figure [@fig:poker-space] shows the exact distributions.
The record also distinguishes the {{POKER_START_COMBOS}} physical starting hands from their
{{POKER_START_CLASSES}} strategic rank-and-suitedness classes. The implemented heads-up
Hold'em equity calculation completes the board for a specified pair of holdings and shares
ties equally. A matchup table over starting-hand classes would also need to account for suit
configurations and card removal.

![Exact best-five hand frequencies for unconditioned card sets. Rows rank hand classes from straight flush to high card. Paired marks compare the shares among five-card and seven-card sets on a logarithmic horizontal scale. The table prints rounded percentages from the exhaustive class counts, and the denominators below give the enumerated set totals. Equity at specified holdings requires its own conditioning and enumeration.](../../output/figures/poker_space.png){#fig:poker-space}

## War stopping behavior and empirical diagnostics for deck shuffles

The War simulator detects cycles by tracking repeated complete pre-battle positions under
its deterministic pickup rule. In the record's {{WAR_GAMES}} seeded initial orders,
{{WAR_CYCLE_RATE}}% repeat a position. Games that terminate average {{WAR_MEAN_BATTLES}}
top-level battles. The engine uses a {{WAR_BATTLE_CAP}}-battle cutoff and settles a stopped
game as a draw. Reaching a cutoff alone does not establish a repeated state, and the
reported average is conditional on termination. The record describes the observed games
and supplies no interval for either summary. A different collection order changes the
dynamical system and can change both summaries.

![Stopping and duration in the committed seeded War simulation under play-order pickup. The upper panel reports counts and shares by stop reason across all sampled games. The lower panel gives the median, mean, upper percentiles, and labeled minimum and maximum top-level battle counts among terminating games. Both panels show descriptive sample summaries.](../../output/figures/war_stops.png){#fig:war-stops}

The shuffle record uses {{RNG_SHUFFLES_PER_DECK}} shuffles per deck to compare the type
counts at each position to the deck's declared multiplicities. It reports the ratio of the
largest per-position discrepancy statistic to the recorded threshold. The largest ratio
across decks is {{RNG_MAX_RATIO}}, for Tarot, below the threshold in the validation atlas
[@fig:validation-atlas]. The check also verifies repeated-key reproducibility and the
unchanged deck stream when seat-stream requests are reordered. Position counts can miss
dependence among cards within a shuffle. Small-deck permutation tests and exact preservation
checks provide additional diagnostics without treating this finite suite as proof of general
random-number quality. The bounded-integer implementation limit described in
the engine chapter concerns the sampling mechanism and applies independently
of whether the recorded position statistics meet their threshold.
