# Where the measured comparisons depend on games and opponents {#sec:limitations}

Read the estimates at the level of the question they address. A replay
check concerns the recovery of a recorded state. An arithmetic check
compares two calculations with the same model inputs. A policy contrast
uses the rules and roster of an experiment to compare outcomes. A
forecast-quality claim requires observed targets on which to score the
predictions. These distinctions matter when a learner changes its arrays
but leaves recorded payoffs unchanged, or when a direct matchup and a
roster-fitted rating favor different agents.

## What a matched policy substitution can attribute

The focal contrast estimates the effect of substituting one whole policy
for another in the declared simulator. It includes any changes in the
other seats' actions in response to that substitution. The GNN profile
uses declared generative-model arrays to update beliefs and score
actions. The neural policy uses a game-specific fitted checkpoint and
shares action features with the rule family. Differences in features,
objectives, prior knowledge and effective action repertoires travel with
these implementations. The resulting contrast therefore applies to the
implemented substitution, even when the deal-block interval is narrow.

An ablation of epistemic planning would vary the information-gain term
while holding the generative model, action decoder, horizon and deal
schedule fixed. The learning study varies the fitted likelihood and
transition arrays under the same state-information objective and a
declared training budget. A separate test of parameter-directed exploration
would vary whether policies value observations expected to reduce uncertainty
about those arrays [@schwartenbeck2019exploration]. In Blackjack, a
comparison that constrains the policy and the reference chart to the same
actions can isolate differences in their decision rules.

The same issue arises when a poker model merges observable histories or
maps distinct legal moves to a common control. A finer encoding can
change the approximation, the preferences attached to represented
outcomes, and the calculation budget. In extensive-game abstraction,
refinement can produce a weaker strategy when an abstract-game solution
is played in the full game [@waugh2009abstraction]. The Cardference play
profiles use forecasts of abstract consequences. A change in resolution
could be tested by holding the game's legal histories, peer policies,
and chance schedule fixed and evaluating both encodings in that game.

## What the learned transition forecast can identify

The learning variants adapt a small declared representation to their own
visible trajectories. Supported outcomes are set by the declaration.
The payoff-based terminal category is a coarse forecast target for the
last move and can include effects of earlier choices, chance and peers.
A lower held-out payoff after fitting can reflect changes in the learned
surrogate, the resulting action preferences, or both. An experiment that
distinguishes calibration from control performance would evaluate the
forecast on its own held-out observation targets.

For the outlook model, one target is the next encoded context observed
at a focal decision. For the consequence model, the corresponding target
is the declared settlement category for the last committed move.
A common held-out set of observed histories and executed controls would
allow fixed and fitted forecasts to be scored against the same realized
targets. A strictly proper score, such as the categorical log score or
Brier score, has its best expected value at the true predictive
distribution. Calibration compares assigned probabilities with observed
category frequencies. Sharpness measures concentration in the forecasts
themselves. A forecast that assigns the same base rates at every decision
can be calibrated in aggregate, so report both properties on the common
workload. Score a terminal-bin forecast only for the declared last-move
target, and keep decisions from the same held-out deal together when
estimating uncertainty. Under separate on-policy workloads, score
differences can also reflect which histories and actions each policy
visits [@gneiting2007strictly; @gneiting2007calibration].

::: {.example #ex:cardference-forecast-score title="What a categorical forecast check measures"}
For a common observation target $Y$ with actual distribution $p$,
write $q$ for the forecast probability vector and $e_Y$ for the unit
vector of the observed category. The expected squared Brier score is

$$
\mathbb E_p\left[\lVert q-e_Y\rVert_2^2\right]
 =\lVert q-p\rVert_2^2+1-\lVert p\rVert_2^2.
$$ {#eq:cardference-brier-target}

The second term is set by the target distribution. The first is
minimized at $q=p$. Computing this score requires a forecast and its
matching realized observation. A settlement category supplies a
target for a forecast whose definition fixes that category and its
timing [@gneiting2007strictly].
:::

## How partner conventions and opponents shape relative performance

The same matrix symbol can summarize a higher poker settlement, a higher
Hanabi team score, or a higher Klondike completion rate. Its value is to
show which way each comparison points under the same reading rule.
An aggregate preference across those settings would require an explicit
utility for each outcome, weights over configurations and a target
distribution of partners or opponents. In particular, Hanabi seat counts
are configurations of one game. Counting each row as a vote would weight
Hanabi by the number of included seat counts.

In Hanabi the focal contrast includes the tested teammates' responses
to clues and actions. Experiments with independently trained Hanabi
partners show that compatibility can depend on the conventions agents
develop during training [@hu2020otherplay]. The robustness experiment
varies partner policies on matched deals, so each contrast estimates the
contribution of a focal policy in a specified team. Those teams represent
the tested conventions. A separate partner population would address
coordination with unfamiliar teammates. Klondike has an analogous source
of scope in its sampled layouts and declared redeal rules.

In competitive play, a fitted strength scale imposes a common ordering.
The direct matchup matrix preserves pair-specific scores, including
directions that can form a cycle in the sample. Such a pattern identifies
where to examine whole-deal uncertainty and repeat the comparison on
held-out deals. A residual describes disagreement with the fit and can
arise from sampling, regularization or genuine matchup structure
[@balduzzi2018evaluation]. Strategic robustness asks a different
question about a policy's exposure to a best response. Kuhn and Leduc
permit exact response checks in their declared games. A larger game can
require a response approximation or a restricted strategy space, so
the scope of the response must accompany an exploitability estimate.

In a two-player zero-sum game, an admissible approximate responder
evaluated exactly provides a lower bound on the attainable gain from
responding. A small estimated gain can reflect a weak responder. A
learned response evaluated by simulation also has sampling uncertainty
[@timbers2022approximate]. The same named game can support very different
evaluation tasks. Libratus competed with human specialists in heads-up
no-limit Hold'em using game-theoretic precomputation and real-time
subgame solving [@brown2018libratus]. Cardference evaluates frozen
policies in its declared fixed-limit Hold'em environment and specified
peer rosters. A comparison of such results needs to identify the legal
actions, settlement units, opponent sampling, and within-match
adaptation allowed in each experiment.

## What deal, training and session replication can establish

Conditional payoff and rating intervals quantify variation over deal
blocks. Resampling all seat assignments within a deal preserves the
dependence created by duplicate dealing. Held-out comparisons use fresh
agents per episode, with within-episode belief updates allowed by the
policy. Replaying more held-out deals sharpens the estimate for a fixed
checkpoint. Independently trained checkpoints supply replication for the
training procedure [@henderson2018rl; @agarwal2021rl]. Crossing those
checkpoints with the same held-out deals keeps the policy contrasts paired
while allowing the two sources of variation to enter the neural interval.
The number of independent training runs still limits the resolution of
tail behavior and run-to-run variability. The seed intervals characterize
the declared training procedure, including its feature map and training
opponent. Additional training recipes would test generalization across
those design choices.

The archived Hanabi display [@fig:gnn-learning-variation] shows why
these levels should remain visible. Each final joint A/B checkpoint
has a positive mean over the shared held-out deals, and each has
some negative deal contrasts. The exact A-only payoff-vector ties
describe agreement in recorded settlements. Checking move agreement or
forecast error requires the corresponding action or observation records.

A persistent shoe, an online opponent, or an across-episode learner
links outcomes across hands. A longitudinal study would retain the
relevant histories during play and resample independently initialized
shoes, sessions or training runs at the level where histories are
shared. In such a study the number of hands measures exposure. The
number of independent histories determines the replication available
for population inference.

## Turning interactive play into a controlled human study

Interactive play helps check whether an observation projection makes
sense to a person. Studying human choices would require a separate
protocol. It would specify the game objective and the relevant outcome
for each session. A human study could assign partner or opponent strategies and seat
positions across independent sessions, hold the game rules and
interface fixed, and measure how play changes after different observable
opponent actions. Reusing a deck order across participants can reduce
variation in deals, provided a participant cannot recognize a replay and
use memory of hidden cards.

Decision time, action choice, net payoff, and reported beliefs address
different questions. Time can reflect interface familiarity as well as
deliberation. Payoff is affected by the chance schedule and the opponent's
strategy. Belief reports can be compared with calibrated predictions only
after the report's information set and timing are fixed. The session is
the natural replication unit when the same person encounters several
hands. Neither the dashboard demonstrations nor the current golden
records contain a human-participant dataset.

## Where the measured decision costs apply {#which-parts-of-the-cost-comparison-travel-to-other-workloads}

The cost profiles describe warmed decision calls on the recorded machine and
workload. Training, initialization, browser interaction, concurrent table execution
and process start-up have different cost surfaces. A parameter count omits feature
construction and says little about the size of intermediate arrays. Timing also
depends on available actions, factor dependencies and system load. Cross-backend
comparisons would need matched action decoding and conditioning, along with evidence
for numerical agreement and a protocol for decisions at near ties.

The rating-versus-parameter panels display observed performance at the
capacities of the evaluated policies. The independent neural runs share one
architecture, so their spread reflects the particular checkpoints and the
fitted roster. A test of scaling would vary trainable capacity while holding
the feature map, training budget, peer schedule, and evaluation design
comparable. A separate experiment would vary the size or learning rule of
the GNN model.
