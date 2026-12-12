# How matched deals and seat rotation support policy comparisons {#sec:benchmark-methods}

## Define the game, policies, and payoff contrast before sampling

A benchmark starts from a named game declaration, a roster that fills its seats, fixed agent
and model settings, a root seed, a deal count, and a compute-budget rule. The engine
supplies the seat's observation and available actions at each decision. The driver plays the
real engine when that game is available. Its preflight attempts a small engine episode and
the result records which driver ran. A failed probe or caught match error produces a reason
with the `not_run` status. The synthetic driver provides tests of the harness mechanics with
known outcomes. It has its own driver identity in the receipt.

The archived strategy, robustness, timing, and learning studies used
Cardference's local document reader and NumPy at their recorded source
revisions. The current package uses the pinned upstream GNN parser.
The conformance gate compares the models produced by both readers and
repeats the inference calculation on controlled inputs. The benchmark
estimates describe their recorded execution environments and workloads
[@sec:gnn-binding; @tbl:reproduction-artifacts].

The comparison conditions on a game, an ordered roster, a model source, and an observation
and action interface. For strategic opponents, changing the roster changes the induced
distribution of play. A head-to-head payoff estimates a quantity specific to that matchup.
When several agents share a table, each
reported pair contrasts the corresponding agents inside that same table. A comparison of
policy mechanisms also requires that any difference in model knowledge, available actions,
or training experience be declared. A wider action interface can change the value of a
policy even if the objectives are identical.

The design follows the distinction between a simulation's generating
mechanism, estimand, methods, and performance measures. Here the generating
mechanism includes the game rules, the shared deal schedule, and the peer
policies. The focal estimand is an expected payoff difference under that
mechanism. Training cost, decision latency, and model size describe the
methods and address separate performance questions. Changing the peer
roster changes the generating mechanism even if the game and estimand's
payoff scale stay the same [@morris2019simulations].

The generic harness reports roster pairs in left-minus-right order. The comparison CLI
places its selected reference first and reports **reference payoff minus baseline payoff**
for each other member of that table. A positive estimate means the reference earned more
in the recorded payoff units. The reported family consists of those reference contrasts
within the declared matchup.

The payoff contrast must match the game's objective. Hanabi assigns the
same team score to every seat. Its within-table payoff differences are
identically zero and cannot distinguish the contributions of the policies
sharing that score. A comparison of focal Hanabi policies would use the
difference in team scores across matched rosters that hold the other policies
fixed. Klondike has a solo completion outcome and needs a contrast across
policies on matched layouts. War supplies an automatic rule path for replay
and throughput checks. It has no decision at which an agent policy can
affect settlement. These distinctions follow from the rule contracts,
independently of how many games the engine or dashboard can open.

## Compare policy families with a matched focal tournament

The focal tournament fixes the clockwise peer roster relative to the
candidate. For every independent deal block, it substitutes each
candidate into each focal seat under the same deck stream and rule
variant. Changing only the focal policy makes the block estimand the
difference in focal outcomes between two otherwise matched rosters.
In Hanabi those outcomes are team scores. In Klondike they are
completion outcomes on matched layouts. In competitive games they
are the game's native seat payoffs. The study uses engine episodes
for every comparison. War reports a separate automatic rules
benchmark.

| Policy family | Decision calculation |
|---|---|
| GNN active inference | Update the seat-relative belief and rank the modeled controls from the shipped GNN arrays. |
| Rule-informed | Rank enabled actions from game-specific card, score, clue, or move features in the seat projection. |
| Rule-stochastic | Draw among the enabled actions using a softmax of the rule scores. |
| Uniform stochastic | Assign equal probability to each enabled action. |
| Neural reinforcement learning | Score each enabled action with a trained multilayer perceptron using the action type, rule score, and projected features. |
: Policy families entered in the evaluation roster of the committed
benchmark study. Each implementation receives the acting seat's
projection and chooses from the engine's enabled actions. The table
describes decision mechanisms and the interface shared during evaluation.
{#tbl:tournament-policies}

The neural policy uses episodic REINFORCE [@williams1992reinforce].
The packaged baseline has {{NEURAL_HIDDEN_UNITS}} hidden units and
uses {{NEURAL_TRAINING_EPISODES}} training episodes per decision game.
Training samples from the softmax over enabled actions. The update
uses a running baseline and averages decision gradients within an
episode. Its training signal uses a clipped normalized payoff with
public progress terms for Hanabi and Klondike. A game-specific
checkpoint records weights, source digests, supported seat counts,
and training seed. Evaluation uses frozen weights and raw game
payoff. Training and evaluation have separate seed namespaces. The
neural policy shares projected features with the rule family, so
this comparison conditions on that feature construction.

::: {.definition #def:focal-block title="Matched focal substitution"}
Let $Y_{gsa}$ be the raw outcome when candidate $a$ occupies focal
seat $s$ in deal block $g$, with the declared peer roster occupying
the other seats. If $b$ is the reference and $\mathcal S$ the
set of focal seats, the block contrast is

$$
D_g^{\mathrm{focal}}(a,b) =
\frac{1}{|\mathcal S|}\sum_{s\in\mathcal S}\bigl(Y_{gsa}-Y_{gsb}\bigr).
$$ {#eq:focal-block-contrast}

The sample mean of [@eq:focal-block-contrast] gives the candidate-minus-reference
contrast for those game, peer, and checkpoint settings.
:::

The tournament resamples whole blocks. It reports absolute payoff
intervals, candidate-minus-reference intervals, paired standardized
effects where defined, and Holm-adjusted tests for the contrasts
within a configuration [@holm1979sequentially]. Between-game payoffs have different scales and
meanings. They remain in their native units in the receipt. The
same checkpoint across many evaluation deals measures the policy
conditioned on that training run. Claims about an algorithm's
training variability require independently trained checkpoints
[@henderson2018rl; @agarwal2021rl].

The opening focal summary [@fig:strategy-focal-abstract] displays the sign of
the sample mean in [@eq:focal-block-contrast] and the decision from the
recorded Holm procedure. Each game and seat configuration defines its own
test family. The symbol for zero denotes a zero observed contrast. A contrast
that does not pass the threshold remains unresolved by that test. This view
preserves direction across outcomes with different meanings and units. The
native-unit figure [@fig:study-paired-payoffs] retains the effect estimates
and pointwise intervals for those same contrasts.

The fixed peer roster defines the environment for the focal estimate. A
comparison for a population of possible peers would average these
conditional effects with prespecified population weights. Empirical
game-theoretic methods such as policy-space response oracles use
cross-play payoff tables to select mixtures and train response policies.
Here each peer roster serves as an experimental condition, with the
evaluation deals drawn under that condition [@lanctot2017unified].

## Separate head-to-head expected score from native payoff

The study uses a distinct all-pairs round robin in two-seat Kuhn, Leduc,
Five-card Draw, Texas Hold'em, and UNO. Every sampled game deal is shared
across policy pairs and both seat assignments. The focal and head-to-head
experiments have distinct seed namespaces. The head-to-head runner checks
finite zero-sum settlement on every seating. For each seating, the higher
native payoff earns a win, equal payoffs earn half credit, and the lower
payoff earns a loss. The pair's block score averages the two seatings.
This construction removes payoff magnitude from the rating response. A policy can earn a
higher mean payoff through fewer large wins while scoring lower by this
definition.

::: {.definition #def:study-head-to-head title="Head-to-head expected score"}
For policies $a$ and $b$ in a specified game, define the Bradley–Terry
expected score [@bradley1952paired] as

$$
\operatorname{E}[S_{ab}] =
\frac{1}{1+\exp[-(\theta_a-\theta_b)]}
= \frac{1}{1+10^{-(R_a-R_b)/400}}.
$$ {#eq:study-rating}

Here $S_{ab}$ is the seat-averaged win, tie, and loss credit. The
Elo-scale coordinates $R_a$ are a linear rescaling of the fitted log
strengths $\theta_a$. Their origin is a convention shared within one game.
Equation [@eq:study-rating] gives the expected score, which includes
partial credit for ties.
:::

For each pair, write $L_{ab}$ for the number of seat legs and $W_{ab}$
for the sum of the credited scores across those legs. The batch fit minimizes
the logistic loss with a symmetric ridge penalty

$$
\sum_{a<b}\left[
L_{ab}\log\!\bigl(1+\exp(\theta_a-\theta_b)\bigr)
-W_{ab}(\theta_a-\theta_b)
\right] + \frac{\lambda}{2}\sum_a\theta_a^2.
$$ {#eq:study-rating-objective}

The fit in [@eq:study-rating-objective] centers the Elo-scale ratings at
the same reference value in each game. The report includes win, tie and
loss counts and obtains marginal intervals by resampling whole game deals
and refitting. Each resampled deal retains all pair outcomes and both
seatings. Regularization keeps the estimates finite for a pair with
complete separation. The model
approximates a common ordering and expected-score differences under this
roster. Matchup-specific differences can remain when policies have cyclic
advantages. Cooperative team score, solitaire completion, automatic rules
and house-bank outcomes retain their native estimands. Multiplayer
configurations retain the focal substitution design.

The direct matchup matrix [@fig:strategy-matchup-abstract] shows
$\widehat S_{ab}=W_{ab}/L_{ab}$ directly, with policies $a$ and $b$ named
in each row and one game per column. Policy $b$ receives the complementary
share of the available score. Let $\widehat P_{ab}$ be the fitted score from
[@eq:study-rating]. The signed residual $\widehat S_{ab}-\widehat P_{ab}$
measures how much the observed score differs from the one-dimensional fit.
The model is fitted on these same deals, so the residual describes in-sample
agreement. Prediction error requires separate evaluation deals, and claims
about cyclic play require inference over the relevant pair scores jointly.

For a prespecified directed cycle, the smallest advantage above half
credit measures the strength of the weakest edge. A joint check would
resample the same deal blocks across all its edges and assess all directed
contrasts together. Selecting a cycle after examining the matrix calls for
an independent set of deals or a procedure that accounts for the search
over cycles. The displayed cycle reports the observed pair scores.

## Separate training replication, held-out deals, and peer sensitivity

The robustness extension repeats the REINFORCE procedure from independently
initialized weights and training streams. It keeps the feature map, network
architecture, update rule, training budget, and training peer policy fixed.
Each completed checkpoint has its own training seed and digest. All
checkpoints stay frozen during evaluation, and the held-out deal schedule is
addressed in a separate seed namespace. A finite deck can produce the same
order by chance across schedules. The split separates the streams that
generate training and evaluation episodes.

Within each game and seat count, the focal experiment crosses each checkpoint
with the same held-out deals and the declared peer rosters. Every candidate
occupies every focal seat on each deal. Each nonfocal roster is held constant
while a candidate replaces the focal policy. The test rosters are fixed
experimental conditions, including team partners in Hanabi. Solo Klondike
contributes a matched layout comparison. The effect in each condition uses
the game's native objective and outcome unit.

::: {.definition #def:robust-focal title="Crossed checkpoint and deal contrast"}
Let $D_{sg}(a,b\mid r)$ be the seat-averaged payoff difference in
[@eq:focal-block-contrast] for checkpoint index $s$, deal block $g$, and
peer roster $r$. For a trained policy $a$, the study estimates

$$
\widehat\Delta_r(a,b)=\frac{1}{|\mathcal T||\mathcal G|}
\sum_{s\in\mathcal T}\sum_{g\in\mathcal G}D_{sg}(a,b\mid r).
$$ {#eq:robust-crossed-estimate}

$\mathcal T$ indexes independent training runs and $\mathcal G$ indexes
held-out deal blocks. The deterministic rule policy and GNN policy each
provide a fixed reference for a separate contrast.
:::

A checkpoint-specific interval resamples whole deals while holding that
checkpoint fixed. An interval for [@eq:robust-crossed-estimate] independently
resamples checkpoint indices and deal indices, with the sampled deal vector
shared across the sampled checkpoints. This row-and-column bootstrap
respects the crossed design [@owen2007pigeonhole]. For a contrast between
two fixed policies, a deal-only bootstrap uses the full matched block. The
intervals are pointwise. Peer sensitivity is the change in the observed
effect across the tested rosters, and seed sign counts summarize how many
of the tested checkpoints favor each comparator. Inference across an
opponent population would require its own sampling design.

The robustness round robin repeats the within-game fit for each independent
neural checkpoint. Each fit has the same fixed baselines and one neural
checkpoint. The fits share the deal schedule. Pairings between two fixed
policies can reuse the exact same seat-swapped outcomes. Changing the neural
checkpoint can shift the ratings of every policy because each fit is
relative to its roster. Conditional rating intervals resample duplicate
deals within a fit. A plotted range across the fitted point estimates
describes the observed variation across those rosters.

### What counts as a trainable parameter in each tested policy {#count-trainable-scalars-for-the-tested-policy-configuration}

For a neural checkpoint, the capacity count includes the input-to-hidden
weights, hidden biases, and hidden-to-output weights trained by the
optimizer. Evaluation freezes those scalars. The GNN play profiles update
belief state while their declared model arrays remain fixed. Their fixed
tensor cells are inventoried separately from the trainable count. Rule and
random policies also have a zero trainable count in this comparison, while
their algorithms and encoded features still determine behavior. Each
rating point is drawn at its exact trainable count. A shared coordinate
means that multiple policies use the same number of trainable scalars.

## Compare likelihood and transition learning on held-out deals {#compare-a-and-b-learning-at-matched-training-budgets-on-held-out-deals}

For each game and seat configuration, the learning study trains independent
replicates of the likelihood-only, transition-only, and joint GNN variants.
The neural policy uses the same seat schedule and stochastic rule peers.
Each arm collects its own trajectories because its moves can change which
observations arrive. Checkpoints retain the starting model and successive
completed-deal budgets from a single training trajectory. Fixed GNN supplies
a reference on the same held-out schedule at every budget. The GNN arms
share the fixed profile at checkpoint zero. The neural arm starts with
seeded random weights and uses episodic REINFORCE. The sample budget
matches completed engine episodes, which can differ in decision count.

Training and evaluation use different addressed seed domains. At each
checkpoint the evaluation rotates the focal policy through every seat on
each held-out deal. Each checkpoint is frozen while it plays. Variants and
checkpoints share the held-out deal blocks, with the same fixed peer rule
policy occupying the other seats. Klondike uses matched solo layouts. War's
automatic transitions sit outside the policy study.

Each plotted contrast is the candidate's seat-averaged native payoff minus
fixed GNN's payoff on the same held-out deal. The crossed bootstrap
resamples training runs and common held-out deals independently as in
[@eq:robust-crossed-estimate]. Seed-specific intervals condition on the
trained checkpoint and resample whole deals. Curves compare fixed budget
choices with pointwise uncertainty. With so few training runs the crossed
resampling distribution has few distinct sets of runs and understates
run-to-run variance, so these intervals are descriptive summaries of the
tested runs and are not tests of the training procedure. The receipt also retains evidence
counts and array changes, since collecting evidence can leave a normalized
column unchanged.

The same training run contributes several checkpoints, and the same held-out
deal can appear at every budget. Trends across checkpoint points therefore
use correlated observations. A contrast of improvement between two budgets
would use their difference within each training-run and deal pair, preserving
those pairs in resampling. Separately plotted pointwise intervals quantify
uncertainty at each budget.

## Compare policy cost under a common visible decision workload

A separate timing experiment uses an eager deal and a seeded stochastic
rule policy to generate each trajectory. Every candidate scores the same
projected observation and enabled actions at each acting seat. The GNN
candidate commits the driver action to carry the same observed action
history into its next belief update. This commit is timed separately from
recommendation. Other candidates time their action selection. Policy order
rotates across decisions. The receipt reports setup, reset, wall and
thread CPU time, and excludes warmup deals from the decision quantiles.
Quantiles describe the measured workload. They can change with the mix
of phases and enabled actions, so a different table size, runtime or
machine is a different cost measurement.
Nested timing studies can distinguish run-level variability from repeated
measurements within a run [@kalibera2013benchmarking].

We report trainable scalar weights and biases separately from fixed GNN
tensor cells. A neural weight count describes the fitted policy network.
The GNN count describes the executable declaration's likelihood,
transition, preference, prior and policy tensors. Both strategies may
perform fixed feature or action preparation in addition to their numeric
calculations. For a policy with a small network, evaluating every enabled
action can dominate the computation. For a GNN policy, the sizes and
dependencies of the state factors, modalities and action-conditioned
transitions determine the cost of each contraction and policy evaluation.
Let $K$ be the number of enabled actions, $d$ the number of input
features and $u$ the hidden-layer width. After feature construction, the
neural scorer evaluates its dense layer at each enabled action and
normalizes the scores, with work $O(Kdu+Ku+K)$. The rule-informed and
rule-stochastic strategies add a linear scan or softmax over the rule
scores. The GNN profile scores declared policies before mapping back to
concrete enabled actions. With $P$ policies, horizon $H$, $B_s$ transition
entries in one selected control slice per factor, and $M$ total
likelihood entries, its rollout contractions and predicted observations
contribute $O(PH(B_s+M))$ to the decision. Feature construction,
fixed-point state inference and legal action handling add separate terms.
The cost receipt exposes these workload dimensions and reports the
game-specific feature work. Parameter storage, measured latency and
payoff answer separate questions.

## Reuse deck orders across policies and rotate seats within each deal

![What changes when the same deal is played with seats exchanged? The design diagram follows one shuffled deck into both seat assignments. Later draws can differ when policies take different actions. Payoffs are averaged over the assigned seats in the game's native units, then differenced within the deal. A bootstrap draw keeps the assignments together as one observation. The design balances positions and couples the starting cards.](../../output/figures/duplicate_design.png){#fig:duplicate-design}

The harness addresses each deal by its experiment, matchup, and block identifiers beneath
the root seed. For an engine-backed run, each seating in a block receives the same deal
subtree. The game shuffles an eager deck from its deck stream. Each seat's policy randomness
uses a distinct child stream, and additional draws from that stream leave the deck sequence
unchanged. Eager shuffle fixes the initial physical order. Actions can still change which
cards a player eventually sees, such as when a player draws more cards, and those trajectory
differences belong to the policy contrast.

When duplicate dealing and seat rotation are enabled, each agent occupies each seat the same
number of times in a deal block. In heads-up play the schedule exchanges the two occupants on
the same deal. Larger rosters can use all permutations or cyclic rotations, with the choice
recorded in the match configuration. Turning off duplication or rotation yields one fixed
seating per block. Cyclic rotation balances each agent's exposure to each seat, and the
resulting comparison still conditions on that selected set of opponent arrangements. A fixed
seed and ordered roster reproduce the deck schedule across workers. Changing roster order
changes the matchup key. Pairing results from separate rosters would require a shared
deal schedule.

The current harness advances the block key and reuses the same local deal
index in every block. This matters for Hearts, whose setup uses the local
deal index to choose the pass direction. A Hearts comparison under this
schedule estimates payoff with the opening left pass, even as the shuffled
deck changes by block. The focal tournament varies the deal key across blocks, which also
varies the Hearts pass direction under the game's setup rule.

::: {.definition #def:deal-block title="Deal-block payoff contrast"}
A deal block contains every configured seating for one fixed chance stream. Let $Y_{g\pi a}$ denote the payoff to agent $a$ on block $g$ and seating $\pi$, and let $\Pi$ be the declared set of seatings. The block payoff $M_{ga}$ and the sample payoff contrast $\widehat{\Delta}_{ab}$ are

$$
\begin{aligned}
M_{ga} &= \frac{1}{|\Pi|}\sum_{\pi\in\Pi} Y_{g\pi a}, \\
D_g &= M_{ga}-M_{gb}, \\
\widehat{\Delta}_{ab} &= \frac{1}{G}\sum_{g=1}^{G}D_g .
\end{aligned}
$$ {#eq:deal-contrast}
:::

Each block contributes one contrast to [@eq:deal-contrast]. With independent blocks drawn
under the same game and policy conditions, the sample mean estimates the expected difference
averaged over the declared seatings. Under seat balance, each marginal seat contributes the
same weight to an agent's mean. Dependence between replays of the same deal remains inside a
block. The harness constructs fresh agents for each replay. An experiment in which agents
learn across episodes or continue through a shared shoe would require a replication unit that
preserves that dependence. Replaying the same root seed reproduces the same scheduled deals
and is a reproducibility check. Additional blocks provide additional draws under the
configured chance mechanism. The paired variance identity gives the consequence of sharing a
chance stream.

::: {.example #ex:seat-rotation-estimand title="A focal policy under a fixed peer rule"}
In a two-seat game, let $Y_{g,i}(a;r)$ be the payoff from putting
candidate $a$ in seat $i$ on deal $g$, with the other seat using rule
$r$. Use the same construction for baseline $b$. The focal contrast
averaged over the two assignments estimates

$$
\Delta(a,b;r)=\mathbb E_g\!\left[\frac12\sum_i
   \bigl(Y_{g,i}(a;r)-Y_{g,i}(b;r)\bigr)\right].
$$ {#eq:focal-roster-contrast}

Both assignments keep the initial shuffle from the same block. The
policy $r$ can respond differently to the candidate and the baseline,
because the observed history changes. Direct $a$ versus $b$ instead
puts those policies at the same table in both seat assignments. It
therefore has a different outcome and opponent design.
:::

$$
\operatorname{Var}(D_g)=\operatorname{Var}(M_{ga})+\operatorname{Var}(M_{gb})
-2\operatorname{Cov}(M_{ga},M_{gb}).
$$ {#eq:paired-variance}

Sharing deals can remove variation that acts in the same direction for both agents. The
covariance can be negative, particularly for opposing payoffs in a zero-sum game. Duplicate
seating can still cancel a positional effect when the swapped outcomes offset. The
statistical unit follows the design whether or not pairing reduces variance. More elaborate
control variates such as AIVAT combine a state-value heuristic with known
chance and policy probabilities to subtract zero-expectation corrections
from realized returns. The present analysis uses observed paired deal
returns as its estimator [@burch2018aivat].

Common random numbers couple the chance inputs for a specific
comparison. They address variation from which deals were sampled.
Seat rotation balances the positions over which that comparison is
averaged. Neither mechanism specifies a distribution of policies for
the other seats. To generalize across opponents one needs a roster
design with a population or a stated set of conditions, in addition to
more independent deal blocks. In a cooperative game the peer policy
also determines which signals and conventions a focal agent can use
[@glasserman1992guidelines; @hu2020otherplay].

## Measure uncertainty at the deal level and record the experiment budget

The harness reports episode-level payoff dispersion and computes each agent's mean-payoff
standard error from deal-block averages. For a contrast, each bootstrap replicate draws
$G$ of the observed $D_g$ values with replacement and averages them [@efron1979bootstrap].
The comparison's standard error is the sample standard deviation of those replicate means.
For requested confidence $c$, the marginal interval uses quantiles $(1-c)/2$ and $(1+c)/2$
of the uncentered replicate means. With few independent deals, those quantiles can be
unstable. Repeated resampling of a single observed block produces a point interval.

The standardized contrast is Cohen's paired $d_z$ [@lakens2013effect]. For $G>1$ and
positive sample dispersion $s_D$, it is

$$
s_D=\sqrt{\frac{1}{G-1}\sum_{g=1}^{G}(D_g-\widehat{\Delta}_{ab})^2},
\qquad
d_z=\frac{\widehat{\Delta}_{ab}}{s_D}.
$$ {#eq:benchmark-paired-effect}

The report writes JSON `null` and displays a dash for $d_z$ when a block standard deviation
is unavailable or zero, including a constant nonzero contrast. The raw payoff estimate
and its interval remain available. The denominator in [@eq:benchmark-paired-effect]
depends on the deal coupling and seating schedule, so two designs can produce different
$d_z$ even with the same mean payoff contrast.

The reference-family report tests a zero mean contrast using a separate, recentered
bootstrap. With $B$ resampled means $\widehat{\Delta}^{*}_j$ and observed
$\widehat{\Delta}=\widehat{\Delta}_{ab}$, its approximate two-sided $p$-value is

$$
p=\frac{1+\#\{j:\left|\widehat{\Delta}^{*}_j-\widehat{\Delta}\right|
\geq\left|\widehat{\Delta}\right|\}}{B+1}.
$$ {#eq:benchmark-bootstrap-test}

The helper returns one for a single block or an observed mean of zero. Add-one smoothing
in [@eq:benchmark-bootstrap-test] limits the resolution of the reported tail probability.
Holm's step-down adjustment applies to the reference family's test probabilities
[@holm1979sequentially]. Its inferential calibration depends on the quality of the
individual bootstrap approximations. Each displayed confidence interval retains its
marginal interpretation. The adjusted decisions and marginal interval endpoints can
therefore convey different information.

An optional sequential probability-ratio diagnostic in the harness reads the collected
blocks in schedule order. It assumes a prespecified nonzero alternative and a fixed
standard deviation for the block contrast. The full schedule runs before the diagnostic
is calculated, so the reported crossing point describes a prefix of an already collected
sample.

Per-decision wall time, pooled latency percentiles, and budget exceedances are measured by a
wrapper. A common cap standardizes the threshold used for reporting. Strict mode can fail a
run after a decision exceeds it. A wall-clock measurement is sensitive to machine load and
runtime scheduling, and a check after return cannot interrupt an uncooperative decision. The
process pool preserves episode order in its output, while elapsed times can vary with
contention. Policy return and compute cost therefore need separate interpretation.

A match receipt carries the command, configuration, seed, environment, driver identity,
per-episode payoffs, and grouped summaries. The receipt's top-level sample size counts
episodes, while the reported number of groups counts the units in [@eq:deal-contrast].
The payoff digest binds the ordered group and deal identifiers, seat assignments, and
payoffs. That allows a replay of the same configuration to be checked at the level of
outcome data. Timing, model contents, and the complete source tree require their own
provenance. The receipt substantiates the recorded matchup.
