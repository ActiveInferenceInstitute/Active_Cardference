# Executable GNN models for forecasts and legal decisions {#sec:gnn-binding}

## What a GNN declaration fixes about variables, factors, and action semantics

Generalized Notation Notation represents a generative model as a
structured text document. The original proposal connects linguistic,
visual, and executable representations so that a model can be reviewed
independently of a particular runtime [@smekal2023gnn]. In this
implementation, the document declares a model name, state space,
connections, parameterization, time, and ontology annotations. The
`Equations` section describes the model for readers. The renderer
implements the inference algorithm in [@sec:active-inference]. The
Cardference-specific extension, `CardGameBinding`, uses the `cards:`
namespace to record the game, deck description, focal seat, and
declared sources of the likelihood, transition, and preference arrays.
The engine still owns rules and legal moves. A model may deliberately
abstract a deck or rule that the engine simulates at greater fidelity.

::: {.definition #def:gnn-binding title="Model binding"}
A model binding connects a parsed GNN document to executable arrays
and a game-specific seat interface. Declared factor and modality indices
fix the model axes. The play profiles provide the arrays as literal
parameters. Analytical probes can supply arrays by derivation under an
explicit abstraction and, where applicable, an opponent policy.
:::

The storage convention for [@def:gnn-binding] puts the outcome or
successor-state axis first and the control axis of each transition last.
The dependency lists specify the order of the intervening axes.

$$
A_m\bigl[o,(s_j)_{j\in\mathcal A_m}\bigr],
\qquad
B_f\bigl[s'_f,(s_j)_{j\in\mathcal B_f},u_f\bigr].
$$ {#eq:gnn-layout}

In [@eq:gnn-layout], likelihood columns sum over observations and transition
columns sum over successor states, for every combination of parent states and,
for transitions, each control. The loader checks these shapes, the
declared dependencies, and probability normalization. It supplies a
single control value for a factor with no declared control. Missing
edges may leave dependencies implicit, while a declared edge that
contradicts the derivation is a conformance failure. The document's
preference scale and time horizon supply defaults. The binding API
also accepts explicit abstraction overrides, whose effective model
should be recorded alongside the document.

The remaining arrays use different index sets. Each $C_m$ assigns log
preferences to the same observation labels as the leading axis of
$A_m$. Each $D_f$ is a base prior on the current states of factor $f$.
The index of $E$ identifies a row of the enumerated policy table. If
$k_f$ is the number of control values for factor $f$ and $H$ is the
planning horizon, the table enumerates $(\prod_f k_f)^H$ control
sequences. Each row lists a control vector per modeled step, with
control columns in model factor order, including singleton columns
for factors with no declared control. Reporting this table makes
the entries of $E$ interpretable independently of engine action IDs.
Engine legality is applied at the actual decision as described in
[@sec:active-inference].

## How shipped model documents specialize the full game interface

Every registered game with player decisions has a shipped play
profile. Each GNN document declares its complete $A$, $B$, $C$,
$D$, and $E$ arrays and a seat-relative control vocabulary. The
profile can bind to any supported seat and table size. War remains
an automatic engine path with no player policy.

The play profiles use a latent outlook and a predicted consequence.
The outlook evolves from the previous outlook and is constrained by a
categorical cue from the acting seat. The consequence transition
depends on outlook and the control applied. Concrete engine moves
map to combinations of a semantic control and a move-specific cue.
For example, a Five-card Draw replacement mask contributes evidence
about the retained holding. A Hanabi clue uses the projected partner
hand, while a play uses the focal seat's own clue constraints. Other
games use their rule-specific public and private evidence. The codec
covers every enabled move and assigns each a position in the same
policy table used by the renderer.

The graphical abstract and the full tensor reference
[@fig:inference-atlas; @fig:kuhn-model-reference] use the same GNN
declaration as the agent in play.
In the likelihoods $A_0$ and $A_1$, rows are observation categories
and columns are the states of the parent factor. In $B_0$, rows are
successor outlooks and columns are current outlooks. The same current
outlook conditions each slice of $B_1$, whose rows give the forecast
consequences. Each slice fixes a move and its cue. The preference vectors
$C_0,C_1$ index the observation categories, the base priors $D_0,D_1$
index the factor states, and the policy prior $E$ follows the control
order in the transition slices. Together these arrays support the
opening queen calculation in [@eq:aif-kuhn-play-forecast].
[@sec:gnn-supplement] links the executable declaration and demonstrates how
to read a named transition slice, reproduce the score ordering of the
two openings, and use the fixed and adaptive profiles.

The literal transition and preference parameters are declared model
assumptions. The state space summarizes decision context and ordinal
decision value. Forecast labels such as “gains chips” denote a
favorable modeled consequence. A favorable fold cue can represent
avoided exposure even when the engine settles chips already committed
as a loss. The playable Baccarat cue rows express a prior assumption
about wager value. The separate exact Baccarat probe supplies the
physical coup outcome probabilities. Distinct moves can share a
modeled control and receive equal scores. The one-step policy rollout
is a bounded strategic baseline. The engine applies the full rules
and settles the original game.

The analytical GNN models for Kuhn, Blackjack, Leduc, and Baccarat
support controlled comparisons such as isolating the hit-or-stand
transition or enumerating baccarat outcomes under a finite shoe.
[@tbl:gnn-models] gives the scope of each derivation. In the Kuhn probe,
one can ask how a fixed opponent profile affects the forecast through the
encoded betting node. A separate statistical model would be needed to
infer rank-conditioned betting frequencies from a mixture of folds and
showdowns, where only some opponent ranks become visible
[@southey2005bayes].

| Document | Modeled decision and abstraction |
|---|---|
| Kuhn | The focal player's rank, opponent rank, and a coarse public betting node. The initial opponent prior excludes the focal rank. The node transition averages over opponent ranks and the terminal likelihoods marginalize over the collapsed paths. |
| Blackjack | Hit or stand under an infinite-shoe model by default. Observed hand and upcard condition the initial belief. The model excludes double, split, surrender, and the natural-blackjack bonus. |
| Leduc | Betting across a public state machine with a board reveal. Rank factors use independent uniform draws and a fixed opponent policy, an abstraction of the finite deck. |
| Baccarat | A wager chosen before a coup, with the outcome distribution enumerated under the modeled drawing rules and shoe. The model does not make a choice during the coup. |
: Model scope of the analytical GNN probes. {#tbl:gnn-models}

Finite sums and recurrences generate the tensors directly under the model's
assumptions. Product-of-marginals filtering and abstraction of the full
game each introduce a separate approximation. In Kuhn, for example, the
document names a learned opponent in its transition-source description. The current renderer
uses a supplied fixed opponent policy or the derivation's fixed
default. The generic Dirichlet learner belongs to the separate
single-factor path. The binding receipt retains both the declaration
and the effective derivation metadata, including the opponent policy
name when present. Model Lab labels these probes separately from the
play profiles. The trajectory audit follows the profiles used during
play. [@fig:game-capabilities] relates that coverage to the game
catalog and classical evidence.

## Reading bound tensors and predictions before observing a hand {#reading-a-runtime-tensor-and-its-base-prior-predictions}

Model Lab selects the shipped documents by expected byte digest,
parses the verified snapshot, and invokes the same game-specific
binding and NumPy renderer used to build a model. Its default
inspection exposes every executable entry together with the tensor
shape, ordered axes, labels, derivation settings, and policy table.
The record retains the declared shape and parsed values where
available. For example, the Kuhn document prints its uniform initial
rank vector in rounded decimal form, while the runtime constructs a
uniform probability vector from the rank count. A declaration can
also leave a tensor implicit, as with the static transitions of the
rank factors. Showing the two sources separately makes it possible to
see which data came from the document and which came from the
derivation.

Let $T[i,x]$ denote an exported array with leading index $i$ and all
remaining indices collected in $x$. For probability arrays, the
inspector reports the number of slices, the range of individual
entries, finiteness, and the largest deviation from a unit sum.

$$
\delta(T)=\max_x\left|\sum_i T[i,x]-1\right|.
$$ {#eq:gnn-normalization}

For $A$ and $B$, [@eq:gnn-normalization] checks each conditional
distribution across its outcome or successor-state axis. For $D$ and
$E$, it checks the entire prior vector. These checks use floating-point
tolerances. The corresponding check for $C$ is finiteness, because
the stored entries are scores in log space. A stochastic column can
still encode the wrong event or a placeholder for a move that is
illegal in the engine. A tensor's SHA-256 digest covers the array
entries serialized as little-endian double-precision values in C
order. Verification of the semantics also requires the independently
reported shape, axis labels, and binding provenance. The tensor
digest and the document digest identify different byte sequences.

![Conditional distributions in the analytical GNN probes. The rows give observations or next states, and the columns give the conditioning state. Kuhn conditions on the public betting node with focal queen and opponent jack fixed. Blackjack gives the next hand after a hit during play, with hard sixteen outlined and its bust probability called out. Leduc maps the modeled board category to its observation. Baccarat gives settlement by wager for a resolved tie. Color encodes probability on the same scale across these deterministic runtime tensor slices.](../../output/figures/model_tensor_atlas.png){#fig:model-tensor-atlas}

The slices in [@fig:model-tensor-atlas] retain each model's variable
order. A selected view exposes the pattern of an actual runtime
column or matrix, while the export permits checking the unshown
slices. In the blackjack hand transition, for example, the previous
hand, round phase, and hit-or-stand control have separate axes. The
hand labels distinguish hard and soft totals that share a numerical
value.

![Declared forecasts in the playable GNN models. Each panel fixes the first listed move class under the neutral cue. Read down a column for the distribution over successor consequence categories conditional on the current latent outlook. Cell color uses the full-precision transition probabilities exposed by Model Lab, and the text rounds them for comparison. Each column belongs to a deterministic model tensor, with categories for ordinal decision value.](../../output/figures/play_transition_atlas.png){#fig:play-transition-atlas}

In [@fig:play-transition-atlas], each column is the forecast distribution
after a specified control and cue, conditional on the latent outlook. The
consequence modality reads this factor through an identity likelihood.
A uniform weight vector represents absence of observed future
consequences. Its expected log likelihood is constant across the forecast
states under the renderer's symmetric probability floor. Beliefs about
consequences therefore carry the influence of earlier moves through the
transition without taking a future outcome as current evidence.

For an observation modality $m$, the base-prior prediction contracts
its likelihood tensor against the base factor marginals. Model Lab
uses the renderer's ordinary expected-observation contraction with
the $D$ arrays. For each predicted observation vector $p_m^D$, it
reports the number of positive entries and the Shannon entropy in
bits [@shannon1948mathematical].

$$
\begin{aligned}
p_m^D(o)&=\sum_{s^{\mathcal A_m}}A_m(o\mid s^{\mathcal A_m})
                        \prod_{f\in\mathcal A_m}D_f(s_f),\\
H_2(p_m^D)&=-\sum_{o:\,p_m^D(o)>0} p_m^D(o)\log_2 p_m^D(o).
\end{aligned}
$$ {#eq:gnn-prior-predictive}

The entropy in [@eq:gnn-prior-predictive] uses the standard
zero-probability convention. The implementation evaluates the
logarithm with the renderer's numerical floor and converts from nats
to bits. These are marginal predictions before conditioning on a
particular hand or applying a policy. The entropy can describe how
spread out the model's initial observation distribution is. It is a
different quantity from the mutual information in the policy score
and from the posterior uncertainty of an opponent's card at a
specific decision.

![Predicted observations under the analytical probes' base factor priors. Each strip shows one modality in tensor order. Gray marks positions outside its category list, and white marks categories with zero probability. The points give Shannon entropy in bits. The support column counts positive-probability categories out of the total. The Leduc board prediction concentrates on the category for no board card yet. These predictions marginalize the likelihood before conditioning on a hand or applying a policy.](../../output/figures/base_prior_predictive.png){#fig:base-prior-predictive}

In [@fig:base-prior-predictive], modalities with a deterministic
initial readout contrast with modalities whose initial prediction
spreads probability over categories. The same model may yield a
concentrated posterior after the focal player's hand is observed.
That update uses the conditioned inference path in
[@sec:active-inference].

## How pinned parsing and backend checks establish structural and numerical agreement

The application verifies each shipped GNN document's byte digest and
parses it with the pinned upstream `generalized-notation-notation`
distribution. Cardference reads the card-game binding metadata from the
same declaration. It binds the parsed variables, connections, and numeric
parameters to its state labels and game encoders. The resulting model
uses the NumPy backend by default for play, and Model Lab inspects the
same bound arrays. `specs/gnn-pin.json` identifies the upstream release,
source commit, and parser-file digests. The loader checks the installed
distribution version and the pinned parser files before parsing
[@friedman2026gnn].

The conformance gate compares this runtime with a model bound from
Cardference's local reference reader. Both readers receive the same
document snapshot. The gate checks the structure, declared parameter
values, and upstream semantic, transition-orientation, and consistency
diagnostics. It also compares the bound tensors, factor dependencies,
and policy table. Starting from each model initializer, it runs NumPy
state and policy inference on synthetic observations using shared modeled
controls. The receipt records the document digest and the agreement in
state posteriors, policy probabilities, signed expected free energy, and
propagated priors. For the analytical examples, the binding derives
arrays under the specified game assumptions. The seat-level audit
separately checks decisions using live game observations and legal moves
[@fig:gnn-execution-paths; @fig:model-inference-audit].

![How Cardference runs and checks a GNN declaration. The application reads verified document bytes with the pinned upstream parser. Cardference binds the parsed structure and parameters with the card-game metadata, and NumPy updates beliefs and scores policies using the engine's seat evidence. Model Lab inspects the bound arrays. The conformance gate compares this binding with the local reference reader on the same document and runs both models with synthetic observations and shared modeled controls. The receipt identifies the source document and comparison. Separate fixtures exercise optional pymdp.](../../output/figures/gnn_execution_paths.png){#fig:gnn-execution-paths}

GNN's `run_pymdp_simulation` reference entry point consumes a categorical
likelihood with observation and state axes, along with its associated
transition, preferences, and priors. Cardference binds the declaration's
indexed tensors and applies the engine's seat observations and legal moves
through its own game adapter [@friedman2026gnn].

A normalized tensor also needs a consistent interpretation. For example,
permuting two forecast outcome categories in a likelihood can preserve its
shape and column sums. If the matching preference scores retain their old
order, the policy can assign value to the wrong outcome while both parsers
still agree on the document. Model Lab exposes the named axes and their
values. The trajectory audit separately exercises the observation encoder
and the mapping from enabled moves to controls.

The optional pymdp backend calls the `Agent` API of `inferactively-pymdp`
on Cardference's bound arrays [@heins2022pymdp; @pymdp2026software]. The
pymdp constructor infers factor cardinalities from self-parent transition
axes. When a factor lacks that axis, the adapter repeats the same
conditional table across the added self-state positions before
constructing the pymdp agent. Marginalizing the added axis leaves the
original transition probabilities. The extension is local to the pymdp
adapter.

Equivalence fixtures compare NumPy and pymdp factor posteriors, policy
probabilities, and signed expected-free-energy scores in double
precision for analytical Kuhn and Blackjack. A Kuhn sequence also checks
empirical prior propagation. Additional fixtures check those quantities
over synthetic cue sequences for every shipped fixed play model. The
reported play and learning experiments used Cardference's local reader
and NumPy at their recorded source revisions, with legal moves supplied
by the engine. Their archived receipts identify those runs. The current
conformance gate tests agreement across readers [@tbl:reproduction-artifacts].

The structural tests check the declared dimensions against the
bound tensors, posterior sizes, and policy table for each document.
These tests use controlled observation vectors. The trajectory
audit also exercises the actual game encoders and action mappings. The
inspection tests compare the exported entries, axis sizes, policy
row order, byte encoding, and base-prior predictions with a model
bound directly from the same document. A separate byte-change test
checks that editing the document invalidates inspection. These
integration tests share the underlying derivation, so their scope
is fidelity to that derivation. The deterministic inference audit
adds a direct joint enumeration reference for the state update and
independent prior propagation and policy-score calculations. Payoff comparisons and
equilibrium claims require game-level evidence under the declared
rules and matchup.
