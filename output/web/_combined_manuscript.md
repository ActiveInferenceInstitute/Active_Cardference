```{=html}
<div id="paper-frontmatter" class="paper-frontmatter">
```

```{=html}
<div id="paper-frontmatter-1" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:1
```

# What each seat can see and do

![An illustrative Kuhn hand after the opening bet. The engine holds both private cards, the undealt stock, and the public betting state. Each seat's observation retains its own card and the public bet. Card backs mark withheld identities. The responding seat receives fold and call as legal actions. A human or agent proposes a move. The engine checks legality and appends the events emitted by the rule hook. Authorized replay reconstructs the state from the initial snapshot and the complete sequence of logged changes, including the private deals.](../figures/engine_atlas.png){#fig:engine-atlas}

```{=latex}
% template-paper-frontmatter-end:1
```

```{=html}
</div>
```


```{=html}
<div id="paper-frontmatter-2" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:2
```

# Graphical abstract of two audited Kuhn decisions

![Two audited openings from the same Kuhn model. Each private card updates the latent outlook. For each legal move, the forecast gives the probability of losing chips, gaining chips, or seeing little or no change, conditional on its encoded cue. Score S adds expected log preference and state information gain in nats before rounding. The preference normalizer cancels in the difference between these moves. With equal legal-policy priors, the higher score selects pass with the queen and bet with the king in these opening cases.](../figures/inference_atlas.png){#fig:inference-atlas}

```{=latex}
% template-paper-frontmatter-end:2
```

```{=html}
</div>
```


```{=html}
<div id="paper-frontmatter-3" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:3
```

# How does a policy change payoff?

![Each row compares candidate policies with deterministic rules on matched deals. The focal policy rotates through seats while the other policies stay fixed. A dot marks a difference passing the within-row Holm adjustment. Payoff units vary by game, so compare signs across rows and magnitudes within a row.](../figures/strategy_focal_abstract.png){#fig:strategy-focal-abstract}

```{=latex}
% template-paper-frontmatter-end:3
```

```{=html}
</div>
```


```{=html}
<div id="paper-frontmatter-4" class="paper-frontmatter-page">
```

```{=latex}
% template-paper-frontmatter-begin:4
```

# Which opponent changes the result?

![Each cell shows the first policy’s share of points against the second, with a pointwise interval resampled by deal. A draw earns half credit. The arrows trace an observed Five-card Draw cycle. Pair-specific scores cannot establish a universal ranking.](../figures/strategy_matchup_abstract.png){#fig:strategy-matchup-abstract}

```{=latex}
% template-paper-frontmatter-end:4
```

```{=html}
</div>
```

```{=html}
</div>
<div id="paper-body" class="paper-body">
```

```{=latex}
% template-paper-frontmatter-body
```

# Abstract

In a card game, a move changes what a player can earn, learn, and show
to other seats. Cardference is a Python framework for tracing those
changes from a recorded deal to an agent's legal choice. Its engine
records replayable transitions and supplies each acting seat with the
observations and actions permitted by the rules. An encoder connects
that interface to an executable model in Generalized Notation Notation
(GNN). A worked Kuhn poker hand shows how a rank changes an ordinal
forecast, and how preferences and predicted information gain enter
the choice. A separate Bayesian calculation shows what a public bet
can reveal about an opponent's card under a specified strategy.

Combinatorial, equilibrium, and seeded simulation checks test specific
consequences of the game and scoring rules. An independent calculation
checks beliefs and policy scores for
423 decisions across 15
game and seat configurations. Comparisons with deterministic rules,
stochastic rules, uniform random play, and neural reinforcement learning use
12,800 matched focal episodes and
6,400 head-to-head episodes. In Five-card Draw,
fixed GNN earned 64.1% of the available
score against the neural policy. The rating fitted to the whole roster
assigned that pairing 44.0% for GNN,
illustrating how a common ordering can obscure a matchup.

The learning study records 11,520 training episodes
and 50,816 held-out episodes. Joint likelihood and
transition learning had positive mean contrasts against fixed GNN in
7 configurations, zero contrasts in
3, and negative contrasts in 5.
The pointwise intervals included zero in 14 of
15 configurations. Executable declarations, a tensor
inspector, and archived results let readers trace a comparison to the
model, opponent roster, and deals that produced it.

**Keywords** active inference, card games, expected free energy, imperfect information,
Generalized Notation Notation, reproducible benchmarking

**Suggested citation.** Friedman, D. A. (2026). *Active Inference at the Card
Table: Generalized Notation Notation Models, Game Replay, and Matched-Deal
Experiments* (Preprint v1). Zenodo. <https://doi.org/10.5281/zenodo.24837982>

GitHub repository: <https://github.com/ActiveInferenceInstitute/Active_Cardference>



---



# Why card play tests inference from private observations {#introduction}

## One opening bet and two seat-specific views {#one-bet-two-views-of-the-table}

In the audited king case in [@fig:inference-atlas], the opening
player holds a king and can pass or bet. The king wins at showdown. The
player still has to choose before seeing how the opponent will respond.
Here the shipped active inference agent bets. The graphical abstract
traces both audited openings from rank evidence to a legal move. The tensor reference
[@fig:kuhn-model-reference] gives the arrays needed to reconstruct
the choice, from the rank likelihood to the forecasts for pass and bet. The
engine illustration picks up after an opening bet and shows the two
players' different views of the table. The responding player sees their
own rank and the bet, with fold and call as the available moves. The
complete engine state includes both ranks and the undealt card. Replay
reconstructs it from the recorded snapshot and event log [@fig:engine-atlas].

That separation is the starting point for Cardference. The engine uses
the hidden cards to determine the winner at showdown. A player can only
forecast outcomes from their observations and the assumptions of their
model. Von Neumann and Morgenstern used simplified poker to analyze
bluffing, and Kuhn's extensive-form treatment formalized which histories
a player can distinguish at a decision. A bet is public in both Kuhn
and Leduc, but its evidential weight depends on a model of the bettor.
Bayes' Bluff makes that dependence explicit by learning an opponent
strategy from both showdowns and folded hands, integrating over private
cards when they remain hidden [@vonneumann1944theory; @kuhn1950poker;
@kuhn1953extensive; @southey2005bayes].

The same distinction helps explain why different card games test
different aspects of a decision model. A public board card in Leduc
changes the distribution of unseen cards through sampling without
replacement. The draw count in Five-card Draw is also public, but it
reflects the opponent's choice of replacements. A Hanabi clue can be
chosen to help a partner identify a card in their own hand. In Blackjack,
the subsequent dealer decisions follow a specified rule. These settings
range from chance and fixed responses to competition and communication.
They share a need to specify which observations the rules disclose and
which regularities the model assumes [@southey2005bayes; @bard2020hanabi;
@foerster2019bad; @baldwin1956optimum].

An action can thus do several jobs in the same game. It changes the
state, it can change what the acting seat will observe, and it can
become evidence for someone else. A card game makes these effects
inspectable. The rules specify who can see a rank and when a bet
becomes public. The model specifies what that rank or bet implies.
The evaluation supplies a third design choice: what happens when a
particular agent, with that model, plays a particular roster on a
recorded set of deals.

## How a private rank and public history shape a legal move {#from-a-private-rank-to-a-legal-move}

A partially observable Markov decision process organizes one seat's
decision around a belief over hidden states. Given peer policies and
a state sufficient to represent their relevant history, that process
can describe a focal seat in a larger strategic game. Other
formulations represent the agents themselves inside the state.
Interactive POMDPs, for example, allow beliefs over others' models and
potentially their beliefs. Cardference's shipped Kuhn play model takes
a compact approach. Its state consists of a latent outlook and a
predicted consequence. The analytical Kuhn probe exposes a different
choice of representation by modeling the focal rank, opponent rank, and
a coarse betting node under a specified opponent policy
[@kaelbling1998planning; @hansen2004dynamic; @gmytrasiewicz2005interactive].
The modeling assumptions for both are given in [@sec:gnn-binding].

Analytical studies can make the dependence of behavior on model design
explicit. Demekas, Heins, and Klein study pairs of active inference
agents that track joint choices in the Iterated Prisoner's Dilemma.
Their model connects changes in play to the assumed rewards and
learning rates [@demekas2023ipd]. Cardference asks a complementary
question in games that also admit private chance outcomes, asymmetric
observations, and rule-dependent legal actions. Which parts of a
decision can be reconstructed when the game, interface, and belief
architecture are all specified? The answer must identify the target of
inference. A forecast of the ordinal consequences of betting and a
posterior over the opponent's hidden rank are different objects, even
when both inform a decision at the same table.

The play agent loads the likelihoods, transitions, preferences, and
priors from its Generalized Notation Notation (GNN) declaration. The
application parses the shipped files with the pinned upstream GNN
package. Cardference binds the parsed structure and parameters to the
game and runs the resulting model with its NumPy backend. The conformance
workflow compares this binding with the local reader used in the archived
studies [@smekal2023gnn; @friedman2026gnn]. The binding and conformance
paths are described in [@sec:gnn-binding].

At a decision, the runtime encodes the acting seat's view and maps each
legal move to a modeled control. It updates the belief from the encoded
observation and propagates it to the next decision using the control
actually executed. The renderer projects the current belief through each
candidate control and uses expected log preference, predicted state
information gain, and the policy prior to rank those candidates
[@dacosta2020discrete; @smith2022tutorial]. In the king example, the pass
and bet forecasts can be reconstructed from the corresponding
transition slices in [@fig:kuhn-model-reference]. The calculation and
a worked queen decision are given in [@sec:active-inference].

Expected information gain measures how much a predicted observation
would resolve uncertainty about the states in the model. Classical
information-value analysis asks how much an observation improves
the expected payoff of a subsequent choice. Both depend on predictions
about what the player can observe. The one-step Kuhn profile values
information about its declared categories within the same calculation
that values preferred consequences. Estimating how much a bet reveals
about an opponent's actual rank would require a model that represents
that rank and its connection to the observed action
[@lindley1956information; @howard1966information; @friston2015epistemic;
@millidge2021whence]. The optional learning variants retain the play
model's states and objective and fit its observation likelihoods,
transitions, or both from seat-visible play and settlement. Frozen
evaluations hold the fitted parameters fixed while beliefs continue to
update within each deal [@sec:benchmark-methods].

## Poker solving and the purpose of a play model

Poker research offers several ways to make the concealed state
computationally tractable. Sequence-form methods encode a strategy through
its action sequences. Counterfactual regret minimization updates choices
at information sets and supports equilibrium approximation through
self-play in two-player zero-sum games with perfect recall. Its sampling
variants estimate regret updates from sampled parts of the game tree.
Game isomorphisms can yield smaller games from which equilibria of the
original game can be recovered. Other abstractions trade fidelity for a smaller decision
problem, and a finer abstraction can yield a more exploitable strategy
when both policies are evaluated in the full game [@koller1996sequence;
@zinkevich2007regret; @lanctot2009montecarlo; @gilpin2007lossless;
@waugh2009abstraction].

The aim of a representation also determines which comparison is useful.
Heads-up limit Hold'em was essentially solved using regret minimization.
In heads-up no-limit play, DeepStack combines lookahead with learned
continuation values, and Libratus combines a blueprint strategy with
nested subgame solving. ReBeL organizes
search around beliefs derived from public observations and the players'
policies. Neural Fictitious Self-Play learns an approximate best response
and an average strategy from self-play and tests equilibrium approximation
in Leduc. These studies make explicit choices about what is represented,
how far the agent plans, and what outcome counts as evidence of success
[@bowling2015holdem; @moravcik2017deepstack; @brown2018libratus;
@brown2020rebel; @heinrich2016nfsp].

Given a seat encoder and a declared forecast model, what decisions does
active inference produce, and what outcomes follow when those decisions
drive play? The Cardference engine applies the selected moves and settles
each deal under the declared rules. A tabular oracle supplies policy-value
and best-response checks in the small poker games. The matched
experiments compare the implemented play profiles with deterministic
rules, stochastic policies, and a neural policy trained through
reinforcement learning. OpenSpiel, RLCard, and PettingZoo supply related
environment and agent interfaces. Comparing implementations across these
frameworks requires agreement on the game rules, seat visibility, action
semantics, and payoff units [@lanctot2019openspiel; @zha2020rlcardijcai;
@terry2021pettingzoo]. The oracle and benchmark results are reported in
[@sec:classical-results].

## What replay, inference audits, and matched deals establish {#what-the-evidence-supports}

Cardference separates the claims in [@tbl:cardference-evidence-map] so
that each can be checked with the appropriate evidence. The rule
evidence uses exact enumeration, tabular policy values, and
seeded simulation to check specific rule and payoff consequences. Replay
checks verify that an event record reconstructs the state. The inference
audit independently enumerates the joint states of the declared play
model on recorded decisions and recomputes the prediction and policy
arithmetic. That comparison tests numerical agreement for the encoded
inputs. Testing forecasts against realized game outcomes, or testing
what the information term contributes to play, requires separate
comparisons [@fig:validation-atlas; @fig:model-inference-audit;
@sec:limitations].

The policy comparisons ask what happens when an agent is substituted
into a named table or plays directly against a named opponent. In the
focal design, candidates face the same deal orders and rotate through the
same seats against fixed peer policies. Deal blocks keep dependent outcomes
together when estimating uncertainty. The direct-matchup design preserves
opponent-specific scores that can be lost in a fitted rating. The
focal and matchup figures summarize these different outcomes alongside
their results [@fig:strategy-focal-abstract; @fig:strategy-matchup-abstract].
Peer and checkpoint comparisons further define the conditions under
which a result travels. A Hanabi partner can interpret identical moves
under a different convention, and competitive opponents may favor
different strategies in different pairings
[@glasserman1992guidelines; @hu2020otherplay; @balduzzi2018evaluation].

| Question | Evidence | Interpretation |
|:---|:---|:---|
| What can a seat observe, and can a hand be reconstructed? | Paired seat projections and replay of complete event traces [@sec:game-model; @sec:engine] | The observation and replay contracts for the specified rules |
| Does the program calculate the declared beliefs and scores? | Tensor inspection and independent arithmetic on recorded decisions [@sec:active-inference; @sec:gnn-binding] | Agreement for the supplied model and inputs |
| What changes when a policy plays these deals? | Matched focal and head-to-head designs [@sec:benchmark-methods; @sec:classical-results] | The outcome contrast under the tested rules, policies, and peers |
| What can be checked again without generating new play? | Retained receipts and ordered learning blocks in [Reproducing the results](#reproducibility-and-research-artifacts) | The reported summaries and variation within the retained evidence |

Table: Evidence map for the Cardference study. The same replayable seat
interface connects the analysis, while each row addresses a different
question. {#tbl:cardference-evidence-map}

The manuscript proceeds from the game and seat interface to the
executable model, then to benchmark design and results. Model Lab lets
readers inspect the tensors or follow a decision at the table. The
reproducibility materials connect those views and the figures to the
declarations, commands, and receipts that support them.



---



# What the validation establishes about rules and model calculations {#sec:validation-snapshot}

The validation suite asks whether known consequences of a particular game or deck can be
recovered before a policy comparison is interpreted. Its records use several routes. Exact
enumeration checks the declared chance and settlement rules. An independent solver checks
whether a rule implementation can reproduce the payoffs of a reference strategy. A
fixed-seed simulation checks a sampled quantity against a declared acceptance rule. The
routes have different error sources, so the acceptance check and any sampling uncertainty
are reported separately. The validation atlas [@fig:validation-atlas] brings together
examples from these routes.

The blackjack record uses a 6-deck shoe, a dealer who stands on all
seventeens, a natural payout of 1.5 to one, and the committed basic-strategy
chart. Over 1,000,000 independently shuffled rounds, the estimated **player
return** per unit initially wagered is -0.4612% with a standard error of
0.1142 percentage points. The record calls this the house edge
using the player-payoff sign convention. Its normal-approximation interval runs from
-0.6851% to -0.2373%. The acceptance band spans
-0.6000% to -0.1000%, and the record uses
-0.4000% as a separate literature-based reference point
[@baldwin1956optimum; @griffin1999theory]. The estimate falls in the acceptance band and the
record reports 7 acceptance checks passed. The band
defines a regression tolerance. The interval describes sampling error in the measured return
under the implemented rules and policy.

The other records anchor different parts of the framework. Baccarat exercises the drawing
tableau and payouts by enumerating all reachable card-value sequences without replacement.
Kuhn poker supplies an analytic equilibrium value for comparison with the tabular oracle.
Leduc supplies a board-reveal problem with a larger game tree and a numerical solver.
In both cases, the oracle represents information sets independently of the engine. Exact
enumeration evaluates specified policies and best responses on that tree. A small best-response
gap supports the approximate equilibrium of the oracle policies under those rules. Evaluating
those policies through the engine checks how it implements the same rules. The shipped GNN
play policies enter the separate comparative study
[@kuhn1950poker; @southey2005bayes; @johanson2011accelerating]. Poker frequencies
check hand classification over exact combinatorial spaces. War and shuffle
diagnostics exercise repeated positions,
multiplicities, and seed addressing. The results chapter describes the scope of
these classical validation records.

![Examples of three validation designs. The Blackjack panel shows player return per unit initially staked for 1,000,000 independently shuffled rounds. Its interval describes sampling uncertainty, the shaded band is the acceptance range for the mean, and the dashed line is the recorded literature reference. The Baccarat bars give exact house edges checked by an independent analyzer, with paired seeded engine and rule-core checks for the fixed banker and tie wagers. Each shuffle point is the largest marginal position discrepancy for one deck divided by its own calibrated cutoff. These designs check distinct properties of the declared rules and sampler.](../figures/validation_atlas.png){#fig:validation-atlas}

The numeric claims are rendered from the committed JSON records using
`docs/manuscript/hydration_bindings.json`. For example, the blackjack record's SHA-256 prefix is
3b3eda30. Hydration verifies the full digest and the field selected
for each value. Each record gives its generating command and the inputs relevant to its
calculation. The benchmark design chapter defines which changes in agent
behaviour can be attributed to a specified policy contrast.

A probability interval, an acceptance range, and a numerical tolerance
serve different purposes. The interval summarizes uncertainty over the
sampled Blackjack rounds. The range gives the rule-specific criterion
for accepting the sampled mean. In a deterministic enumeration or
inference calculation, a discrepancy threshold instead bounds numerical
agreement for a stated input. The inference audit uses that last kind of
check and compares model calculations on recorded decisions
[@fig:model-inference-audit].



---



# Extensive games, private cards, and seat information {#sec:game-model}

## Card types, physical instances, and the histories that place them

An extensive-form description separates the game history, the next actor, and
the information available when that actor chooses. This is the distinction
introduced by Kuhn and carried into modern game-simulation interfaces
[@kuhn1953extensive; @lanctot2019openspiel]. In Active Cardference, a history
includes chance resolutions, card operations, and agent actions. A terminal
history has a utility vector indexed by seat. A dealer may be implemented as
an automatic rule, so the seated utility vector need not sum to zero. The game
specifies when the episode ends and how it settles.

::: {.definition #def:card-placement title="Deck and placement"}
Let $\mathcal{T}$ be the finite set of card types in a declared attribute
schema. A type $t$ has multiplicity $m_t$, giving a set of physical instances
$\mathcal{C}=\{(t,j):t\in\mathcal{T},\,1\le j\le m_t\}$. A placement assigns
each placed instance to one zone and, where the rule requires it, to a
position within the zone. A game state also carries counters and visibility
grants. For a complete placement in zones $\mathcal{Z}$, the instance sets
$C_z$ satisfy

$$
\bigsqcup_{z\in\mathcal{Z}} C_z=\mathcal{C}.
$$ {#eq:card-conservation}
:::

A rank and suit identify a type in a standard deck. Two matching cards in a
multi-deck shoe still have distinct instance identities. The implementation
builds types from ordered attributes and integer multiplicities in
`core/deck.py`. It keeps physical instance IDs separate from type IDs,
including in decks whose multiplicities produce gaps in the instance IDs.
`core/zones.py` checks that a placed instance belongs to the deck and occurs
at most once. A declared starting state may be partial. When a complete
placement is given, the primitive operations that move or reorder cards
preserve [@eq:card-conservation]. A move removes its selected
instances from its source and appends those same instances to its destination.
A shuffle permutes the contents of its target zone.

Let $H$ be a prefix-closed set of histories for a fixed deck, rule
configuration, and episode horizon, and $Z\subset H$ its terminal histories.
At $h\in H\setminus Z$ the rules specify a seat or an automatic transition.
The engine represents the current world by $s(h)$. Different histories can
reach the same placement, for example when the same cards have been exposed
in different orders. Retaining a transcript allows a policy to use those
past observations. The engine's step cap bounds execution and raises a
separate error when exceeded. Settlement remains a game rule.

::: {.definition #def:card-game-experiment title="Extensive game and replay state"}
Fix a deck and declared rules. A game comprises the seats $I$, the
histories $H$ and terminal histories $Z$, and an actor map $\iota$ on
nonterminal histories. At a chance node, $p_c(\cdot\mid h)$ is a
conditional distribution on its permitted successors. A deterministic
rule step has a single successor. Each acting seat $i$ receives its
information history $q_i(h)$ and the rule-defined legal actions. At
$z\in Z$, settlement assigns a payoff $u_i(z)$ to each seat. The
implementation represents these histories through a current state
$s(h)$ and a log of operations.
:::

The chance law specifies how histories can occur. The recorded shuffle
and deal events identify which chance realization occurred on one run.
In Kuhn poker, changing the unused rank can leave an acting seat's
decision unchanged while changing which private rank wins at a call.
The rule that computes the payoff still uses both private cards. A
house-banked game can give the seated players an aggregate nonzero
payoff because a bank outside the seat vector receives the other side
of the transfer. The payoff convention belongs in the game declaration
before policies are compared.

## A modular catalog joins deck recipes to the games that consume them

The deck registry describes what can exist at the table. The game registry
describes what those cards can do. A recipe can list cards explicitly, take
a product of ordered attributes, filter candidate types, combine recipes,
or repeat a deck into a shoe. Type multiplicity distinguishes repeated
faces from distinct physical instances. Repeating a deck multiplies its
instance count and preserves its type count. Each game declaration chooses
a concrete recipe. Hearts and Klondike use the same French deck as the
full-deck poker variants, with their own zone, transition, and scoring
rules. A deck can also have a valid construction before any game consumes it.

::: {.definition #def:catalog-binding title="Deck-to-game binding"}
Let $\mathcal{D}$ denote the catalog of resolved recipes and $\mathcal{G}$
the catalog of game declarations. The binding $d:\mathcal{G}\to\mathcal{D}$
assigns each game its declared recipe. The inverse image $d^{-1}(D)$ is the
collection of game declarations that consume recipe $D$. For each declaration
$g$, let $S_g$ be the set of player counts for which the loader can resolve
its hooks under the shipped variant. An executable game configuration
specifies both $g$ and a count in $S_g$. Recipe validity and model availability
are separate properties.
:::

[@def:catalog-binding] separates the relation from the rules that execute a
game. The catalog in [@fig:deck-game-map] includes packaged recipes and inline
expressions referenced by games. Blackjack and Baccarat choose different
repetitions of the French deck, and the Piquet and Euchre recipes filter it
without an associated game module. Kuhn and Leduc enumerate smaller stocks
with distinct multiplicities. Hanabi takes a color–rank product with
nonuniform multiplicities. UNO filters a color–value product to include
colored action cards and the separate wild types. The recipe provides stock
composition. The selected game defines which cards are visible, which moves
they permit, and how they affect payoff.

![Deck recipes and their game bindings. The catalog groups packaged and inline recipes named in game declarations above the other packaged decks. Each row identifies the composition operation and any named inputs, resolved counts of distinct card types and physical instances, and the consuming game identifiers. Repeated decks preserve the type count and increase the number of instances.](../figures/deck_game_map.png){#fig:deck-game-map}

The game view in [@fig:game-capabilities] separates supported seat counts
and executable rules from shipped GNN documents and the scope of the
committed evidence. Hanabi and UNO have declared seat ranges, while Hearts
uses a fixed competitive table and Klondike a solo configuration. These
counts describe the implemented variants. A broader rule set can change
the state space or legal decisions even when it uses the same deck.

![Engine support, GNN play declarations, and validation coverage by registered game. Rows give supported seat counts and engine status. Circles mark shipped GNN play models and diamonds mark game-specific classical records. The audit column counts focal decisions from the fixed trajectories across the recorded seat configurations for each game. Shared hand-ranking and shuffle checks are documented in the results.](../figures/game_capabilities.png){#fig:game-capabilities}

## Information sets define what a legal decision can depend on

For seat $i$, let $q_i(h)$ contain its rule-permitted observations and own
actions along $h$, including the current observation. Two histories at
which $i$ acts belong to the same information set if their $q_i$ agree.
In particular, histories with the same permitted record must offer the same
actions. Let $\mathcal{A}_i(h)$ be an ordered action vocabulary at a decision
and $m_{i,j}(h)$ the validity flag for its $j$-th entry. A hook can list only
available actions or return a vocabulary and an explicit mask. The admissible
support in either case is

$$
\mathcal{L}_i(h)
  =\{a_{i,j}(h)\in\mathcal{A}_i(h):m_{i,j}(h)=1\},
\qquad
\sum_{a\in\mathcal{L}_i(h)}\pi_i(a\mid q_i(h))=1 .
$$ {#eq:game-masked-actions}

::: {.remark #rem:legality-channel title="Legality as an observation channel"}
When two histories share a permitted record, any difference in the action
names, ordering, or validity flags presented to a policy can distinguish
them. Rule authors must therefore check the full decision input, including
the action mask, under substitutions of hidden cards. Action membership
checks enforce the chosen move at a node. Information-set consistency
requires comparison across nodes.
:::

For example, before Leduc's board is revealed, keep the acting seat's private
card and the public betting path fixed. A swap between the opponent's private
card and an unseen stock card can alter the showdown comparison while
preserving the acting seat's view and its available bets. The two histories
can still have different posterior weights under a model of the opponent.
The posterior comes from that model and the public decisions, rather than
from exposing the opponent's card through the interface.

::: {.example #ex:kuhn-seat-information title="The same queen and the same bet"}
[]{#kuhn-hidden-card-exchange}In [@fig:engine-atlas], hold the responder's queen and the opening bet
fixed. Exchange the opener's king with the stock's jack. The complete
engine states differ, and a call settles differently in the two
histories. The responder still sees a queen, the same public bet, and
the same ordered options `fold` and `call`. A strategy conditioned on
that information history therefore assigns the same action
probabilities at both nodes. It can still give the two hidden
histories different posterior weights. The likelihood of the public
bet supplies that weighting under a specified opponent strategy
[@eq:aif-kuhn-posterior].
:::

An information abstraction can deliberately merge distinctions that a legal
strategy would otherwise have available, such as two different private ranks
with the same decision cue. Each abstraction therefore needs its own
description of what it preserves. Game-tree abstractions for equilibrium
calculation can change what strategies and responses are representable.
Cardference keeps the game rules and the seat interface intact while a play
model compresses the inputs to its own decision problem. Two distinct legal
moves can also map to the same control and have their tie resolved by the
engine order [@sandholm2010state; @waugh2009abstraction].

An information set constrains a strategy in the game. An agent's belief
assigns probabilities to the hidden states it represents and is updated
from the information the seat receives.
In a single-agent partially observable Markov decision process, the exact
belief over the specified Markov state summarizes the action–observation
history for planning. In a partially observable stochastic game, each
player has a separate information stream and chooses its own actions.
To model the game from one seat, one can fix the other policies and
include any internal state those policies need in the transition model.
Cardference's play profiles use coarser categories, so histories that
have the same encoded cue can still imply different forecasts under the
game's actual rules [@kaelbling1998planning; @hansen2004dynamic].

## Exact sampling distributions after visible cards are removed

Use $c_t$ for the residual multiplicity of type $t$ after conditioning on
known removals and $N=\sum_t c_t$. Assume that the residual physical cards
are exchangeable in their remaining positions. A uniformly shuffled deck with
observed identities at fixed dealt positions has this property. Conditioning
on strategically selected disclosures or observed opponent actions can
reweight the hidden allocations. An agent incorporating such evidence must
apply its own likelihood model.

::: {.proposition #prop:residual-deal title="Residual deal law"}
Let $w$ be an ordered word of $k\le N$ residual draws with $n_t$ occurrences of
type $t$. Let $(c)_r$ denote a falling factorial, with $(c)_0=1$. Under
exchangeability, the word probability and the probability of its unordered
count vector are respectively

$$
\Pr(W=w\mid c)=\frac{\prod_t(c_t)_{n_t}}{(N)_k},
$$ {#eq:ordered-deal}

$$
\Pr((n_t)_t\mid c)=
\frac{\prod_t\binom{c_t}{n_t}}{\binom{N}{k}}.
$$ {#eq:unordered-deal}
:::

**Proof.** Every ordered tuple of $k$ distinct residual instances is equally
likely. There are $(N)_k$ such tuples. The labeled positions occupied by type
$t$ can be filled in $(c_t)_{n_t}$ ways. Multiplying across types proves the
ordered law. The count vector permits $k!/\prod_t n_t!$ orderings of the word,
giving the second expression.

For distinct types $x,y$, the ordered prefix $xy$ has weight
$c_xc_y/(N(N-1))$. The prefix $xx$ has weight
$c_x(c_x-1)/(N(N-1))$, because its second physical card must come from
the reduced stock. This distinction is lost if draws are modeled as repeated
independent samples from the opening type proportions. The ordered law
supports action-dependent consumption of a stock. The unordered law supports
tasks such as showdown equity when order leaves the hand score unchanged.

## Showdown equity conditional on fixed holdings and a known board

The Hold'em evaluator provides a finite enumeration example. Fix distinct hole
cards $h_A,h_B$ and a known board $b$. Let $\mathcal{B}$ be all unordered
completions of $b$ from the remaining cards. The hand key $K_i(v)$ for
completion $v$ is the lexicographic maximum of the five-card keys from
$h_i\cup b\cup v$. With a uniform residual deck and equal pot division on a
tie, the expected share for hand $A$ is

$$
\operatorname{Eq}(A\mid h_A,h_B,b)=
\frac{\sum_{v\in\mathcal{B}}\left[
 \mathbf{1}_{K_A(v)>K_B(v)}
 +\tfrac{1}{2}\mathbf{1}_{K_A(v)=K_B(v)}
\right]}{|\mathcal{B}|}.
$$ {#eq:fixed-holdem-equity}

`eval/equity.py` visits each completion once and returns integer win, tie,
and loss counts alongside a floating-point equity derived from those counts.
If the completed board already supplies the same best hand to both seats,
the only completion is empty and the indicator expression awards half the
pot. A comparison against an opponent range would require weighting over
opponent hands as well as legal board completions. Play against a betting
policy would further require a model of its decisions and pot contributions.



---



# From game rules and legal moves to replayable play {#sec:engine}

## How rule transitions produce events that reconstruct an episode

The engine separates declared game metadata, rule hooks, and reusable card
operations (@fig:engine-atlas). A flat game declaration identifies the deck,
seats, and phase names. The loader checks the declaration against the hook
module. The orchestrator delegates initial placement and dealing, legal
actions, observations, automatic transitions, and payoffs to the game. This
boundary lets the same decision interface support private poker hands,
dealer-controlled blackjack steps, and games whose transitions are fully
automatic. A decision returns to the rule module only after the orchestrator
checks its action against the available set.

::: {.definition #def:engine-transition title="Logged transition"}
For state $s_t$, an operation $u_t$, and explicit random input $r_t$, the
transition returns a successor state and a finite sequence of events.

$$
T(s_t,u_t,r_t)=(s_{t+1},e_{t,1},\ldots,e_{t,k_t}).
$$ {#eq:engine-transition}

Each event can carry a replay delta, a public payload, and private payloads
addressed to seats. The replay delta records after-images of changed state
fields. The game declares the initial state and its deck.
:::

`core/ops.py` implements the shared operations with state replacement. A deal
is a move from a stock to a destination hand. An explicit reveal changes
visibility and leaves the placement intact. Shuffling consumes a supplied
generator and places the resulting permutation in the replay delta. The log
keeps the resulting state change even when an operation's public payload
contains no cards. Game hooks add their own events to record effects such as a
bet, while stock moves use the shared operation and its projection.

::: {.proposition #prop:engine-replay title="Replay of a complete trace"}
Suppose the initial snapshot represents the declared state for the same deck
and every transition in [@eq:engine-transition] emits all deltas needed to
reconstruct its successor. Let $\delta_1,\ldots,\delta_M$ be the flattened
sequence of deltas, in log order. Then the reconstructed terminal state is

$$
s_{\mathrm{end}}
   = (F_{\delta_M}\circ\cdots\circ F_{\delta_1})(s_{\mathrm{init}}),
$$ {#eq:engine-replay}

where $F_\delta$ applies an after-image to a state. This reconstruction
depends on the recorded deltas, independently of the generator used to
produce the episode.
:::

**Proof.** The initial snapshot supplies the base case. If replay agrees
with the run before a transition, applying that transition's deltas in
sequence reproduces its successor by the completeness assumption. Induction
over transitions gives [@eq:engine-replay].

`core/log.py` serializes this trace with stable key order, and
`engine/replay.py` exposes replay and digests of the log and state snapshot.
A replay check tests state recovery for a specified deck and a complete log.
Validation of the game rules and the distribution of chance outcomes requires
separate evidence. An incorrect rule that records every transition correctly
could still replay exactly.

::: {.example #ex:kuhn-replay title="Replaying an opening bet"}
The full trace for the hand in [@fig:engine-atlas] starts at the input
snapshot. The deal operations change the stock and hands and record
the corresponding state changes. At the opening, the hook maps `bet`
to its successor in the betting tree and emits a counter delta for
that node. A replay applies these changes in order and reaches the
state whose public betting history records the bet. Calling the seat
projection on that state yields the responder's queen and the public
history. The complete trace also contains the private information
needed for authorized replay. A decision uses the projection for that
seat.
:::

This example gives separate checks for two boundaries. For replay,
compare the reconstructed state with the run's state for the same
ordered deltas. For seat visibility, compare the responder's projected
decision under the [hidden-card exchange](#kuhn-hidden-card-exchange).
Agreement on replay says that the record preserves the executed
changes. Agreement across the projections says that the private
exchange has no effect on the responder's input.

Replaying a complete log and rerunning a match from its deal key exercise
different dependencies. Replay consumes recorded after-images, while a rerun
uses the current transition code and agent implementations to generate new
events. Policy comparisons therefore retain the rule, policy, and chance-stream
identities needed to regenerate outcomes, alongside the ordered payoff evidence
needed to recompute the reported statistics [@sec:benchmark-methods].

## What the acting seat and opponent learn during a private draw

The core projection distinguishes access to a zone's size, its top card, and
all its cards. An owner grant gives the owner the contents and other seats
the count. Per-seat grants and explicit reveals handle asymmetric views.
A face-up card is visible to everyone. A private reveal is addressed to the
entitled seat. The orchestrator can stream public events to all seats and
private events only to their recipients. It copies projected payloads before
delivery, so editing a received list does not change another seat's payload
or the replay record. By default a decision also receives a projection of
the log prefix for that seat when the hook supplies no history. Hooks can
provide game-specific histories, and callers can disable the default
projected history for an agent with bounded memory.

In the heads-up fixed-limit five-card draw variant, private hands and the
stock are separate zones. Each seat antes, then the game proceeds through
opening bets, one draw per seat, final bets, and settlement. The draw action
encodes a subset of positions in the seat's ordered hand. For symbolic
position flags $b_j\in\{0,1\}$ the encoding is

$$
a_{\mathrm{draw}}=\sum_j b_j 2^j,\qquad
d_{\mathrm{public}}=\sum_j b_j .
$$ {#eq:draw-action}

For example, discarding the first and third cards sends those instances to a
hidden muck, preserves the order of the kept cards, and appends the
replacements. The opponent receives the draw count. The discard positions
are private, and the replay log can recover the complete move. The bit field
in [@eq:draw-action] encodes one action. The legality flags in
[@eq:game-masked-actions] describe which actions a seat may take. A fold
settles without revealing either hand. At showdown the hook reveals both
remaining hands and uses the shared five-card evaluator. The tests in
`tests/games/test_draw_five_game.py` exercise these branches, check
conservation, and compare the opponent's decision history with the hidden
hand and muck.

## Private replacement and public revelation in the two full-deck poker variants

The same French deck supports two different patterns of information
acquisition [@fig:poker-rounds]. In heads-up Five-card Draw, each seat
antes and receives a private hand. After the opening betting round, the
seat chooses a subset of cards to discard, including the empty subset to
stand pat. Its replacements go into its private hand. The opponent learns
the number of replaced cards and can condition the next betting decision
on it. The rank of a replacement is private, and discarded cards remain
outside the stock for the rest of that hand. At showdown the final hands
are evaluated directly.

In heads-up fixed-limit Texas Hold'em, the button posts the small blind
and opens preflop. The other seat opens the flop, turn, and river. Players
retain their private hole cards while the flop, turn, and river
progressively extend a shared board. A face-down burn precedes each
board street. The size of a bet or raise is fixed for the current street,
and the rule declaration supplies the betting cap. A fold settles the
hand immediately without a showdown. When both seats reach showdown,
each is scored on its best five cards from its hole cards and the board.
Equal keys split the pot. This implementation models hand-level chip
contributions and net payoff. Stack-dependent all-ins and side-pot
settlement would require separate state and rules.

Both poker games allow an opponent's action to convey information about
a private hand. The likelihood of that action depends on a model of the
opponent's behavior. For Draw, a draw count is a choice informed by the
opponent's initial hand and replacement policy. In Hold'em, the revealed
board is public chance, conditioned on the cards already removed from the
stock. Keeping those two event sources separate helps a model distinguish
evidence about the opponent from the public evidence that both seats share.
Bayesian opponent modeling needs that distinction in order to factor the
chance process for drawing cards from the conditional probability of actions
given those cards. In a poker solver, a public-state search can also use both
kinds of event to form beliefs about the unobserved hands. Their treatment
then depends on the player policies used in the search
[@southey2005bayes; @brown2020rebel].

![When information becomes available in heads-up fixed-limit poker. The declared phases run left to right, with diamonds marking opportunities to deal or reveal cards. In Five-card Draw, replacements are private and the draw count is public. In Texas Hold’em, the successive board counts are public, hole cards stay private until showdown, and the nonbutton seat opens the postflop betting rounds. A fold can settle either game early.](../figures/poker_rounds.png){#fig:poker-rounds}

## How the dashboard takes a human decision through the episode runner

The dashboard opens a registered game at a supported seat count and pauses
the episode runner at a human decision. It renders rule-projected cards,
public activity, and the currently legal actions, then submits the selected
action to the same validation path used for an agent turn. In poker,
showdown can reveal holdings and a fold can end the hand while holdings
remain private. In War, the rules advance automatically and the user
inspects the battle sequence. In Klondike, the human is the only seat.

The same interface carries different kinds of information and objectives.
In Hearts, passing cards and following suit are player actions. The shipped
variant rotates the pass direction by deal and scores a single hand with
penalty cards and a shooting-the-moon rule. In Hanabi, a player sees
teammates' cards and the clues accumulated about their own hand. A clue names
a rank or color and identifies every matching position in the recipient's
hand. Firework progress gives a shared team score, and exhausting the fuses
sets that score to zero. UNO exposes the top discard, active color, and
the acting seat's hand. The implemented single round offers the legal color
choices for a wild card, checks whether Wild Draw Four is allowed, and
offers a follow-up decision after a draw. The implementation adopts the
classic color restriction and post-draw play option from Mattel's rules,
with engine-enforced legality and a single-round outcome [@mattelUno].
Klondike exposes tableau cards as they turn face up and accepts legal
stack moves, stock draws, and redeals.
Its completion and loss conditions apply to the shipped draw-one variant
with bounded stock passes and moves.

Hanabi's clue actions can change a teammate's information without
changing the cards in either hand. The Hanabi Learning Environment
uses this distinction to study cooperation under partial observability
[@bard2020hanabi]. Cardference's matched focal studies measure policy
substitutions under declared teammate policies.
In Klondike, the information intervention is different. A solver with
access to covered cards can test whether a layout admits a winning
sequence, whereas a policy using the dashboard projection must choose
moves under uncertainty. Published thoughtful-Klondike results refer to
the solver's information regime and its specified stock and redeal
rules [@blake2026klondike].

These configurations make distinct rule paths available to inspect.
A user can observe how a play, clue, or reveal changes the action menu,
and whether the visible evidence follows the rule declaration. Automated
seats run selectable policies where the game permits them. Interactive
sessions are demonstrations. The committed validation records come
from their own enumerators, simulators, and engine checks.

## Separate chance and agent streams for replay and coupled comparisons

`core/rng.py` implements the in-place-swap form of Fisher--Yates on a copy
of the input sequence, following Durstenfeld's algorithm
[@durstenfeld1964random]. If each swap index is uniform over the unfixed
positions, every physical permutation has equal probability. For a uniform
word $x$ in $[0,M)$ and target range $[0,n)$, Lemire's method forms
$y=nx$, rejects if $y\bmod M<M\bmod n$, and otherwise returns
$\lfloor y/M\rfloor$ [@lemire2019interval].

::: {.remark #rem:bounded-rejection title="Bounded-integer implementation limit"}
The current `bounded_below` tests $x<M\bmod n$ as its rejection condition.
To see the consequence, take $n=6$ and the engine's word range
$M=2^{64}=6q+4$. Before rejection, $q+1$ raw inputs map to zero. All four
rejected inputs are in that bin, leaving $q-3$ accepted inputs for zero.
Uniformity among the $6q$ accepted inputs would require $q$ per bin.
Thus [@prop:residual-deal] describes the ideal shuffle law. The recorded
shuffle statistics are empirical sanity checks and do not prove uniformity
of the implemented sampler.
:::

Actual runs use key-addressed pseudorandom streams. The seed manifest
identifies the root seed, generator, and NumPy version.

The deck, in-game chance, and agent streams have distinct purpose keys.
Seat-specific agent draws cannot consume the deck generator's values.
In the duplicate-deal path, the driver uses the same deck seed and
materialized stock order for the seat rotations of one deal. It changes who
plays each seat while keeping the exogenous stock fixed. Different actions
can consume different numbers of cards or assign later stock positions to
different destinations. Thus the coupling aligns the stock, while the rules
and policies determine the realized observations. Other in-game chance can
follow different execution paths after a decision changes. The coupling
claim applies to the explicitly matched randomness.

Lazy dealing samples a bounded index into the remaining stock when requested.
Uniform indices would give the without-replacement law of [@eq:ordered-deal]
for exchangeable cards. Lazy dealing supplies no policy-independent
materialized order. Comparisons that rely on duplicate stocks use the eager
shuffle.
For paired outcomes $X,Y$ on shared deals, the variance relation is

$$
\operatorname{Var}(X-Y)
 =\operatorname{Var}(X)+\operatorname{Var}(Y)
 -2\operatorname{Cov}(X,Y).
$$ {#eq:engine-crn-variance}

Positive covariance can improve precision relative to independent deals
with the same marginals. Its sign depends on the rules, strategies, and
comparison statistic. Common random numbers specify how the simulations are
paired. The observed dependence determines the variance of the resulting
contrast [@glasserman1992guidelines].



---



# How beliefs and preferences shape legal move choices {#sec:active-inference}

## From declared categorical factors to the posterior belief at a decision

The game engine defines which information reaches a seat. The agent then
encodes that projection as observations of a partially observable Markov
decision process. Its model distinguishes a hidden state $s_t$, observed
modalities $o_t^m$, and a control $u_t$. A policy $\pi$ specifies a
sequence of controls over a finite horizon. Following the discrete-state
construction of @dacosta2020discrete, the model uses a likelihood $A$,
controlled transitions $B$, an initial state distribution $D$, and a
policy prior $E$. For a factorized model, the likelihood of an observation
depends on a declared subset $\mathcal A_m$ of hidden factors, and each
successor factor depends on a subset $\mathcal B_f$ of the preceding state.
The play and learning experiments execute these calculations in
Cardference's NumPy backend. The backend receives bound arrays and the
encoded observation from the agent [@sec:gnn-binding].

| Symbol | Meaning |
|:---|:---|
| $h$, $s(h)$, $q_i(h)$ | Game history, engine state, and seat $i$'s permitted record |
| $p_t$, $q_t$ | A model's predicted state distribution and its posterior after evidence |
| $A$, $B$ | Observation likelihood and controlled transition |
| $C$, $D$, $E$ | Log preferences, initial state prior, and policy prior |
| $\mathcal L_i(h)$, $u$, $\pi$ | Legal engine moves, a modeled control, and a control sequence |
| $S(\pi)$, $Q(\pi)$ | Predicted policy score and the resulting distribution over policies |

Table: Notation at the game and inference boundaries. The seat record
$q_i(h)$ describes information delivered by the rules. The posterior
$q_t$ assigns probabilities to the agent's declared hidden states.
{#tbl:cardference-notation}

$$
\begin{aligned}
P(s_{0:T},o_{0:T},\pi)
  ={}& E(\pi)D(s_0)
       \prod_{t=0}^{T}\prod_m A_m(o_t^m\mid s_t^{\mathcal A_m})\\
     &{}\times\prod_{t=0}^{T-1}\prod_f
       B_f(s_{t+1}^f\mid s_t^{\mathcal B_f},u_t^f(\pi)).
\end{aligned}
$$ {#eq:aif-model}

In the single-factor categorical case of [@eq:aif-model], the empirical
prior and the posterior follow Bayes' rule. The initial prior is $D$,
and later priors use the action actually taken at the previous decision.
Write $B_u(s',s)=P(s'\mid s,u)$.

$$
p_t(s) = \sum_r B_{u_{t-1}}(s,r)\,q_{t-1}(r),
$$ {#eq:aif-prediction}

$$
q_t(s) = \frac{A(o_t\mid s)p_t(s)}
                 {\sum_r A(o_t\mid r)p_t(r)}.
$$ {#eq:aif-filter}

The empirical prior in [@eq:aif-prediction] can be reused until another
observation arrives. The single-factor agent refuses an observation
whose evidence in [@eq:aif-filter] is zero. For positive evidence, the
same update minimizes the variational free energy of a candidate belief
$q$. Here $p(s,o)$ is the state–observation model for the current
decision, with the empirical prior supplying its state distribution
[@dacosta2020discrete; @smith2022tutorial].

$$
F(q;o)=\mathbb E_q[\log q(S)-\log p(S,o)]
      =D_{\mathrm{KL}}(q\Vert p(\cdot\mid o))-\log p(o).
$$ {#eq:aif-vfe}

The second equality in [@eq:aif-vfe] follows from Bayes' rule. The
minimum over unrestricted beliefs occurs at the posterior because the
divergence vanishes there. When a joint table is too large to carry from
decision to decision, the runtime stores one distribution per factor.
The NumPy renderer uses a finite sequence of simultaneous mean-field
updates beginning at uniform marginals [@wainwright2008variational]. Each
factor update uses the previous sweep's marginals for its neighbors. If
$\ell_m$ denotes the log evidence of the encoded observation for
modality $m$ and $p_f^\epsilon=\max(p_f,\epsilon)$ denotes the floored
factor prior, the update is

$$
q_f^{\mathrm{new}}(s_f)\propto
  p_f^\epsilon(s_f)\exp\left(
      \sum_{m:\,f\in\mathcal A_m}
         \mathbb E_{\prod_{j\in\mathcal A_m\setminus\{f\}}q_j}
             [\ell_m(s^{\mathcal A_m})]\right).
$$ {#eq:aif-mean-field}

For a one-hot vector $w_m$, only the observed category contributes. A
supplied soft evidence vector uses the same expression with its entries
as log weights. In both cases, $\epsilon$ is the machine epsilon of the
renderer’s double-precision type.

$$
\ell_m(s^{\mathcal A_m})=\sum_o w_m(o)
  \log\!\left[\max\{A_m(o\mid s^{\mathcal A_m}),\epsilon\}\right].
$$ {#eq:aif-soft-evidence}

Equal weights give a log geometric mean of the floored likelihood
column. This can vary with the hidden state, so a uniform vector can
still affect inference. The update also assigns finite log weight to a
zero model probability. A categorical statement about the exact support
of a model prior therefore describes the prior before the numerical floor.
The filter uses the declared dependencies in $A$ and $B$ while approximating
posterior correlations through products of marginals. A finite sequence of
simultaneous sweeps carries no general convergence guarantee.
[@fig:inference-atlas] locates this belief update within a decision cycle.

The approximation enters at two stages. With one parent per likelihood
modality and a product prior, the observation update factorizes for the
supplied prior. Prediction from a previous joint belief can still couple
successor factors through shared uncertain parents, even if their
transitions are conditionally independent given those parents. Carrying
only the predicted marginals discards that dependence. Agreement with a
joint enumeration from the supplied product prior measures the current
update under that prior [@wainwright2008variational].

## Base priors, conditioned initialization, and exact marginal checks

The static $D$ arrays hold base factor marginals. At a first decision the
renderer uses an explicit prior if one is supplied. Otherwise it uses
the model's observation-conditioned initializer where available and $D$
elsewhere. At a later decision the agent supplies an empirical prior
propagated from the previous belief and executed control. For factor $f$,
the contraction generalizes [@eq:aif-prediction] by taking the expectation
of $B_f(s'_f\mid s^{\mathcal B_f},u_f)$ under the product of the previous
parent marginals. The same likelihood update then applies to the new
observation.

Kuhn provides a concrete distinction. Each base card marginal is uniform
over jack, queen, and king. When the focal player sees a queen, the
initializer puts all focal-rank mass on the queen and assigns equal
opponent-rank mass to jack and king. It also initializes the betting
node. The opponent exclusion comes from the initializer's dealing rule,
because the model's focal-rank readout by itself does not condition the
opponent card. In the blackjack abstraction, the initializer likewise
sets the observed hand and dealer upcard, together with the modeled
initial phase and unresolved dealer state. This is information the seat
can use before the first transition, even though the base priors describe
the model before a specific hand is observed.

::: {.definition #def:aif-exact-marginal title="Enumerated inference target"}
For a fixed observation encoding and selected prior, define the joint
reference $P_\epsilon$ over assignments of all modeled factors by
normalizing the following weight over the finite state space.

$$
P_\epsilon(s\mid w)\propto
\exp\!\left(\sum_f\log p_f^\epsilon(s_f)
     +\sum_m\ell_m(s^{\mathcal A_m})\right).
$$ {#eq:aif-enumerated-target}

Its exact marginal for factor $f$ sums the normalized weights in
[@eq:aif-enumerated-target] over assignments with the given value of $s_f$.
:::

The inference audit runs the same GNN strategy used for interactive
play. It opens every declared decision game at each supported seat
count and rotates the focal seat across fixed deal keys. The focal
agent plays its selected actions. Peers use the first-legal baseline
except in Kuhn, where a last-legal peer can bet after a pass to expose
a return decision. Each trajectory ends at settlement or the audited decision
limit. The receipt records cases that settle before the focal seat
can act. Consecutive focal decisions can have intervening draws or
peer moves. A modeled transition summarizes that interval.

The reference uses categorical evidence for the context cue and the
recorded weights for the unobserved consequence modality. The first
decision starts from the model's initializer. At later decisions, an
independent contraction of the previous runtime marginals through
$B$, using the control actually executed, supplies the predicted prior.
This reference compares against the prior that the production agent
passed to its filter. Both paths then use the same float floor and
seat-projected evidence. The exact reference enumerates the full joint
space of the declared factors in [@def:aif-exact-marginal].

For factor $f$ of decision $d$, let $p_{df}^*$ denote the reference
marginal and $q_{df}$ the renderer marginal. The audit uses the largest
factor-level total variation distance at that decision.

$$
\Delta_d=\max_f\frac12\sum_v\bigl|q_{df}(v)-p_{df}^*(v)\bigr|.
$$ {#eq:aif-audit-tv}

The record covers 423 decisions across
10 decision games and 15 seat
configurations. Of these, 305 use a propagated
prior. The largest value of [@eq:aif-audit-tv] is
0.000000 and the largest discrepancy in an input
prior is 0.000000 at the recorded precision. The
finite reference shares the declared categories and conditioning
inputs. These comparisons establish arithmetic agreement for the
fixed trajectories. Calibration against physical hidden state or
performance against other policies requires a separate experiment.

![Arithmetic checks on fixed focal decisions. The bars count initial and later decisions in each game. The reference computes the propagated prior from the previous runtime belief and its executed control, then enumerates the declared joint posterior. Independent calculations of the policy scores and probabilities both use the current runtime posterior. The table reports the largest posterior total variation across factors and largest absolute differences in the filter prior, policy score, and policy probability at the receipt's recorded precision. These are fixed-case discrepancies.](../figures/model_inference_audit.png){#fig:model-inference-audit}

![Forecast updates on the first fixed trajectory with a later focal decision in each named game. Lines give runtime posterior percentages by declared forecast category. Hollow markers give the independently enumerated marginals at the same decisions. Tick labels identify the initializer or show the preceding move class and cue used to propagate the previous runtime belief through the transition tensor. These are conditional paths on the recorded deals.](../figures/model_belief_trajectories.png){#fig:model-belief-trajectories}

The coverage summary in [@fig:model-inference-audit] and the
example paths in [@fig:model-belief-trajectories] come from
`src/gnn_cards/validation/golden/model_inference_audit.json`. The
receipt records the model and rule digests, game, seat count, phase,
concrete move, and reference and runtime marginals for each case.

## How preferences and information gain contribute to policy scores

Under a given policy, let $q(s)$ be the predictive state distribution for
a future step and let $q_m(o)=\sum_s q(s)A_m(o\mid s^{\mathcal A_m})$.
Preferences enter through $C_m(o)$, a vector of log preference scores.
Its normalized counterpart is $P_{C_m}(o)\propto\exp C_m(o)$. For a single
modality and predictive step, write $H$ for Shannon entropy and define
$I_q(S;O_m)$ using the joint $q(s)A_m(o\mid s^{\mathcal A_m})$.

$$
G_m =
 D_{\mathrm{KL}}\!\left(q_m\,\middle\|\,P_{C_m}\right)
   + \mathbb E_q[H(A_m(\,\cdot\mid S^{\mathcal A_m}))],
$$ {#eq:aif-efe}

$$
-G_m = \mathbb E_{q_m}[C_m(O_m)] + I_q(S;O_m)
         - \log \sum_o \exp C_m(o).
$$ {#eq:aif-negative-efe}

Expanding the KL divergence gives
$-H(q_m)-\mathbb E_{q_m}[C_m]+\log\sum_o\exp C_m(o)$.
Combining the two entropies yields the information term in
[@eq:aif-negative-efe]. The renderer accumulates expected utility
and state information gain over the modeled steps and modalities.
Under the conditional independence of observations given the state in
[@eq:aif-model], the gap between summed marginal and joint information gain
is $\sum_m H(O_m)-H(O_{1:M})$. This follows by cancelling the conditional
entropies in the two expressions. A predictive distribution with redundant
cues can therefore give a larger sum than the joint information gain.
For a fixed horizon, modality set and preference vectors, the renderer
omits the same log normalizer for every policy. Its score $S(\pi)$ equals
the sum of negative expected free energies plus
$\sum_{t,m}\log\sum_o \exp C_m(o)$. The offset cancels in pairwise
differences and in the normalized policy posterior. It can change the
sign of an individual score. Comparing policies with different horizons
or different sets of modalities requires an explicit check of the offsets.

$$
Q(\pi) \propto E(\pi)\exp\{\gamma S(\pi)\},
\qquad
S(\pi)=\sum_{t,m}
  \left(\mathbb E_{q_{tm}^\pi}[C_m(O_m)] + I_{q_t^\pi}(S;O_m)\right).
$$ {#eq:aif-policy-posterior}

In code, the NumPy renderer's `infer_states` implements the belief
update in [@eq:aif-mean-field]. Its `step_terms` contracts the transitions
and likelihoods and evaluates both terms in [@eq:aif-policy-posterior].
The agent ranks the controls associated with enabled engine moves and
stores the selected control for the next belief update.

The information term has the same expected entropy-reduction form as
Bayesian measures of the information supplied by an experiment. Its target
in the play profiles is the declared latent state under the
action-conditioned forecast. Active inference models can also attach value
to novelty, the expected reduction in uncertainty about model parameters.
Here the adaptive profiles use the current categorical posterior means of
the learned likelihoods and transitions in the same state-information score
as the fixed profiles. An opponent-modeling study could define a
forecast over card allocations or the parameters of an opponent's strategy,
with the information terms specified for those variables
[@lindley1956information; @friston2015epistemic; @schwartenbeck2019exploration;
@southey2005bayes].

The observation update minimizes variational free energy for the present
evidence. The action score uses a separate predictive objective that
explicitly values information about the represented hidden state.
An exact reward-maximizing POMDP can also value an informative action
through its effect on later decisions. In the one-step play profiles, the
information term can affect the action even when there is no subsequent
decision in the modeled horizon [@kaelbling1998planning; @millidge2021whence].

The implemented softmax evaluates the log prior with a numerical floor.
The policy portion of the audit starts from the renderer's factor
marginals, holds the policy table fixed, and independently contracts
$B$ and $A$ through each control sequence. It computes conditional
entropy and expected utility from the resulting distributions, then
independently applies the softmax in [@eq:aif-policy-posterior]. The
comparison uses an absolute tolerance of 1.0e-12
for signed policy scores, posterior probabilities, and normalization.
This tests the policy calculation with the same starting belief. The
audit also verifies the policy table order, checks that every enabled
concrete move maps to a modeled control, and confirms the selected
move has the highest posterior rank among its eligible candidates.
Moves that share a semantic class and evidence category may receive
the same score. Their ties follow the stable order of engine actions.
The approximation from state inference is measured separately by
[@eq:aif-audit-tv].

The precision $\gamma$ controls the influence of the entire score relative
to the policy prior. The preference scale $\beta$ has a different role.
When the outcome modality encodes a reward $r(o)$, setting
$C(o)=\beta r(o)$ rescales its utility while leaving the information term
fixed.

::: {.proposition #prop:aif-preference-limit title="Large preference scale"}
For a fixed finite policy set, fixed horizon, and strictly positive fixed
policy priors, assume the reward preference is the only term scaled by
$\beta$. If $\gamma>0$, the policy posterior in
[@eq:aif-policy-posterior] concentrates on the maximizers of modeled
expected cumulative reward as $\beta\to+\infty$.
:::

**Proof.** Write $S_\beta(\pi)=\beta \mu(\pi)+K(\pi)$, where $\mu$ is the modeled
expected cumulative reward and $K$ contains all fixed terms. For a
maximizer $\pi^\star$ and a policy with $\mu(\pi)<\mu(\pi^\star)$,

$$
\log\frac{Q_\beta(\pi)}{Q_\beta(\pi^\star)}
= \log\frac{E(\pi)}{E(\pi^\star)}
  +\gamma\bigl(K(\pi)-K(\pi^\star)\bigr)
  -\gamma\beta\bigl(\mu(\pi^\star)-\mu(\pi)\bigr).
$$ {#eq:aif-preference-limit}

The log ratio in [@eq:aif-preference-limit] tends to minus infinity for
each nonmaximizing policy. Their total mass tends to zero because the
policy set is finite.

The limit in [@prop:aif-preference-limit] concerns the reward, beliefs,
opponent model, and horizon represented in the model. An approximate shoe,
a restricted action set, or an insufficient horizon changes that maximization
problem. At a finite
preference scale, the information term can change a choice. A renderer
ablation that disables information gain retains expected log preference
as its objective. The separate single-factor `epistemic=False`
ablation drops only conditional ambiguity from [@eq:aif-efe], leaving
the risk term and its predictive entropy. These variants implement distinct
objectives and are identified separately in comparisons.

## The executable Kuhn forecast from a private rank to a legal move

The graphical abstract [@fig:inference-atlas] shows the route from
observation to choice. The executable arrays are given in
[@fig:kuhn-model-reference]. At the first decision,
the seat's private rank supplies the
observed context category. For a queen, the row $A_0(\mathrm{Queen},:)$ has
its largest entry under the balanced outlook. The initial outlook prior
$D_0$ is uniform, so Bayes' rule gives the normalized queen row itself.
The consequence modality supplies neutral evidence and the initial
consequence prior $D_1$ puts its mass on small or no change. At that
decision the game permits pass or bet. Both moves use their neutral
cue for a queen. For a king, pass uses its neutral cue and bet uses its
favorable cue.

::: {.example #ex:kuhn-opening-forecast title="Audited queen and king openings"}
[]{#kuhn-worked-opening}For rank $r$, write $q_0^r$ for the opening posterior over adverse,
balanced, and favorable outlooks. Normalizing the likelihood rows under
the common uniform prior gives

$$
q_0^{Q}=\left(\tfrac18,\tfrac34,\tfrac18\right)^\top,
\qquad q_0^{K}=\left(\tfrac18,\tfrac18,\tfrac34\right)^\top.
$$ {#eq:kuhn-opening-rank-posterior}

For a legal move with encoded control $u$, the projected consequence
probabilities are the matrix–vector product

$$
\widehat q_1^{\,u,r}=B_1(:,:,u)\,q_0^r .
$$ {#eq:aif-kuhn-play-forecast}

The identity likelihood $A_1$ reads out this forecast. The expected
consequence preference is $C_1^\top\widehat q_1^{\,u}$ and the state
information gain for this modality is the entropy of
$\widehat q_1^{\,u,r}$ because its observation is deterministic given
the forecast state. The outlook contribution is shared by the two
moves and the policy priors are equal. Writing $u_b(r)$ and $u_p(r)$
for the bet and pass controls, the bet-minus-pass score is

$$
\begin{aligned}
\Delta S(r)={}& C_1^\top \bigl(\widehat q_1^{\,u_b(r),r}
                         -\widehat q_1^{\,u_p(r),r}\bigr)\\
 &+ H\bigl(\widehat q_1^{\,u_b(r),r}\bigr)
   -H\bigl(\widehat q_1^{\,u_p(r),r}\bigr).
\end{aligned}
$$ {#eq:kuhn-opening-score-contrast}

For the queen, bet predicts slightly greater consequence entropy.
Pass has the larger expected log preference, and the combined score
favors pass. For the king, the favorable-cue bet has a larger expected
log preference than the neutral-cue pass and the combined score
favors bet. Both choices agree with the recorded audit
[@fig:inference-atlas].
:::

The rows of $B_1$ here describe model categories for losing chips,
small or no change, and gaining chips. They are predictive outputs of
the declaration. Realized payoffs come from the betting sequence and
the game's settlement rule [@sec:gnn-binding; @sec:classical-results].

## How an opponent's bet changes the reference belief {#what-a-bet-reveals-under-an-explicit-opponent-model}

Suppose the focal player holds a queen. The remaining two ranks, jack
and king, are initially equiprobable for the opponent because the deal is
without replacement. After the focal player checks, let $\rho_J$ and
$\rho_K$ be the opponent's probabilities of betting with each rank.
If the opponent bets and $\rho_J+\rho_K>0$, applying
[@eq:aif-filter] to this action evidence yields

$$
P(J\mid Q,\mathrm{bet})=\frac{\rho_J}{\rho_J+\rho_K},
\qquad
P(K\mid Q,\mathrm{bet})=\frac{\rho_K}{\rho_J+\rho_K}.
$$ {#eq:aif-kuhn-posterior}

With a call paying $+w$ against a jack and $-w$ against a king for $w>0$, and a
fold paying $-f$ for the lost ante, a risk-neutral decision compares
$w\{P(J\mid Q,\mathrm{bet})-P(K\mid Q,\mathrm{bet})\}$ with $-f$.
A call has strictly higher expected reward when the jack posterior exceeds
$(w-f)/(2w)$. In Kuhn's standard payoffs, $w$ is twice the ante $f$.
Against the canonical second-seat equilibrium strategy, the opponent
bets after a check with $\rho_J=1/3$ and $\rho_K=1$. The jack posterior
is then $1/4$, exactly the threshold at which the queen is indifferent
between calling and folding. The inference depends on the opponent's
strategy as well as the card-removal constraint. For a different
opponent, the same public action can imply a different decision
[@kuhn1950poker; @southey2005bayes].

The packaged analytical probe implements the initial exclusion of the
observed rank. Its public-node transition uses card-marginal opponent
probabilities and its betting nodes restrict the focal actions. The
card-sensitive update in [@eq:aif-kuhn-posterior] is a reference
calculation for a richer state model with a rank-specific action
likelihood. The [executable opening](#kuhn-worked-opening)
uses the ordinal outlook distribution and the legal-move forecast.
The analytical threshold applies to a subsequent decision facing a
bet, with an opponent strategy and payoff rule stated explicitly.

## Where legal masks, planning horizons, and parameter learning enter

The GNN agent ranks fixed-horizon policies and chooses the first whose
initial control decodes to an enabled game action. The chosen control
and policy index are recorded together so that the next belief uses the
same transition as the move returned to the engine. Its batched interface
processes decisions sequentially through the same belief, respecting the
row masks. The single-factor agent instead scores only the enabled action
indices. It minimizes the cost in deterministic mode or samples
proportionally to $\exp(-\gamma\,\mathrm{cost})$ when configured for
stochastic choice with positive finite precision. Prior weights are constant
across the enabled actions. Its vectorized, one-step interface
starts independent rows from $D$ and is available for fixed action axes
without learning.

Above a one-step horizon, the single-factor planner can minimize the sum
of successive costs along an open-loop sequence, propagating the predicted
belief between steps. The observation-branching variant takes its next
decision inside the expectation over observations, following the
sophisticated-inference construction of @friston2021sophisticated. If
$\Phi(q,u,o)$ denotes the Bayes update after predicting with $u$,
and $\mathcal L_t$ is the enabled action set at the real decision, the
implemented recursion has the form

$$
V_h(q)=\min_{u\in\mathcal L_t}
 \left\{g(q,u)+\sum_o q_u(o)V_{h-1}\bigl(\Phi(q,u,o)\bigr)\right\},
\qquad V_0=0.
$$ {#eq:aif-recursion}

In [@eq:aif-recursion], $g$ is the single-step cost of the chosen ablation.
The recursion reuses the real decision's action subset at hypothetical nodes. It does
not call the game engine to recompute future legal actions or simulate
an opponent outside the transition model. Search is exhaustive up to a
declared node cap and refuses an over-budget tree.

Optional online learning initializes Dirichlet concentration arrays from
the supplied likelihood and transition columns scaled by a prior strength.
The likelihood update adds $q_t(s)$ to the row for the observed category.
The transition update uses a filtered two-state posterior,

$$
\xi_{t-1,t}(s,s')\propto
 q_{t-1}(s)B(s'\mid s,u_{t-1})A(o_t\mid s'),
\qquad
\Delta b_{s',s,u_{t-1}}=\xi_{t-1,t}(s,s').
$$ {#eq:aif-dirichlet}

The transition update in [@eq:aif-dirichlet] uses the likelihood before
the current observation changes the counts. Columns are normalized to
their posterior means before scoring the next action. These are
belief-weighted counts from observations and executed actions, with no
backward smoothing over later observations or hidden card labels from the
engine. Episode reset restores the belief prior and retains learned counts.
Learning comparisons therefore depend on exposure order and episode
boundaries as well as the model.

## Learning likelihoods and transitions in the factorized GNN play models

The fixed and learning agents use the same GNN declaration, observation
encoder, control map, and NumPy inference. The learning modes enable
updates to likelihood A, transition B, or both. Each uses Dirichlet
concentrations initialized from the declared categorical columns scaled
by the default prior mass per column. The support stays fixed. Preferences, base priors, and the policy prior stay
at their declared values [@dacosta2020discrete; @smith2022tutorial].

::: {.definition #def:gnn-factor-learning title="Expected categorical counts on the declared support"}
For a likelihood column with conditioning assignment $\mathbf s_{\mathcal P_m}$,
an observed category $o_{t,m}$ contributes

$$
\Delta a_m(o,\mathbf s_{\mathcal P_m})=
\mathbf 1[o=o_{t,m}]\prod_{j\in\mathcal P_m}q_{t,j}(s_j).
$$ {#eq:gnn-a-count}

For transition factor $f$, let $\widehat q_{t,f}$ be its predicted marginal
under the committed control $u_{t-1,f}$. The local filtered pair weight is

$$
\widehat\xi_f(s'_f,\mathbf s_{\mathcal P_f})\propto
B_f(s'_f,\mathbf s_{\mathcal P_f},u_{t-1,f})
\prod_{j\in\mathcal P_f}q_{t-1,j}(s_j)
\frac{q_{t,f}(s'_f)}{\widehat q_{t,f}(s'_f)}.
$$ {#eq:gnn-b-count}

Terms with zero predicted successor probability contribute zero. The agent
restricts updates to the declared support and uses the normalized posterior
mean of the concentration column as the learned model array.
:::

The pair construction uses filtered factor marginals as a local
approximation to the joint trajectory posterior. It rescales the one-step
prediction to match the next filtered belief on supported successor states,
then normalizes the pair table. The update shares the use of expected
counts with online expectation maximization for hidden Markov models.
Cappé's method uses a recursive smoothing calculation for complete-data
sufficient statistics. The GNN learner uses adjacent filtered beliefs and
Dirichlet concentrations for its declared factorization
[@cappe2011onlineem].

Between consecutive focal decisions, the pair weight in [@eq:gnn-b-count] is
applied to the latent-outlook factor. The predicted-consequence factor is
counted only at settlement. At a decision, the
context encoder supplies the observed likelihood category. The forecast
modality remains unobserved at that point. At settlement the agent bins
its own payoff as an ordinal consequence and uses it to update the
transition of the last committed action. This supplies transition
evidence even when the episode ends after one decision. It is a proxy
for the last forecast, since earlier moves and peers contribute to the
settlement. Hidden card labels never enter the update. The deterministic
consequence likelihood stays fixed. The learner accumulates counts from
committed decisions and applies them at settlement, so the parameter arrays
stay constant within each deal. Concentrations carry forward across
completed training deals.
Frozen evaluation imports the learned means and updates beliefs while
holding those means fixed.

For an enabled column with $k$ supported categories, $k$ stored
probability cells represent $k-1$ independent normalized degrees of
freedom. Singleton columns and structural zeros are fixed. The inventory
separates stored fixed cells, learnable support cells, and independent
degrees of freedom. These counts describe fit capacity even when a
training run does not visit every control and conditioning assignment.
The inventory counts the deployed model arrays. Training concentrations,
posterior beliefs, and runtime caches are recorded separately where
they are needed to reproduce inference or resume training.

The fitted state serializes to a versioned checkpoint bound to the game,
the digest of the source GNN document, and the fitted families. Loading a
checkpoint verifies the declared support, concentrations no smaller than
the prior, and agreement between each stored estimate and its
concentration mean. An imported checkpoint is frozen unless adaptation is
requested explicitly, and an abandoned episode contributes no counts.



---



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

![Conditional distributions in the analytical GNN probes. The rows give observations or next states, and the columns give the conditioning state. Kuhn conditions on the public betting node with focal queen and opponent jack fixed. Blackjack gives the next hand after a hit during play, with hard sixteen outlined and its bust probability called out. Leduc maps the modeled board category to its observation. Baccarat gives settlement by wager for a resolved tie. Color encodes probability on the same scale across these deterministic runtime tensor slices.](../figures/model_tensor_atlas.png){#fig:model-tensor-atlas}

The slices in [@fig:model-tensor-atlas] retain each model's variable
order. A selected view exposes the pattern of an actual runtime
column or matrix, while the export permits checking the unshown
slices. In the blackjack hand transition, for example, the previous
hand, round phase, and hit-or-stand control have separate axes. The
hand labels distinguish hard and soft totals that share a numerical
value.

![Declared forecasts in the playable GNN models. Each panel fixes the first listed move class under the neutral cue. Read down a column for the distribution over successor consequence categories conditional on the current latent outlook. Cell color uses the full-precision transition probabilities exposed by Model Lab, and the text rounds them for comparison. Each column belongs to a deterministic model tensor, with categories for ordinal decision value.](../figures/play_transition_atlas.png){#fig:play-transition-atlas}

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

![Predicted observations under the analytical probes' base factor priors. Each strip shows one modality in tensor order. Gray marks positions outside its category list, and white marks categories with zero probability. The points give Shannon entropy in bits. The support column counts positive-probability categories out of the total. The Leduc board prediction concentrates on the category for no board card yet. These predictions marginalize the likelihood before conditioning on a hand or applying a policy.](../figures/base_prior_predictive.png){#fig:base-prior-predictive}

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

![How Cardference runs and checks a GNN declaration. The application reads verified document bytes with the pinned upstream parser. Cardference binds the parsed structure and parameters with the card-game metadata, and NumPy updates beliefs and scores policies using the engine's seat evidence. Model Lab inspects the bound arrays. The conformance gate compares this binding with the local reference reader on the same document and runs both models with synthetic observations and shared modeled controls. The receipt identifies the source document and comparison. Separate fixtures exercise optional pymdp.](../figures/gnn_execution_paths.png){#fig:gnn-execution-paths}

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



---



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
The packaged baseline has 8 hidden units and
uses 48 training episodes per decision game.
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

![What changes when the same deal is played with seats exchanged? The design diagram follows one shuffled deck into both seat assignments. Later draws can differ when policies take different actions. Payoffs are averaged over the assigned seats in the game's native units, then differenced within the deal. A bootstrap draw keeps the assignments together as one observation. The design balances positions and couples the starting cards.](../figures/duplicate_design.png){#fig:duplicate-design}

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



---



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

The committed tournament exercises 5 policy
families across all 15 declared seat
configurations of 10 decision games. It records
1600 completed focal episodes, using
8 independent deal blocks per configuration and
rotating each candidate through all seats within each block.
The separate automatic War path uses the same recorded deal count.
The receipt retains configuration-specific payoffs and interval
calculations alongside exact GNN document and neural checkpoint
identities. These comparisons condition on the recorded peer roster,
checkpoints, and deal blocks. A general strategy ranking would require
a larger design that varies those conditions.

## Matched policy returns across every declared decision-game configuration

The comparative study evaluates 5 policy families across
15 declared decision-game configurations. Its focal
experiment uses 64 independent deal blocks
per configuration and records 12,800 completed focal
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

For the GNN, 1 positive and
7 negative contrasts against the rule-informed
baseline passed the within-configuration Holm threshold of
0.05. For the neural policy, the corresponding counts
were 2 positive and
11 negative contrasts. The counts describe the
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

For each configuration the opening matrix averages over all focal
seats in 64 matched deal blocks. Klondike
uses paired solo layouts. The sign counts in the footer summarize the
direction of differences across configurations. See the native-unit
plots for pointwise intervals.

![Focal payoff differences from Baccarat through Hanabi. Each point averages the candidate's payoff minus deterministic rules across matched seats and 64 deal blocks. Rows identify policies and each horizontal axis uses the named game's native unit. Bars are pointwise percentile intervals resampling complete deals. Other seats use stochastic rules. The continuation gives Hearts through UNO under the same comparison.](../figures/study_paired_payoffs.png){#fig:study-paired-payoffs}

![Focal payoff differences from Hearts through UNO. Each point averages the candidate's payoff minus deterministic rules across matched seats and 64 deal blocks. Rows identify policies and horizontal axes use native units, including completion percentage points for Klondike. Bars are pointwise percentile intervals resampling complete deals. Other seats use stochastic rules, with matched solo layouts in Klondike. Compare directions within the named configuration and roster.](../figures/study_paired_payoffs_continued.png){#fig:study-paired-payoffs-continued}

## Head-to-head expected-score ratings within the eligible games

The head-to-head study uses 64 matched deals
per pair in each of 5 eligible configurations,
recording 6,400 episodes. Both seat assignments of a
deal enter the same block. The Elo-scale summaries and marginal intervals
[@fig:study-head-to-head] are specific to each game's roster and
win, tie and loss scoring. The underlying pair outcomes allow readers to
inspect ties and check where a fitted common ordering compresses the
observed matchup differences. The direct matchup matrix
[@fig:strategy-matchup-abstract] shows those direct scores before fitting.
In Five-card Draw the GNN earned 64.1% of
available score against the neural policy. The
95% pointwise deal-block interval is
55.8% to
71.5%, using
64 deals. The pool fit gives it
44.0% expected score for the same pairing.
The two quantities favor different policies. The pair describes that
opponent interaction on the sampled deals, and the fit compromises across
the full roster. A score cycle appears in the sample. The GNN outscored the
neural policy, which outscored the rule-informed policy, which in turn
outscored the GNN. Inference about a population-level cycle would require
a joint procedure.

In the heads-up UNO pool, the GNN won 124 seat-swapped
episodes and lost 4 against the neural policy. The
focal UNO experiment instead compares each policy while keeping the
stochastic peer fixed. The two results answer different questions.

Each pairing keeps both seat assignments from each of
64 matched deals in the same resampling
block. In the opening matrix, follow the highlighted GNN versus neural
row across games before reading the fitted scores.

![Head-to-head results from the committed benchmark study. Points place each policy on the horizontal Elo scale using a separate Bradley–Terry fit for each eligible two-seat game. A win earns full credit and a tie half. Bars give pointwise confidence intervals from refitting after resampling complete deals with both seat assignments and all pairs. The dashed line marks the within-game rating center. Each fit summarizes its own roster.](../figures/study_head_to_head.png){#fig:study-head-to-head}

## Robustness across independent checkpoints, held-out deals, and peer rosters

The extension compares 4 independently trained neural
checkpoints per game. Each checkpoint used
96 training episodes. The focal evaluation
used 128 held-out deal blocks per configuration across
15 game and seat configurations, with
3 named non-solo peer profiles and a separate solo layout
condition. It simulated 105,088 distinct focal episodes.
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
15 configurations, GNN contrasts against rules included both
a positive and a negative mean across tested rosters in
3 configurations. A solo configuration
contributes a single layout condition.

Texas Hold'em illustrates the size of the roster differences. The pooled
neural-minus-rule contrast was 1.146 net chips
with deterministic-rule peers, 1.142
with stochastic-rule peers, and -3.054 with GNN
peers. These are descriptive contrasts within the tested rosters. The
head-to-head rating arm below estimates a separate quantity from direct
competition.

![Peer-roster sensitivity from Baccarat through Hanabi. Each point is the seat-averaged candidate payoff minus deterministic rules on 128 shared held-out deals per configuration. Rows identify policies, and marker shapes and offsets distinguish peer rosters. Horizontal axes use native payoff units. Pointwise intervals resample complete deals for fixed policies and both the 4 training checkpoints and deals for neural RL. Compare roster estimates within the same rules and payoff scale.](../figures/robustness_focal.png){#fig:robustness-focal}

![Peer-roster sensitivity from Hearts through UNO. Each point is the seat-averaged candidate payoff minus deterministic rules on 128 shared held-out deals per configuration. Rows identify policies, and marker shapes and offsets distinguish peer rosters or solo layouts. Horizontal axes use native payoff units. Pointwise intervals resample complete deals for fixed policies and both the 4 training checkpoints and deals for neural RL. The Klondike panel compares policies on solo layouts.](../figures/robustness_focal_continued.png){#fig:robustness-focal-continued}

The seed comparison [@fig:robustness-seeds] retains checkpoint-level
directions. Each segment counts how many checkpoint means are below, equal
to, or above the indicated fixed comparator on the same deals. Of
43 configuration and roster combinations, neural
checkpoint contrasts changed sign in 0
comparisons against deterministic rules and in
1 comparisons against GNN.
A split cell exposes sensitivity to training even when a pooled mean has
one sign. The directions are descriptive, and a tie refers to the observed
mean difference. The dashboard retains the point estimate and deal interval
for each checkpoint.

![Checkpoint-level payoff directions from the committed strategy robustness study. Rows identify the game and seat count, and columns identify the fixed peer roster or solo-layout condition. Within each cell, labels count trained neural policies whose held-out mean was below, equal to, or above the fixed comparator, and segment widths show their shares. Means use each game's native payoff. Counts describe the tested checkpoints, and blank cells denote untested conditions.](../figures/robustness_seeds.png){#fig:robustness-seeds}

## Head-to-head rating sensitivity at measured trainable parameter counts

The expanded head-to-head study simulated 28,160
distinct seat-swapped episodes across 5 eligible
two-seat games. [@fig:robustness-ratings] shows how the within-game ratings
change when the neural checkpoint changes. Every neural checkpoint has
264 trainable scalar weights and biases. GNN,
rule, and random policies share the zero trainable coordinate. The count
of fixed GNN tensor cells is displayed separately for each game. Exact
coordinates keep a shared parameter count visible even where rating
markers overlap.

![Within-game rating sensitivity from the committed strategy robustness study. The horizontal axis counts trainable scalars, and the vertical axis gives Elo-scale Bradley–Terry ratings from seat-swapped play. Points come from separate fits, each combining one independent neural checkpoint with the fixed roster. Points can coincide. Segments show the observed minimum and maximum ratings across fits, and dashed lines mark the rating centers. The GNN's fixed tensor cell count appears separately.](../figures/robustness_ratings.png){#fig:robustness-ratings}

## Held-out learning curves and the size of the adaptive model families

The study evaluates 10 decision games and
15 game and seat configurations. Each trainable arm uses
3 independent training runs per configuration, with
checkpoints through 64 training episodes and
32 separate held-out deals per configuration. The campaign
executed 11,520 training episodes and
50,816 distinct held-out episodes. Model identity,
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
| GNN, A only | 2 | 11 | 2 | 15 |
| GNN, B only | 7 | 3 | 5 | 13 |
| GNN, joint A/B | 7 | 3 | 5 | 14 |
| Neural RL | 2 | 1 | 12 | 4 |

Table: Final-checkpoint contrasts from the committed learning-study
receipt. Columns count game and seat configurations by the sign of each
candidate's native-payoff mean minus fixed GNN on shared held-out deals,
and by whether the pointwise crossed interval includes zero. The counts
describe the measured checkpoints and peer policy. {#tbl:learning-directions}

In three-seat Hanabi, the joint variant gains
1.99 team points against fixed GNN, with a
pointwise interval from 1.05 to
2.88. That interval summarizes the pooled
contrast. The archived outcomes also let readers inspect each fitted
policy on the same held-out deals, as shown below.
A direct pairing with neural RL on the same deals gives the joint
variant 12 positive and 1
negative configuration means, with 4
intervals including zero. The dashboard shows all four checkpoint
series for this contrast.

![How does the held-out payoff contrast change with training exposure from Baccarat through Hanabi? The horizontal axis counts completed training episodes per policy and run. Points show seat-averaged payoff minus fixed GNN in each configuration's native unit. Ribbons give pointwise percentile intervals from resampling 3 training runs and 32 shared held-out deals per configuration. Peers use stochastic rules. Overlapping curves can have coincident means.](../figures/gnn_learning_curves.png){#fig:gnn-learning-curves}

![Held-out payoff contrasts from Hearts through UNO by training exposure. The horizontal axis counts completed training episodes per policy and run, and points show seat-averaged payoff minus fixed GNN in each configuration's native unit. Ribbons give pointwise percentile intervals resampling 3 training runs and 32 shared held-out deals per configuration. Peers use stochastic rules, with matched solo layouts for Klondike. The intervals apply to individual checkpoints on this shared schedule.](../figures/gnn_learning_curves_continued.png){#fig:gnn-learning-curves-continued}

### Archived payoffs by training seed and deal block {#recorded-payoffs-within-training-seeds-and-deals}

The archived learning diagnostic compares every recorded seat payoff
with the payoff of fixed GNN for the same configuration, seed, deal,
and focal seat. In all 11 configurations
where A-only learning had zero mean contrast at the final checkpoint,
the entire payoff vector agreed with fixed GNN in each of the
96 recorded seed–deal
blocks per configuration. These exact recorded ties cannot be explained
by positive and negative payoff differences canceling across seats or
deals. Different actions can still settle to the same payoff, and a
forecast can change even when the outcome stays the same.

For the joint variant in three-seat Hanabi, each training run faces the
same 32 held-out deals. The diagnostic
subtracts fixed GNN's team payoff for each focal seat and averages those
differences over the seats within a deal block. The rows below follow
the training seeds in the retained archive.

| Training seed in archive | Mean difference, team points | Deals with a negative difference |
|:---|---:|---:|
| First | +2.41 | 3 |
| Second | +2.25 | 4 |
| Third | +1.32 | 7 |

Table: Three-seat Hanabi outcomes for the final joint A/B checkpoint.
The denominator is 32 aligned held-out
deals per training seed. Each deal contributes its seat-averaged
team-point contrast against fixed GNN. The rows describe the recorded
training runs and deal schedule. {#tbl:archived-hanabi-seed-deltas}

The seed means are positive in this archive, although each seed has
deals on which its mean across seats is lower. The reused deals link
the rows statistically. The display describes variation within the
retained experiment, alongside the pooled pointwise interval in
[@fig:gnn-learning-curves].

![Which parts of the pooled learning results vary across seeds and deals? In the upper panel, marks show joint A/B minus fixed GNN in team points, averaged over focal seats within each of 32 aligned held-out Hanabi deals per training seed. Larger marks locate the seed means. The lower panel counts componentwise exact payoff-vector ties for A-only versus fixed GNN across 96 seed–deal blocks per configuration. These are descriptive marks from the retained archive. The learning-curve plates show the pooled pointwise intervals.](../figures/gnn_learning_variation.png){#fig:gnn-learning-variation}

The parameter inventory [@fig:gnn-learning-parameters] shows how many
stored cells are fixed, which families are enabled for learning, and how
many independent probability coordinates those cells represent. The
dashboard reports the corresponding scalars and array changes for each
game and checkpoint. Joint GNN learning exposes 99
to 234 supported cells, corresponding to
66 to 156 independent normalized
coordinates across profiles.

![Model inventory from the committed GNN learning-study receipt. Rows identify executable game profiles and the shared neural architecture. For joint A/B, the left panel counts stored scalars, separating fixed entries from supported learnable A and B cells. The right panel counts the independent learnable coordinates after column normalization. Each neural weight and bias is both a stored scalar and an independent parameter. Fixed GNN stores the same tensor cells as joint A/B and fits none.](../figures/gnn_learning_parameters.png){#fig:gnn-learning-parameters}

## Decision latency and model size on matched visible workloads

The cost receipt profiles 5 policies over
15 configurations and records
50,260 policy decisions. Candidates within a
configuration receive the same visible inputs. The median wall time
for a GNN recommendation ranges from 0.354 to
0.662 milliseconds across configurations.
[@fig:study-compute-cost] shows those medians alongside upper-tail
wall times, which describe the measured workload and runtime.

The GNN profiles contain 129 to
279 fixed tensor cells per executable model.
The neural network has 264 trainable scalar
weights and biases per game, frozen for evaluation. These storage
counts describe different classes of parameters. Readers can inspect
the declared tensors directly and repeat the timing protocol to
collect a fresh sample.

![Decision cost in the committed policy-cost study. In the upper panel, timing cells show median wall time above p95 wall time in milliseconds on shared projected decisions. Rows identify game and seat count, columns identify policies, and color encodes p95 on a logarithmic scale. Below, squares count fixed GNN tensor cells and diamonds count fitted neural weights and biases. Each count is shared across the studied seat counts of its game. The latency percentiles describe the warmed workload on the recorded machine.](../figures/study_compute_cost.png){#fig:study-compute-cost}

## Dealer rules, shoe composition, and expected returns in Blackjack and Baccarat

Blackjack has two evidence paths. The dealer calculation enumerates draws with the
stand-on-soft-seventeen rule. Its finite-shoe calculation updates composition after each
draw. Its infinite-deck calculation keeps the draw probabilities fixed. The dealer oracle
[@fig:dealer-oracle] compares the resulting bust probabilities conditional on the upcard. A
table calibrated to one composition can fail as an oracle for another, even when the dealing
and settlement code is correct. The committed record tests the published single-deck table
against the single-deck calculation and preserves the differences for the other conditions
[@griffin1999theory].

![Blackjack dealer bust probability conditional only on the upcard. The upper panel shows exact percentages under the stand-on-soft-seventeen rule for each recorded shoe model, integrating over every possible hole card. The lower panel gives each finite-shoe probability minus the infinite-shoe probability in percentage points. These distributions condition on the upcard before any peek result.](../figures/dealer_oracle.png){#fig:dealer-oracle}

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
8-deck configuration charges 5% on a winning
banker wager and pays 8 to one on a winning tie wager. The resulting
house edges are 1.0579% for banker, 1.2351% for player,
and 14.3596% for tie. These values come from exhaustive enumeration
evaluated numerically, so the displayed precision reflects rounding. An independently
implemented analyzer agrees with the rules-driven enumeration to the record's tolerance, and
the engine agrees with the rule core over 24 seeded coups. That
check compares dealt cards, both seats' payoffs, and the settlement index and observed
payout at seat zero. The seed applies to that engine check. The edges follow from the
enumeration.

![Banker draw and stand rules in Baccarat after the opening deal yields no natural. Rows give the banker's two-card total modulo ten. The main columns give the player's third-card value, with a separate column for a player stand. D and S mark draw and stand. The rule specifies the action upon reaching each cell. Expected wager returns also depend on the probability of reaching that cell and on terminal payouts.](../figures/baccarat_tableau.png){#fig:baccarat-tableau}

## Small-game strategic oracles and exact poker hand-class frequencies

Kuhn poker has an analytic value of $-1/18$ for the first seat under the
recorded rules [@kuhn1950poker]. The independent tabular oracle uses alternating
counterfactual regret minimization with regret flooring and linear averaging
[@zinkevich2007regret; @tammelin2014cfr]. In this algorithm family, a decision's
counterfactual value weights histories by chance and the opponents' reach probabilities.
The averaged strategy is a finite-iteration result whose payoff and exploitability can
then be evaluated exhaustively. The Kuhn profile's value is -0.055556 ante
units per hand and its exploitability is 2.769e-05 in the same units.
Exploitability is half the sum of the players' best-response values in their own payoff
signs in this heads-up zero-sum convention. The oracle searches for a pure best response
that uses a single action at a given information set across all indistinguishable hidden
deals. Enumerating those deals gives the chance weights for evaluating a response
available to the player.

Playing the Kuhn average profile through the rule core yields -0.05215 ante
units per hand over 20,000 deals, with standard error 0.00913.
Leduc adds a public card and a subsequent betting round, so the decision information
contains both a private holding and public chance and betting history [@southey2005bayes].
Its oracle evaluates its own average profile at -0.085603 ante units per
hand, with exploitability 8.379e-05. The matched rule-core simulation gives
-0.03500 over 20,000 deals, with standard error
0.024518. The Leduc comparison uses the oracle's evaluated profile as its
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

![Poker oracle checks from the committed Kuhn and Leduc records. Points give the seeded rule-core estimate of first-seat payoff for each averaged strategy in ante units per hand. Horizontal bars show normal-approximation intervals from the recorded Monte Carlo standard errors. The dashed references mark the analytic Kuhn value and the exhaustively evaluated Leduc profile. The Leduc reference falls just outside the plotted interval. The discrepancy from the simulated mean falls within the receipt's wider regression tolerance.](../figures/poker_oracles.png){#fig:poker-oracles}

The hand-frequency record covers 2,598,960 five-card sets and
133,784,560 seven-card sets by exact rank-pattern decomposition. A rank pattern
contributes its number of suit assignments, with assignments that reach a flush or straight
flush counted separately. The five-card totals agree with closed-form class counts and a
full concrete-hand enumeration. For seven cards, the independent classifier check compares
the decomposition against the evaluator on 2,000 sampled hands. The
check records agreement and retains a limited set of counterexamples if it finds
disagreements. The class-frequency figure [@fig:poker-space] shows the exact distributions.
The record also distinguishes the 1,326 physical starting hands from their
169 strategic rank-and-suitedness classes. The implemented heads-up
Hold'em equity calculation completes the board for a specified pair of holdings and shares
ties equally. A matchup table over starting-hand classes would also need to account for suit
configurations and card removal.

![Exact best-five hand frequencies for unconditioned card sets. Rows rank hand classes from straight flush to high card. Paired marks compare the shares among five-card and seven-card sets on a logarithmic horizontal scale. The table prints rounded percentages from the exhaustive class counts, and the denominators below give the enumerated set totals. Equity at specified holdings requires its own conditioning and enumeration.](../figures/poker_space.png){#fig:poker-space}

## War stopping behavior and empirical diagnostics for deck shuffles

The War simulator detects cycles by tracking repeated complete pre-battle positions under
its deterministic pickup rule. In the record's 5,000 seeded initial orders,
10.58% repeat a position. Games that terminate average 539.95
top-level battles. The engine uses a 20,000-battle cutoff and settles a stopped
game as a draw. Reaching a cutoff alone does not establish a repeated state, and the
reported average is conditional on termination. The record describes the observed games
and supplies no interval for either summary. A different collection order changes the
dynamical system and can change both summaries.

![Stopping and duration in the committed seeded War simulation under play-order pickup. The upper panel reports counts and shares by stop reason across all sampled games. The lower panel gives the median, mean, upper percentiles, and labeled minimum and maximum top-level battle counts among terminating games. Both panels show descriptive sample summaries.](../figures/war_stops.png){#fig:war-stops}

The shuffle record uses 600 shuffles per deck to compare the type
counts at each position to the deck's declared multiplicities. It reports the ratio of the
largest per-position discrepancy statistic to the recorded threshold. The largest ratio
across decks is 0.74486, for Tarot, below the threshold in the validation atlas
[@fig:validation-atlas]. The check also verifies repeated-key reproducibility and the
unchanged deck stream when seat-stream requests are reordered. Position counts can miss
dependence among cards within a shuffle. Small-deck permutation tests and exact preservation
checks provide additional diagnostics without treating this finite suite as proof of general
random-number quality. The bounded-integer implementation limit described in
the engine chapter concerns the sampling mechanism and applies independently
of whether the recorded position statistics meet their threshold.



---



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



---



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
| Kuhn tensor data | Ordered axes, declared values, and digests for the executable Kuhn play profile | `../figures/kuhn_play_tensors.json` |
| Archived learning diagnostic | Per-seed Hanabi deal differences and componentwise payoff-vector agreement | `output/reports/archived_learning_diagnostics.json` |
| Figure receipt | Source hashes and plotted output hashes | `../figures/figure_receipt.json` |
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



---



# Findings and open questions for card-game inference {#conclusion}

Cardference makes a decision traceable from the rules and the acting
seat's observations through a forecast to a legal move. A complete
trace recovers the state of the hand. The worked Kuhn model shows how a
queen and a king lead to different choices under the same declared
objective. A distinct Bayesian calculation shows how an opponent's
bet can shift the probability of a hidden rank when its action
likelihood is specified. The rule checks and the arithmetic audit
provide separate evidence for these parts of the workflow.

Matched play shows how the choice of comparison affects the conclusion.
A focal substitution estimates a payoff change under a fixed peer rule.
A direct matchup estimates the score against a specified opponent. In
Five-card Draw, the observed GNN–neural pairing favors GNN while the
fitted roster ordering favors the neural policy in that pairing.
Joint likelihood and transition learning gives mixed mean returns, with
most pointwise intervals against fixed GNN including zero. The archive
lets readers examine the variation within training seeds and deals and
verify payoff-vector ties at the level of the recorded outcomes.

The next questions follow from these distinctions. A calibration study
can compare fixed and fitted forecasts on the same held-out observations
and executed controls. A test of the contribution of epistemic value
can vary that score term while preserving the model, action interface,
and deals. A study of play with unfamiliar partners or opponents can
sample their strategies and vary them independently of the deal
schedule. The declarations, figure inputs, event logs and archived
outcomes give each experiment a way to state and check its own claim.



---



# How tensor declarations support numerical verification {#sec:gnn-supplement}

## Shipped model files and what they specify

Cardference uses Generalized Notation Notation (GNN) to describe discrete
generative models. The shipped play documents declare categorical likelihoods,
action-conditioned transitions, log preferences, initial state priors, and
policy priors. The runtime binds these declarations to the game. It supplies
the named state labels and the observation and action encoders, checks the
arrays and their declared dependencies, and uses an engine-projected view
of the acting seat [@smekal2023gnn; @dacosta2020discrete].

The [Kuhn play document](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/kuhn_play.gnn.md) supplies every array in the tensor reference [@fig:kuhn-model-reference].
[Five-card Draw](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/draw5_play.gnn.md) uses the same schema and encodes each legal
replacement mask through the cards it retains. [Hanabi](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/hanabi_play.gnn.md)
encodes clues and card moves with the evidence visible to the acting seat.
The [shipped model catalog](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/README.md) lists the corresponding documents for
the other games. These profiles score the legal moves exposed by the rule
engine. War's automatic path has no player decision.

The following selected lines from the Kuhn play document illustrate
the source syntax. `GNNVersionAndFlags` names the notation version used
by the document. The upstream parser's software release is pinned
separately in `specs/gnn-pin.json` [@friedman2026gnn].

```text
## GNNVersionAndFlags
GNN v1.1

## StateSpaceBlock
s_f0[3,1,type=int]
s_f1[3,1,type=int]
o_m0[3,1,type=int]
A_m0[3,3,type=float]
B_f1[3,3,12,type=float]

## Connections
s_f0-A_m0
s_f0-B_f1
B_f1>s_f1
u_c1-B_f1

## InitialParameterization
C_m1={(-2.000000000000000,0.000000000000000,2.000000000000000)}

## Time
ModelTimeHorizon=1

## CardGameBinding
cards:game=kuhn
cards:deck=kuhn3
cards:seat_mode=relative
cards:controls=pass,bet,fold,call
cards:A_source=declared(context_and_consequence)
cards:B_source=declared(sticky_context_and_control_forecast)
```

The likelihood `A_m0` is indexed by observed rank, then current outlook.
The transition `B_f1` is indexed by successor consequence, current outlook,
then control. The control axis groups pass, bet, fold, and call, in that
order, with adverse, neutral, and favorable cues within each group. A
probability column sums over the leading observation or successor axis.
The log-preference vector `C_m1` follows the order of consequence
observations, and `C_m0` follows the order of context observations. The
state priors `D_f0` and `D_f1` follow factor-state order, and `E` follows
the renderer's policy table.

At the opening, the encoded rank conditions the outlook. The forecast
likelihood `A_m1` is the identity, and a uniform evidence vector in
that modality contributes a constant during filtering. At subsequent
focal decisions, the previous belief is propagated with the control
of the move actually committed. The agent uses each eligible control
to forecast observations, combines expected log preference with the
predicted information gain about its model states, and ranks moves
using that score and the policy prior. The
[full-precision tensor data for this edition](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/output/%66igures/kuhn_play_tensors.json) and the recorded inference example
show the same declared model [@fig:inference-atlas; @sec:active-inference].

![Which arrays determine the audited Kuhn move? Likelihood rows are observations and columns are parent states. Outlook transition rows are successor outlooks, and consequence transition rows are forecast categories. Consequence slices are grouped by move and cue. The plate labels rounded probabilities, log preferences, state priors, and the policy prior for the declared executable model. The linked tensor export supplies full precision. These arrays define a seat-relative ordinal forecast.](../figures/kuhn_model_reference.png){#fig:kuhn-model-reference}

## Recompute the opening scores for pass and bet {#recompute-the-opening-score-ordering}

The following calculation selects axes by their declared labels and
uses the same tensor operations as the [worked opening](#kuhn-worked-opening).
It computes only the consequence terms
that differ between the legal moves in this example. Both moves share
the outlook term and have the same policy prior.

```{.text data-language="python"}
import numpy as np
from gnn_cards.aif.decision_models import profile_codec
from gnn_cards.api import Observation
from gnn_cards.dashboard.model_inspection import inspect_tensor

model = "kuhn-play"
likelihood = inspect_tensor(model, "A_m0")
transition = inspect_tensor(model, "B_f1")
prior = np.asarray(inspect_tensor(model, "D_f0")["values"])
preference = np.asarray(inspect_tensor(model, "C_m1")["values"])
rank_labels = likelihood["axes"][0]["labels"]
rank_table = np.asarray(likelihood["values"])
forecast_table = np.asarray(transition["values"])
_, encode_action = profile_codec("kuhn")

for rank, expected in (("Queen", "pass"), ("King", "bet")):
    rank_index = rank_labels.index(rank)
    observation = Observation(player=0, visible={}, private={"card_index": rank_index})
    outlook = prior * rank_table[rank_index]
    outlook /= outlook.sum()
    scores = {}
    for move in ("pass", "bet"):
        control = encode_action(observation, move)[-1]
        forecast = forecast_table[:, :, control] @ outlook
        support = forecast > 0
        entropy = -np.dot(forecast[support], np.log(forecast[support]))
        scores[move] = np.dot(preference, forecast) + entropy
    assert max(scores, key=scores.__getitem__) == expected
```

The calculation uses the same declared outlook and consequence axes
as the inspected model. The card-aware response calculation
[@eq:aif-kuhn-posterior] instead conditions on a rank-specific betting
likelihood. Its input is an opponent strategy, so the full tensor
reference for the opening forecast cannot supply it.

## Inspect a slice and run a fixed or adaptive agent

In the checkout, start Python with `uv run --locked python` using the
project's pinned `uv`. An environment with the distribution installed also
works. The following code prints the runtime parser identity, model
document digest, and transition matrix for a favorable bet cue in the
row and column order reported by the inspector.

```{.text data-language="python"}
import numpy as np
from gnn_cards.dashboard.model_inspection import (
    inspect_model,
    inspect_tensor,
)

info = inspect_model("kuhn-play")
tensor = inspect_tensor("kuhn-play", "B_f1")
rows, columns, controls = tensor["axes"]
choice = controls["labels"].index("bet / favorable cue")
matrix = np.asarray(tensor["values"])[..., choice]
assert np.allclose(matrix.sum(axis=0), 1)
print(info["runtime_parser"])
print(info["document"]["sha256"])
print(rows["labels"], columns["labels"])
print(matrix)
```

The fixed agent uses those shipped arrays. Learning modes `"a"`, `"b"`,
and `"ab"` fit the likelihoods, transitions, or both. The learner
accumulates belief-weighted counts from the seat's encoded cues and
executed controls. A category derived from the seat's settled payoff
supplies evidence for the final consequence transition. Counts apply at
settlement. The fit preserves structural zeros, deterministic columns,
and the declared preferences and priors. Checkpoints bind the fitted
arrays and their Dirichlet concentrations to the source document digest.
Import freezes updates by default, while `adapt_checkpoint=True` resumes
adaptation [@sec:active-inference; @sec:benchmark-methods].

The next example runs complete Kuhn hands. The fixed and adaptive agents
start from the same model and deal. The fitted checkpoint is evaluated
under a separate seed and checked for mutation.

```{.text data-language="python"}
from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import load_game

game = load_game("kuhn")
fixed = build_game_gnn_agent("kuhn", seat=0)
adaptive = build_game_gnn_agent("kuhn", seat=0, learning="ab")

def run_hand(agent, seed):
    peers = [agent, FirstLegalAgent()]
    return Orchestrator(game, peers, SeedTree(seed)).play_episode(0)

run_hand(fixed, seed=7)
run_hand(adaptive, seed=7)
checkpoint = adaptive.learning_checkpoint()
assert checkpoint is not None and checkpoint["episodes"] == 1
frozen = build_game_gnn_agent("kuhn", seat=0, checkpoint=checkpoint)
run_hand(frozen, seed=8)
assert frozen.learning_checkpoint() == checkpoint
print(checkpoint["updates"])
```

## Analytical probes for checking the declared arrays {#analytical-probes-and-verification}

The analytical documents declare model structure and derivation settings.
Entries such as `cards:A_source=derived(shoe=eight_deck)` in the Baccarat
document describe how its binding obtains the numeric arrays.
The [Kuhn probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/specs/kuhn_aif_p1.gnn.md) starts from the first seat, represents opponent
rank and a coarse betting node, and uses a specified opponent policy.
The [Leduc probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md) models the betting and board-reveal sequence
under its rank and opponent abstractions. The [Blackjack probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md)
derives hit and stand consequences under its dealer and shoe assumptions.
The [Baccarat probe](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/gnn/templates/baccarat_aif_p1.gnn.md) enumerates coup outcome probabilities
under the specified finite shoe and maps outcomes to wager settlement.
These models provide distinct analytic checks and examples for
inspection [@tbl:gnn-models; @fig:model-tensor-atlas].

The installed application verifies the shipped document bytes and parses
them with the pinned upstream GNN package. Cardference binds the results
and runs NumPy state and policy inference during play. `./run.sh gnn`
compares this upstream binding with Cardference's local reference on the
same bytes, including tensor and policy-table agreement and numerical
agreement on synthetic observations [@fig:gnn-execution-paths]. The
optional `aif` extra supplies the pymdp backend for fixed models. Its
equivalence fixtures compare posteriors, policy scores, and policy
probabilities for analytical Kuhn and Blackjack. They also check prior
propagation in analytical Kuhn and across synthetic cue sequences for the
shipped play models [@heins2022pymdp; @pymdp2026software]. The following
checkout commands exercise backend equivalence and upstream conformance.

```{.text data-language="sh"}
uv sync --locked --extra dev --extra aif
GATE_REQUIRE_PYMDP=1 ./run.sh test
./run.sh gnn
```

For the shipped play profiles, the [trajectory audit](https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/paper-v1/src/gnn_cards/validation/golden/model_inference_audit.json) independently
enumerates model states, checks propagated priors and policy arithmetic,
and checks the correspondence between modeled controls and enabled
engine moves. The [learning archive](https://github.com/ActiveInferenceInstitute/Active_Cardference/tree/paper-v1/output/benchmarks/learning-study-cee4b482) separately records
the frozen evaluation, source identities, training checkpoints, and
ordered payoffs. The archived experiments used the local reader and
NumPy. These checks establish the calculations on their specified inputs.
Classical game records and matched policy comparisons
supply additional evidence about the game rules and policy outcomes
[@fig:model-inference-audit; @sec:classical-results].



---



# References

::: {#refs}
:::

```{=html}
</div>
```
