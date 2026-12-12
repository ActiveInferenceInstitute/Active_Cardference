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

![Deck recipes and their game bindings. The catalog groups packaged and inline recipes named in game declarations above the other packaged decks. Each row identifies the composition operation and any named inputs, resolved counts of distinct card types and physical instances, and the consuming game identifiers. Repeated decks preserve the type count and increase the number of instances.](../../output/figures/deck_game_map.png){#fig:deck-game-map}

The game view in [@fig:game-capabilities] separates supported seat counts
and executable rules from shipped GNN documents and the scope of the
committed evidence. Hanabi and UNO have declared seat ranges, while Hearts
uses a fixed competitive table and Klondike a solo configuration. These
counts describe the implemented variants. A broader rule set can change
the state space or legal decisions even when it uses the same deck.

![Engine support, GNN play declarations, and validation coverage by registered game. Rows give supported seat counts and engine status. Circles mark shipped GNN play models and diamonds mark game-specific classical records. The audit column counts focal decisions from the fixed trajectories across the recorded seat configurations for each game. Shared hand-ranking and shuffle checks are documented in the results.](../../output/figures/game_capabilities.png){#fig:game-capabilities}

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
