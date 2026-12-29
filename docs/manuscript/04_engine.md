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

![When information becomes available in heads-up fixed-limit poker. The declared phases run left to right, with diamonds marking opportunities to deal or reveal cards. In Five-card Draw, replacements are private and the draw count is public. In Texas Hold’em, the successive board counts are public, hole cards stay private until showdown, and the nonbutton seat opens the postflop betting rounds. A fold can settle either game early.](../../output/figures/poker_rounds.png){#fig:poker-rounds}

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

::: {.remark #rem:bounded-rejection title="Bounded-integer limit in the recorded runs"}
The earlier `bounded_below` implementation tested $x<M\bmod n$ for rejection.
To see the consequence, take $n=6$ and the engine's word range
$M=2^{64}=6q+4$. Before rejection, $q+1$ raw inputs map to zero. All four
rejected inputs are in that bin, leaving $q-3$ accepted inputs for zero.
Uniformity among the $6q$ accepted inputs would require $q$ per bin.
Thus [@prop:residual-deal] describes the ideal shuffle law. The recorded
shuffle statistics are empirical sanity checks and do not prove uniformity
of that sampler. The corrected implementation tests the low word of $y$
as in Lemire's method above. The recorded runs retain their original
sampling rule and should be reproduced at their recorded revision.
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
