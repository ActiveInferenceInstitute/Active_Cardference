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
