# GNN Example: Kuhn Poker AIF Agent (Player 1)
# GNN Version: 1.0

## GNNSection
KuhnPokerAIF_P1

## GNNVersionAndFlags
GNN v1

## ModelName
Kuhn Poker Active Inference Agent (first to act)

## ModelAnnotation
Two hidden factors: own card (known after deal; kept as factor for generality)
and opponent card (hidden). Betting-history factor is controllable.
Observations: own card, opponent action, showdown outcome.
Preferences derived from chip payoffs with inverse temperature beta.
Policy intent: the declared opponent prior is uniform (`learned_dirichlet`
alpha 1) and beta is 1, so the optimal policy here is an exploring best response
to a uniform opponent, not Kuhn equilibrium play. The analytic value -1/18 is a
Nash-equilibrium value and is not this document's target; a reader who needs
equilibrium play should change the declared opponent prior and beta, and should
not read the document's measured exploitability as a derivation or renderer
fault.

## StateSpaceBlock
s_f0[3,1,type=int]     # own card {J,Q,K}
s_f1[3,1,type=int]     # opponent card {J,Q,K}
s_f2[6,1,type=int]     # betting node {start, p1_check, p1_bet, p2_bet_after_check, terminal_fold, terminal_showdown}
o_m0[3,1,type=int]     # observed own card
o_m1[3,1,type=int]     # observed opponent action {none, check/fold, bet/call}
o_m2[5,1,type=int]     # outcome {ongoing, -2, -1, +1, +2}
u_c2[2,1,type=int]     # action {pass, bet}
A_m0[3,3,3,6,type=float]
A_m1[3,3,3,6,type=float]
A_m2[5,3,3,6,type=float]
B_f2[6,6,2,type=float]
C_m2[5,type=float]
D_f0[3,type=float]
D_f1[3,type=float]
D_f2[6,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
D_f2-s_f2
s_f0-A_m0
s_f1-A_m2
s_f2-A_m1
s_f2-A_m2
A_m0-o_m0
A_m1-o_m1
A_m2-o_m2
s_f2-B_f2
t-s_f2
u_c2-B_f2
C_m2>G
G>u_c2

## InitialParameterization
D_f0={(0.3333,0.3333,0.3333)}
D_f1={(0.3333,0.3333,0.3333)}   # renderer conditions on s_f0 (no replacement)
C_m2={(0.0,-2.0,-1.0,1.0,2.0)}  # multiplied by beta in renderer
# A_*, B_f2 derived by gnn_cards.aif.derive_ab(game="kuhn", seat=0, opponent_policy=...)

## Equations
Q(s) = sigma(ln D + ln A^T o)
G(pi) = sum_tau [ KL(Q(o|pi) || P(o)) + E_Q(s|pi)[H(A)] ]
Q(pi) = sigma(-gamma * G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=3

## ActInfOntologyAnnotation
s_f1=HiddenState
s_f2=HiddenState
o_m1=Observation
o_m2=Observation
A_m2=LikelihoodMatrix
B_f2=TransitionMatrix
C_m2=LogPreferenceVector
D_f1=Prior
G=ExpectedFreeEnergy
u_c2=Action

## CardGameBinding
cards:game=kuhn
cards:deck=explicit(J,Q,K)
cards:focal_seat=0
cards:A_source=derived
cards:B_source=derived(opponent=learned_dirichlet(alpha=1.0))
cards:C_source=payoff_to_logpref(beta=1.0)

## Footer
KuhnPokerAIF_P1

## Signature
Prepared for gnn_cards v0.1
