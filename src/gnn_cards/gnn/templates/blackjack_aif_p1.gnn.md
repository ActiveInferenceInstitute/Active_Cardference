# GNN Example: Blackjack AIF Agent (focal player)
# GNN Version: 1.0

## GNNSection
BlackjackAIF_P1

## GNNVersionAndFlags
GNN v1

## ModelName
Blackjack Active Inference Agent (infinite-deck shoe)

## ModelAnnotation
Three hidden factors plus a round phase. The hand factor holds the player's
best total (hard 4..21, soft 12..21, bust, settled); "settled" is absorbing and
marks that the hand has already been paid. The upcard factor is observed at the
deal. The dealer factor holds the dealer's play-out state and reports "settled"
once the round has been paid, so a round is paid exactly once. The phase factor
is a deterministic function of the action sequence, which keeps it independent
of the hand and makes the factorised expected free energy exact. Observations:
hand total, dealer upcard, payoff outcome. Preferences are chip payoffs scaled
by inverse temperature beta.
Policy intent: there is no opponent prior here - the "opponent" is the shoe
(`cards:A_source=derived(shoe=infinite)`) and a deterministic S17 dealer
(`cards:B_source=derived(shoe=infinite,dealer=S17)`), and the payoff renderer
declares beta = 1.0, so the pragmatic term is unscaled relative to the
epistemic term. The optimal policy here is therefore exploration-weighted
rather than expected-value maximising; Bayes-optimal play appears at large
beta, not at beta 1. The declared rules are simplified - hit/stand only, no
double, split, insurance or surrender, no natural-blackjack bonus, no
hole-card peek, infinite shoe - so a measured gap between this policy and
canonical basic strategy compares objectives and action sets, not the
performance of the agent.

## StateSpaceBlock
s_f0[30,1,type=int]    # hand: hard 4..21, soft 12..21, bust, settled
s_f1[10,1,type=int]    # dealer upcard: 2..9, 10, A
s_f2[8,1,type=int]     # dealer: not_played, 17, 18, 19, 20, 21, bust, settled
s_f3[3,1,type=int]     # phase: playing, settling, reported
o_m0[30,1,type=int]    # observed hand total
o_m1[10,1,type=int]    # observed dealer upcard
o_m2[5,1,type=int]     # outcome: ongoing, win, lose, push, neutral
u_c0[2,1,type=int]     # hand control: hit, stand
u_c1[1,1,type=int]     # upcard is not controllable
u_c2[2,1,type=int]     # dealer control: not played, played out
u_c3[2,1,type=int]     # phase control: keep playing, settle
A_m0[30,30,type=float]
A_m1[10,10,type=float]
A_m2[5,30,8,type=float]
B_f0[30,30,3,2,type=float]
B_f1[10,10,1,type=float]
B_f2[8,8,10,2,type=float]
B_f3[3,3,2,type=float]
C_m2[5,type=float]
D_f0[30,type=float]
D_f1[10,type=float]
D_f2[8,type=float]
D_f3[3,type=float]
G[64,type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
D_f2-s_f2
D_f3-s_f3
s_f0-A_m0
s_f0-A_m2
s_f2-A_m2
A_m0-o_m0
A_m1-o_m1
A_m2-o_m2
s_f0-B_f0
s_f3-B_f0
s_f1-B_f1
s_f1-B_f2
s_f2-B_f2
s_f3-B_f3
t-s_f0
t-s_f1
t-s_f2
t-s_f3
u_c0-B_f0
u_c1-B_f1
u_c2-B_f2
u_c3-B_f3
C_m2>G
G>u_c0
G>u_c2
G>u_c3

## InitialParameterization
D_f0={(0.005917160,0.011834320,0.017751479,0.023668639,0.029585799,0.035502959,0.041420118,0.047337278,0.088757396,0.082840237,0.076923077,0.071005917,0.065088757,0.059171598,0.053254438,0.047337278,0.094674556,0.000000000,0.005917160,0.011834320,0.011834320,0.011834320,0.011834320,0.011834320,0.011834320,0.011834320,0.011834320,0.047337278,0.000000000,0.000000000)}
D_f1={(0.076923,0.076923,0.076923,0.076923,0.076923,0.076923,0.076923,0.076923,0.307692,0.076923)}
D_f2={(1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0)}
D_f3={(1.0,0.0,0.0)}
C_m2={(0.0,1.0,-1.0,0.0,0.0)}  # multiplied by beta in renderer
# A_*, B_f* derived by gnn_cards.aif.derive_ab(game="blackjack", seat=0, shoe=...)

## Equations
Q(s) = sigma(ln D + ln A^T o)
G(pi) = sum_tau [ KL(Q(o|pi) || P(o)) + E_Q(s|pi)[H(A)] ]
Q(pi) = sigma(-gamma * G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=2

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
s_f2=HiddenState
s_f3=HiddenState
o_m0=Observation
o_m1=Observation
o_m2=Observation
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
A_m2=LikelihoodMatrix
B_f0=TransitionMatrix
B_f1=TransitionMatrix
B_f2=TransitionMatrix
B_f3=TransitionMatrix
C_m2=LogPreferenceVector
D_f0=Prior
D_f1=Prior
D_f2=Prior
D_f3=Prior
G=ExpectedFreeEnergy
u_c0=Action
u_c2=Action
u_c3=Action

## CardGameBinding
cards:game=blackjack
cards:deck=french52
cards:focal_seat=0
cards:A_source=derived(shoe=infinite)
cards:B_source=derived(shoe=infinite,dealer=S17)
cards:C_source=payoff_to_logpref(beta=1.0)

## Footer
BlackjackAIF_P1

## Signature
Prepared for gnn_cards v0.1
