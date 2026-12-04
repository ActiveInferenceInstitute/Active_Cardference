# GNN Example: Leduc Hold'em AIF Agent (first to act)
# GNN Version: 1.0

## GNNSection
LeducHoldemAIF_P1

## GNNVersionAndFlags
GNN v1

## ModelName
Leduc Hold'em Active Inference Agent (first to act)

## ModelAnnotation
Four hidden factors: the focal player's card, the opponent's card, the public
board card (hidden until the second betting round) and the public betting state.
The betting state is enumerated exactly - every decision node, fold terminal,
round transition, showdown pot and the absorbing paid state - so the factorised
expected free energy is the exact expected payoff of a policy rather than an
abstraction of it. Observations: own card, the opponent's last action, the board,
and the outcome (ongoing, split, neutral after payment, or the paid-out payoff).
The opponent follows a fixed policy per public state; preferences are the payoff
values scaled by beta.
Policy intent: the declared opponent policy is always_call and beta is 1, so the
optimal policy here is an exploring best response to that opponent, not Leduc
equilibrium play. The derived dynamics follow the declared opponent policy, so a
deviating engine opponent is a declared misspecification rather than a derivation
fault; a reader who needs equilibrium play should change the declared opponent
and beta.

## StateSpaceBlock
s_f0[3,1,type=int]      # own card {J,Q,K}
s_f1[3,1,type=int]      # opponent card {J,Q,K}
s_f2[4,1,type=int]      # board: none, J, Q, K
s_f3[51,1,type=int]      # public betting state
o_m0[3,1,type=int]      # observed own card
o_m1[4,1,type=int]      # opponent action: none, fold, call, raise
o_m2[4,1,type=int]      # observed board
o_m3[17,1,type=int]     # outcome: ongoing, split, neutral, -/+1, -/+3 ... -/+13
u_c3[3,1,type=int]      # focal action: fold, call/check, raise/bet
A_m0[3,3,type=float]
A_m1[4,51,type=float]
A_m2[4,4,type=float]
A_m3[17,3,3,4,51,type=float]
B_f0[3,3,1,type=float]
B_f1[3,3,1,type=float]
B_f2[4,4,51,1,type=float]
B_f3[51,51,3,type=float]
C_m3[17,type=float]
D_f0[3,type=float]
D_f1[3,type=float]
D_f2[4,type=float]
D_f3[51,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
D_f2-s_f2
D_f3-s_f3
s_f0-A_m0
s_f3-A_m1
s_f2-A_m2
s_f0-A_m3
s_f1-A_m3
s_f2-A_m3
s_f3-A_m3
A_m0-o_m0
A_m1-o_m1
A_m2-o_m2
A_m3-o_m3
s_f0-B_f0
s_f1-B_f1
s_f2-B_f2
s_f3-B_f2
s_f3-B_f3
t-s_f0
t-s_f1
t-s_f2
t-s_f3
u_c3-B_f3
C_m3>G
G>u_c3

## InitialParameterization
D_f0={(0.333333,0.333333,0.333333)}
D_f1={(0.333333,0.333333,0.333333)}   # uniform under the declared infinite shoe
D_f2={(1.0,0.0,0.0,0.0)}              # hidden until the round transition
D_f3={(1.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0)}                       # start node, exactly one-hot
C_m3={(0.0,0.0,0.0,-1.0,1.0,-3.0,3.0,-5.0,5.0,-7.0,7.0,-9.0,9.0,-11.0,11.0,-13.0,13.0)}   # payoff values, multiplied by beta in the renderer
# A_m*, B_f*, and the D_f* values above are derived by
# gnn_cards.aif.derive_ab(game="leduc", seat=0, opponent="always_call")
# public node, 0..50: r1:start, r1:c, r1:r, r1:rr, r1:cr, r1:crr (and their folds), the
# round-1 -> round-2 transitions, the same six sequences and folds in round 2 for each
# entry pot (1, 3, 5), the seven showdown pots, and the absorbing paid state

## Equations
Q(s) = sigma(ln D + ln A^T o)
G(pi) = sum_tau [ KL(Q(o|pi) || P(o)) + E_Q(s|pi)[H(A)] ]
Q(pi) = sigma(-gamma * G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=3

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
s_f2=HiddenState
s_f3=HiddenState
o_m0=Observation
o_m1=Observation
o_m2=Observation
o_m3=Observation
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
A_m2=LikelihoodMatrix
A_m3=LikelihoodMatrix
B_f0=TransitionMatrix
B_f1=TransitionMatrix
B_f2=TransitionMatrix
B_f3=TransitionMatrix
C_m3=LogPreferenceVector
D_f0=Prior
D_f1=Prior
D_f2=Prior
D_f3=Prior
G=ExpectedFreeEnergy
u_c3=Action

## CardGameBinding
cards:game=leduc
cards:deck=leduc6
cards:focal_seat=0
cards:A_source=derived(shoe=infinite)
cards:B_source=derived(opponent=always_call)
cards:C_source=payoff_to_logpref(beta=1.0)

## Footer
LeducHoldemAIF_P1

## Signature
Prepared for gnn_cards v0.1
