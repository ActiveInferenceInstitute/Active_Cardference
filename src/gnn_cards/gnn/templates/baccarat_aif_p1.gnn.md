# GNN Example: Baccarat AIF Agent (bet choice)
# GNN Version: 1.0

## GNNSection
BaccaratAIF_P1

## GNNVersionAndFlags
GNN v1

## ModelName
Baccarat Active Inference Agent (eight-deck shoe, bet selection)

## ModelAnnotation
Baccarat play is fixed by rule, so the decision the game offers is the bet
placed before the deal: banker, player or tie. The outcome factor holds the
resolved round (banker, player or tie) with the exact eight-deck outcome
distribution as its prior; the bet factor is set by the control; the phase
factor resolves once and stays resolved. The single observation is the
settlement of the agent's own bet, so the agent observes "ongoing" while the
coup is unresolved and then the payout (lose, push, banker bet pays, player bet
pays, tie bet pays). Preferences are the payout values scaled by beta, which
makes the pragmatic expected free energy of each bet exactly the classical
baccarat edge.

## StateSpaceBlock
s_f0[3,1,type=int]      # outcome: banker, player, tie
s_f1[3,1,type=int]      # bet: banker, player, tie
s_f2[2,1,type=int]      # phase: placed, resolved
o_m0[6,1,type=int]      # settlement: ongoing, lose, push, banker/player/tie bet pays
u_c1[3,1,type=int]      # bet control: banker, player, tie
A_m0[6,3,3,2,type=float]
B_f0[3,3,1,type=float]
B_f1[3,3,3,type=float]
B_f2[2,2,1,type=float]
C_m0[6,type=float]
D_f0[3,type=float]
D_f1[3,type=float]
D_f2[2,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
D_f2-s_f2
s_f0-A_m0
s_f1-A_m0
s_f2-A_m0
A_m0-o_m0
s_f0-B_f0
s_f1-B_f1
s_f2-B_f2
t-s_f0
t-s_f1
t-s_f2
u_c1-B_f1
C_m0>G
G>u_c1

## InitialParameterization
D_f0={(0.458597,0.446247,0.095156)}   # exact eight-deck outcome distribution
D_f1={(0.333333,0.333333,0.333333)}   # set by the control on the first step
D_f2={(1.0,0.0)}                      # placed, then resolved
C_m0={(0.0,-1.0,0.0,0.95,1.0,8.0)}    # payout values, multiplied by beta in the renderer
# A_m0, B_f*, and the D_f0 values above are derived by
# gnn_cards.aif.derive_ab(game="baccarat", seat=0, shoe="eight_deck")

## Equations
Q(s) = sigma(ln D + ln A^T o)
G(pi) = sum_tau [ KL(Q(o|pi) || P(o)) + E_Q(s|pi)[H(A)] ]
Q(pi) = sigma(-gamma * G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=1

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
s_f2=HiddenState
o_m0=Observation
A_m0=LikelihoodMatrix
B_f0=TransitionMatrix
B_f1=TransitionMatrix
B_f2=TransitionMatrix
C_m0=LogPreferenceVector
D_f0=Prior
D_f1=Prior
D_f2=Prior
G=ExpectedFreeEnergy
u_c1=Action

## CardGameBinding
cards:game=baccarat
cards:deck=repeat(french52,8)
cards:focal_seat=0
cards:A_source=derived(shoe=eight_deck)
cards:B_source=derived(rules=punto_banco)
cards:C_source=payoff_to_logpref(beta=1.0)

## Footer
BaccaratAIF_P1

## Signature
Prepared for gnn_cards v0.1
