# GNN model for Baccarat play

## GNNSection
BaccaratPlayForecast

## GNNVersionAndFlags
GNN v1.1

## ModelName
Baccarat seat-relative play forecast

## ModelAnnotation
The wager is placed without a shoe observation. Ordinal wager outlooks favor
Banker and Player over Tie, following the exact house-edge ordering. The
separate Baccarat research document models actual coup probabilities.

The latent outlook states are adverse, balanced, favorable. The context sensor reports
Adverse cue, No cue before bet, Favorable cue. The one-step consequence states are
Loss, Push, Win. Consequence is a forecast modality and
has a uniform, neutral observation during perception. Each legal engine move
maps to a semantic control with one of three observable evidence levels. All
mapped moves are compared by the policy posterior. Moves with the same control
and evidence level share a score.

Transition probabilities are specified model assumptions. A control's location
uses its named bias, its context slope and a 0.9 evidence weight.
Forecast logits are negative location, 0.45, and positive location.
The model uses the seat projection and fixed model parameters.

## StateSpaceBlock
s_f0[3,1,type=int]
s_f1[3,1,type=int]
o_m0[3,1,type=int]
o_m1[3,1,type=int]
u_c1[9,1,type=int]
A_m0[3,3,type=float]
A_m1[3,3,type=float]
B_f0[3,3,1,type=float]
B_f1[3,3,9,type=float]
C_m0[3,type=float]
C_m1[3,type=float]
D_f0[3,type=float]
D_f1[3,type=float]
E[9,type=float]
G[pi,type=float]
t[1,type=int]

## Connections
D_f0-s_f0
D_f1-s_f1
s_f0-A_m0
s_f1-A_m1
A_m0-o_m0
A_m1-o_m1
s_f0-B_f0
s_f0-B_f1
B_f1>s_f1
u_c1-B_f1
t-s_f0
t-s_f1
E>G
C_m0>G
C_m1>G
G>u_c1

## InitialParameterization
A_m0={(0.750000000000000,0.125000000000000,0.125000000000000),(0.125000000000000,0.750000000000000,0.125000000000000),(0.125000000000000,0.125000000000000,0.750000000000000)}
A_m1={(1.000000000000000,0.000000000000000,0.000000000000000),(0.000000000000000,1.000000000000000,0.000000000000000),(0.000000000000000,0.000000000000000,1.000000000000000)}
B_f0={((0.766666666666667),(0.116666666666667),(0.116666666666667)),((0.116666666666667),(0.766666666666667),(0.116666666666667)),((0.116666666666667),(0.116666666666667),(0.766666666666667))}
B_f1={((0.536644544503228,0.263658287184316,0.083914343145109,0.542677104875936,0.269135298520462,0.086442714399032,0.612426525497570,0.338484450318203,0.121752364099980),(0.536644544503228,0.263658287184316,0.083914343145109,0.542677104875936,0.269135298520462,0.086442714399032,0.612426525497570,0.338484450318203,0.121752364099980),(0.536644544503228,0.263658287184316,0.083914343145109,0.542677104875936,0.269135298520462,0.086442714399032,0.612426525497570,0.338484450318203,0.121752364099980)),((0.363338878017847,0.439067824122556,0.343709407284291,0.360147796394169,0.439313913137483,0.347054536485914,0.319714681212429,0.434622637362152,0.384517453038522),(0.363338878017847,0.439067824122556,0.343709407284291,0.360147796394169,0.439313913137483,0.347054536485914,0.319714681212429,0.434622637362152,0.384517453038522),(0.363338878017847,0.439067824122556,0.343709407284291,0.360147796394169,0.439313913137483,0.347054536485914,0.319714681212429,0.434622637362152,0.384517453038522)),((0.100016577478925,0.297273888693128,0.572376249570600,0.097175098729895,0.291550788342056,0.566502749115054,0.067858793290001,0.226892912319646,0.493730182861498),(0.100016577478925,0.297273888693128,0.572376249570600,0.097175098729895,0.291550788342056,0.566502749115054,0.067858793290001,0.226892912319646,0.493730182861498),(0.100016577478925,0.297273888693128,0.572376249570600,0.097175098729895,0.291550788342056,0.566502749115054,0.067858793290001,0.226892912319646,0.493730182861498))}
C_m0={(0.000000000000000,0.000000000000000,0.000000000000000)}
C_m1={(-2.000000000000000,0.000000000000000,2.000000000000000)}
D_f0={(0.333333333333333,0.333333333333333,0.333333333333333)}
D_f1={(0.000000000000000,1.000000000000000,0.000000000000000)}
E={(0.111111111111111,0.111111111111111,0.111111111111111,0.111111111111111,0.111111111111111,0.111111111111111,0.111111111111111,0.111111111111111,0.111111111111111)}

## Equations
Q(s) = sigma(ln D + ln A^T o)
Q(s_next | u) = B(u) Q(s)
Q(pi) = sigma(ln E - gamma G(pi))

## Time
Dynamic
DiscreteTime=t
ModelTimeHorizon=1

## ActInfOntologyAnnotation
s_f0=HiddenState
s_f1=HiddenState
o_m0=Observation
o_m1=Observation
A_m0=LikelihoodMatrix
A_m1=LikelihoodMatrix
B_f0=TransitionMatrix
B_f1=TransitionMatrix
C_m0=LogPreferenceVector
C_m1=LogPreferenceVector
D_f0=Prior
D_f1=Prior
E=PolicyPrior
G=ExpectedFreeEnergy
u_c1=Action

## CardGameBinding
cards:game=baccarat
cards:deck=repeat(french52,8)
cards:focal_seat=0
cards:seat_mode=relative
cards:profile=seat-relative-forecast-v1
cards:controls=banker,player,tie
cards:A_source=declared(context_and_consequence)
cards:B_source=declared(sticky_context_and_control_forecast)
cards:C_source=declared(consequence_log_preferences)
cards:D_source=declared(initial_outlook)
cards:E_source=declared(uniform_controls)

## Footer
BaccaratPlayForecast

## Signature
Generated by scripts/generate_play_gnn.py
