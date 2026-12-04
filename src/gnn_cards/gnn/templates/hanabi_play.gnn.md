# GNN model for Hanabi play

## GNNSection
HanabiPlayForecast

## GNNVersionAndFlags
GNN v1.1

## ModelName
Hanabi seat-relative play forecast

## ModelAnnotation
Own-card cues use clue-compatible remaining multiplicities after subtracting
visible partners, discards, and fireworks. Clue candidates use visible partner
cards. This single-slot approximation does not condition on joint hidden hands
or partner intent.

The latent outlook states are adverse, balanced, favorable. The context sensor reports
depleted, available, ample. The one-step consequence states are
costs a resource, maintains resources, advances team progress. Consequence is a forecast modality and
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
B_f1={((0.714426141133265,0.462555616713219,0.202465264969420,0.828469193631467,0.639760675857236,0.368915765726827,0.690821905780345,0.431200110871107,0.179688456069457),(0.539664367701303,0.266390175772768,0.085170935958313,0.554653614872225,0.280244538038544,0.091683625886463,0.569443887367407,0.294406675125123,0.098587788497365),(0.338484450318203,0.121752364099980,0.030029641084481,0.202465264969420,0.058037779108820,0.012423373436500,0.431200110871107,0.179688456069457,0.049460042952762)),((0.250004675734344,0.398125308845280,0.428618969303753,0.159107432932033,0.302201545033944,0.428618969303753,0.267169170866280,0.410170233308567,0.420407530570346),(0.361747843801332,0.439203149102109,0.345385176674280,0.353662759241312,0.439510923922912,0.353662759241312,0.345385176674280,0.439203149102109,0.361747843801332),(0.434622637362151,0.384517453038522,0.233267282202135,0.428618969303753,0.302201545033944,0.159107432932033,0.410170233308567,0.420407530570346,0.284622895531322)),((0.035569183132391,0.139319074441501,0.368915765726827,0.012423373436500,0.058037779108820,0.202465264969420,0.042008923353375,0.158629655820327,0.399904013360197),(0.098587788497365,0.294406675125123,0.569443887367407,0.091683625886463,0.280244538038544,0.554653614872225,0.085170935958313,0.266390175772768,0.539664367701303),(0.226892912319646,0.493730182861498,0.736703076713384,0.368915765726827,0.639760675857236,0.828469193631467,0.158629655820327,0.399904013360197,0.665917061515917))}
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
cards:game=hanabi
cards:deck=hanabi50
cards:focal_seat=0
cards:seat_mode=relative
cards:profile=seat-relative-forecast-v1
cards:controls=clue,play,discard
cards:A_source=declared(context_and_consequence)
cards:B_source=declared(sticky_context_and_control_forecast)
cards:C_source=declared(consequence_log_preferences)
cards:D_source=declared(initial_outlook)
cards:E_source=declared(uniform_controls)

## Footer
HanabiPlayForecast

## Signature
Generated by scripts/generate_play_gnn.py
