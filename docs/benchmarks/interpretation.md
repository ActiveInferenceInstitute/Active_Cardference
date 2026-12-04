# Interpret payoff, ratings, and compute cost together

| Measurement | Read it as | Dependence to preserve |
|---|---|---|
| Focal payoff difference | Expected candidate-minus-reference change under the specified fixed peers, in native units | All candidate and seat results from the same initial deal |
| Head-to-head expected-score rating | Compressed pairwise win and tie credit on a within-game scale | All policy pairs and both seatings from the same game deal |
| Decision latency | Time for the stated policy-call boundary on a common visible workload | Policy measurements on the same context and its shared trajectory |
| Trainable scalar count | Size of the fitted network's weight and bias vectors | Policy architecture and checkpoint |
| Fixed GNN tensor cells | Storage for the executable A, B, C, D, and E arrays | Factor structure and action dimensions of the play profile |

Use the payoff interval to judge the precision of a contrast under the
sampled deals. It is marginal. The adjusted test probability belongs to a
declared family of within-configuration contrasts. A common peer roster
makes the substitution interpretable while leaving other possible rosters
unmeasured. Native payoff units differ across games.

The manuscript's opening focal matrix shows the sign of each observed
contrast and marks the within-configuration Holm decisions. A zero symbol
denotes a zero sample estimate. Use the native-unit payoff panels for
magnitude and uncertainty. A sign comparison does not create a shared
payoff scale across games.

Read a rating next to its underlying pair results. The model summarizes a
roster through strength differences. A cycle among policy matchups can
leave important departures from its fitted scores. Win and tie credit
discards payoff magnitude, so expected-score rankings and mean returns can
differ. Multiplayer, cooperative, solitaire, house-bank, and automatic
configurations keep the outcome summaries appropriate to their rules.

The opening direct-matchup matrix uses the first-named policy's observed win
and half-draw credit against the second policy, with a separate column for
each game. The dashboard's pair table keeps that direction and reports the
fitted score and signed observed-minus-fitted
gap in percentage points. The gap describes how the rating fit represents
the same deals. Its size alone does not identify a strategic cycle or
predict performance against a new opponent.

A fixed GNN tensor cell and a learned network weight have different roles.
The counts measure neither total process memory nor the work of producing
the state and legal action features. Decision latency also depends on
the number of enabled actions, the GNN factor dependencies, the runtime,
and the machine. Use the reported wall and thread CPU times to describe
the measured policy path. Training, browser response time, and parallel
table throughput require separate measurement boundaries.
