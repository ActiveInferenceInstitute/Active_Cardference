# Experimental protocol and estimands

## Shared decision interface and frozen policies

The study runs the GNN play profile, deterministic rule-informed play,
rule-scored stochastic play, uniform random play, and the frozen neural
RL baseline through the same engine. Each receives the acting seat's
projection and enabled action list. Each game has its own declaration,
deck, and supported seat counts. Training uses a separate seed namespace.
The checkpoint identifies one trained instance. The recorded GNN play
profiles use fixed arrays from their shipped declarations. The NumPy renderer
updates beliefs, scores policies by expected free energy, and ranks legal
moves. The historical receipts identify the source and environment used for
their results, including the document reader at that revision.

## Focal payoff on every declared table size

Fix a clockwise peer lineup and one candidate. Within an eager deal block,
put the candidate in each seat in turn. Replay the same initial deck for
each candidate and seat. The other policies retain their roles relative to
the candidate and get their own seat-addressed random streams. Policy
choices can change later cards seen on a trajectory.

For each block, subtract the reference candidate's payoff from the focal
candidate's payoff in the same seat and average across seats. Estimate the
mean and its percentile interval by resampling complete deal blocks. The
receipt also keeps absolute payoffs, seat means, standardized effects where
defined, and within-configuration Holm-adjusted tests. Native outcomes are
team score in Hanabi, completion in Klondike, and the declared settlement
units elsewhere.

| Game | Seats | Native outcome | Head-to-head rating |
|---|---:|---|---|
| Kuhn, Leduc, Five-card Draw, Texas Hold'em | 2 each | Net chips | Yes |
| UNO | 2–4 | Round payoff | At two seats |
| Hearts | 4 | Negative penalty points | Focal payoff only |
| Blackjack | 2 | Stake units | Focal payoff only |
| Baccarat | 2 | Wager units | Focal payoff only |
| Hanabi | 2–5 | Shared firework points | Focal team score only |
| Klondike | 1 | Completion indicator | Matched solo layouts |
| War | 2 | Terminal outcome and battle count | Automatic rules benchmark |

## Head-to-head expected score in opposed two-seat games

The head-to-head round robin covers Kuhn, Leduc, Five-card Draw, Texas
Hold'em, and two-seat UNO. Every unordered policy pair plays each game
deal twice with seats swapped. The runner checks that each seating
settles with finite zero-sum payoffs. Higher payoff earns a win, equal payoff
earns half credit, and lower payoff earns a loss. Fit a ridge-regularized
Bradley–Terry model to these scores and express the centered strengths on
an Elo scale. Resample game deals jointly across all pairs and both seat
assignments before refitting. The rating receipt retains pair scores,
native payoff outcomes, and the model settings.
[Bradley and Terry's original paired-comparison model](https://doi.org/10.1093/biomet/39.3-4.324)

## Decision cost on the same observations and actions

An eager deal and a seeded stochastic rule policy produce a shared
decision trajectory. Each candidate receives the same projected
observation and legal candidates for every acting seat. The GNN path times
the production recommendation, then separately commits the observed
driver action to keep the belief history aligned with the fixture. Other
policies time their action selection. Policy order rotates across decisions,
and warmup deals are excluded.

Read median and upper quantiles of wall and thread CPU time as
descriptive statistics for the measured workload. Setup, reset and GNN
replay commit times have their own fields. Compare policies within a
configuration before considering differences across game phases or legal
action counts. Repeated processes and machines introduce additional
variation. The receipt also isolates multi-action contexts and reports the
no-op timing wrapper overhead without subtracting it from the latencies.
[Kalibera and Jones on repeatable benchmarking](https://doi.org/10.1145/2464157.2464160)
