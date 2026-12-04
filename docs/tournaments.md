# Comparing card-game strategies on matched deals

For the full all-configuration study, including opposed head-to-head ratings
and matched policy decision costs, see the [benchmark study guides](benchmarks/README.md).

## Choose a decision game and its peer roster

Every registered decision game supports the shipped GNN, deterministic
rule-informed play, rule-scored stochastic play, uniform random play, and a
trained neural policy. Blackjack and Baccarat also expose their dedicated
rule baselines. War has an automatic rules kernel and appears as a separate
throughput and stopping-behavior record.

Use the existing comparison command for a table with distinct named
strategies. An explicit player count selects one of the game declaration's
supported configurations.

```sh
uv run --locked python -m gnn_cards.bench.compare \
  --game leduc --agents gnn,rule-informed --reference gnn \
  --deals 64 --root-seed 71 --out /tmp/leduc-comparison.json
```

Use a focal-substitution tournament to compare more candidates than there
are seats. The fixed peers are assigned in clockwise order from the focal
seat. One peer name repeats across every nonfocal seat. Pass a full list
to customize the lineup at a fixed table size.

```sh
uv run --locked python -m gnn_cards.bench.tournament \
  --games all --all-seat-counts --deals 64 --root-seed 71 \
  --policies gnn,rule-informed,rule-stochastic,random,neural-rl \
  --reference rule-informed --opponents rule-stochastic --workers 4 \
  --out /tmp/cardference-tournament.json
```

## Interpret the contrasts in each game's outcome units

The tournament replays each sampled deal with every candidate in every
seat. Each candidate changes one seat at a time. The other seats keep
their assigned policies and receive the same seat-addressed random
streams. Outcomes that depend on policy choices may diverge after the
initial deal. Seats on the same deal are repeated measurements.

Compute each paired contrast as candidate payoff minus reference payoff
at each seat. Average these contrasts across seats within a deal, then
resample whole deals for the percentile interval. The report includes the
absolute mean payoff, paired interval, within-game Holm correction,
standardized paired effect when defined, and separate seat means.
Performance claims require a sufficiently large prespecified deal sample.
Payoff units differ across games.

Hanabi estimates the effect of swapping one partner under fixed teammate
policies. Klondike compares completion indicators across matched solo
layouts. Hearts reports negative penalty points and its pass direction
is determined by each sampled deal key. Blackjack and Baccarat retain
their native stake and wager units. War reports its rule-kernel timing
separately from policy decisions, with cycle detection disabled and the
declared engine battle cap.

The receipt records the source identity of the GNN document and neural
checkpoint, its experiment seed and configuration, and a digest of the
ordered payoff blocks. Focal decision latency and declared budget
violations are reported separately. Supply `--budget-ms` for a shared
focal decision budget. Add `--strict-budgets` to stop on a violation.
Timing depends on the runtime and other work on the machine.

## Reproduce a frozen neural checkpoint

The neural baseline scores legal actions with a small tanh network and
samples from the resulting softmax. Its inputs are the action family,
the rule-informed candidate score, and four game-specific quantities from
the acting seat's projection. The trainer updates weights with an
episodic policy gradient and a running baseline. In Hanabi and Klondike
the training target also rewards observed progress. Tournament and table
sessions use frozen weights and the raw game settlement. The evaluation
seed domain is separate from the training domain.
[Williams's original REINFORCE paper](https://doi.org/10.1007/BF00992696)

```sh
uv run --locked python -m gnn_cards.bench.train_neural \
  --episodes 48 --seed 202611080910 --out /tmp/decision_policies.json
```

Training cycles through every supported seat count and focal seat with
fixed rule-scored stochastic peers. The checkpoint records the source
digests, training seed, episode count, and nonzero update count. Running
the command regenerates the weights under the recorded numerical runtime.
