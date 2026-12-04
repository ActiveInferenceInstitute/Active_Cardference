# Held-out likelihood and transition learning

The learner applies expected categorical counts to the existing
Generalized Notation Notation play profiles. A-only fits the supported
context likelihoods. B-only fits the supported transitions from
consecutive focal decisions and the last committed action at settlement.
Joint learning does both. The policy keeps the same observation
encoder, legal action map, decision score, and preference arrays as
fixed GNN.

A prior strength of 8 initializes each eligible concentration column.
Structural zeros and deterministic columns stay fixed. The transition
update uses filtered factor marginals. The final transition uses the
seat's payoff category as a proxy for the last action's consequence.
Poker, Baccarat, Blackjack and UNO use payoff sign. Hearts uses payoff
at most −7, strictly between −7 and 0, or at least 0. Hanabi uses team score
0–7, 8–16, or 17–25. Klondike records incomplete or solved and has an
unused middle category. These labels contain settlement information
available to the focal seat. The agent learns from its seat observations.

## Design and interpretation

The campaign covers all ten decision games and all 15 supported seat
configurations. War resolves automatically. Four learners train for up
to 64 real-engine episodes per configuration and per training seed.
The three independent seeds share a protocol, and each policy produces
its own action and observation sequence. The 0, 16, 32, and 64
checkpoints lie along one training run per learner and seed. The fixed
GNN uses the declared arrays and provides a reference at all budgets.
Neural RL starts with seeded weights and learns by episodic REINFORCE.

Each checkpoint is evaluated on 32 held-out deals per configuration,
with the focal policy rotated through all seats. The other seats use
stochastic rules at temperature 0.22. Klondike uses matched solo
layouts. The training and held-out seed domains are separate.
Identical frozen policy states can reuse matched engine outcomes.
The receipt distinguishes distinct engine episodes from logical replay
comparisons and binds the separately retained ordered payoff blocks.

Payoff differences are paired on complete deal blocks and expressed in
native game units. The dashboard includes paired differences from
fixed GNN and from neural RL at the matching checkpoint. Pointwise 95% intervals jointly resample the training
replicates and held-out deals. Per-seed intervals resample held-out deals
conditional on that trained policy. Each interval applies to the tested
configuration and peer policy.

Read the crossed intervals as descriptive. Three training runs admit
only ten distinct resampled sets of runs, and a percentile bootstrap over
so few units understates run-to-run variance. An interval that excludes
zero is therefore weak evidence about the training procedure; the
per-seed intervals, which condition on one trained policy, do not share
that limitation but answer a narrower question.

Training cycles the focal seat by episode index, so a checkpoint whose
budget is not a multiple of the seat count has seen one seat once more
than the others. Evaluation always replays every focal seat.

## Reproduce and inspect

The study measured at `cee4b482` supplies the packaged receipt used by the
manuscript and dashboard. It describes the NumPy campaign at that revision.
Verify its recorded shards in a detached worktree at `cee4b482`, where the
builder can check the source hashes. The archive includes all 15 shard pairs
and the verification commands.
[Archived learning study](../../output/benchmarks/learning-study-cee4b482/README.md)

Collect new evidence for your checkout one game and seat configuration at a
time.

```sh
uv run python -m gnn_cards.bench.learning_study \
  --game holdem --players 2 --deals 32 --workers 4 \
  --training-seeds 202611091801,202611091802,202611091803 \
  --checkpoints 0,16,32,64 --root-seed 202611091900 --resamples 1000 \
  --out runs/holdem-2/summary.json --raw-out runs/holdem-2/blocks.json
```

Repeat for every decision configuration, with each shard in
`runs/<game>-<seats>/`. Then verify and combine the ordered payoffs,
intervals, and model inventories:

```sh
uv run python scripts/manuscript/build_gnn_learning_evidence.py \
  --runs-dir runs --out runs/gnn_learning_study.json --raw-out runs/all-blocks.json
```

The packaged learning receipt binds the normalized arrays and neural weights
to the ordered raw evidence.
[Packaged learning-study receipt](../../src/gnn_cards/validation/golden/gnn_learning_study.json).

Each shard records SHA-256 digests for the `aif`, `core`, `decks`, `engine`,
`eval`, `gnn` and `agents/rules`
packages, the shared Python modules under `games` including `decode.py`,
the focal game's directory, and the harness, agent and protocol modules.
The builder refuses shards whose recorded sources differ from the current
tree, recomputes each held-out deal from its seed address, and requires
equal payoffs wherever two rows name the same frozen policy. The builder
writes the receipt after every acceptance check passes. In the
dashboard, open **Methods & results → GNN likelihood
and transition learning** to inspect curves, seed-specific outcomes, and checkpoint
movement. In **GNN models**, fixed cells include deterministic entries
and the disabled tensor families. Learnable cells count supported
entries of eligible columns, and each normalized column with
`k` supported outcomes contributes `k−1` independent coordinates.
Neural RL reports its fitted weights and biases in the same inventory
without probability column constraints. These counts cover deployed
parameters. Training concentration arrays and workspaces are separate. All study checkpoints have
zero runtime-learnable cells during evaluation.
