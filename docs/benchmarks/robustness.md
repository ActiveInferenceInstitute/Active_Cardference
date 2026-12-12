# Repeat the independent-checkpoint and opponent study

The robustness experiment evaluates separately trained neural checkpoints,
fixed GNN active inference, deterministic rules, stochastic rules, and uniform
random play on the real engine. It keeps the trained architecture and training
opponent fixed while varying the training seed. Evaluation crosses each
checkpoint with held-out deals and the declared peer conditions. A separate
head-to-head experiment fits one Elo-scale rating pool per neural checkpoint
and game. The [packaged receipt](../../src/gnn_cards/validation/golden/strategy_robustness.json)
binds the summarized results and model counts to the ordered run records.

## Train independent checkpoints

Run from the repository root with the locked environment. Use a fresh output
directory, and retain the training checkpoints with the evaluation evidence.

```sh
work=$(mktemp -d)
mkdir "$work/checkpoints" "$work/runs"
for training_seed in 202611091601 202611091602 202611091603 202611091604; do
  uv run --locked python -B -m gnn_cards.bench.train_neural \
    --seed "$training_seed" --episodes 96 \
    --out "$work/checkpoints/seed-$training_seed.json"
done
```

Each seed initializes the weights and episode streams independently. The
trainer rotates focal seats and supported seat counts within each game.
Checkpoint records contain the resulting weights, the training budget, and
the identities needed to check compatibility with the evaluation code.

## Run the matched held-out shards

Use the same evaluation root for every shard and keep it separate from all
training roots. Run each game and seat count into its own output directory.
Worker count controls scheduling. Keep the dependency lock and runtime
versions when checking exact digest reproduction.

```sh
for config in baccarat:2 blackjack:2 draw5:2 hanabi:2 hanabi:3 hanabi:4 hanabi:5 \
    hearts:4 holdem:2 klondike:1 kuhn:2 leduc:2 uno:2 uno:3 uno:4; do
  game=${config%:*}
  seats=${config#*:}
  run="$work/runs/$game-$seats"
  mkdir "$run"
  uv run --locked python -B -m gnn_cards.bench.robustness \
    --game "$game" --players "$seats" --checkpoints "$work/checkpoints" \
    --deals 128 --root-seed 202611091700 --resamples 1000 --rating-resamples 500 \
    --workers 8 --out "$run/summary.json" --raw-out "$run/blocks.json"
done
```

Every nonfocal seat in a roster uses the same named peer policy. The
multiplayer conditions use deterministic rules, stochastic rules, or GNN.
Hanabi measures changes in shared team score under those partner policies.
Klondike evaluates solo play on matched layouts. War remains an automatic
control outside the decision-policy study. The rating shards cover eligible
two-seat games and use a separate deal stream.

The raw focal section retains outcomes for every roster, candidate checkpoint
or policy, and focal seat within each held-out deal. The raw rating section
retains the ordered win, tie, and loss scores and payoffs for each seat-swapped
pair. The assembler checks the receipt's ordered-block digest against the
canonicalized raw payload. Identical
ordered lineups on the same deal reuse the same outcome. Report distinct
engine episodes separately from logical focal appearances and rating legs.

## Assemble and interpret the evidence

Build a fresh compact receipt from the raw shards and checkpoints, then
compare it with the packaged evidence. Keep its source digests, block
digests, and sampling budgets alongside the tables or figures it supports.

```sh
uv run --locked python -B scripts/manuscript/build_robustness_evidence.py \
  --runs-dir "$work/runs" --checkpoints "$work/checkpoints" \
  --out "$work/strategy_robustness.json"
```

- **Payoff across rosters** uses paired, native-unit contrasts against the
  deterministic rule policy. Every held-out deal includes all candidate
  policies, seats, and declared rosters for that configuration.
- **Checkpoint sensitivity** uses the direction and deal-level interval of
  each frozen neural policy against the deterministic rules and GNN.
  The pooled interval independently resamples training runs and shared deal
  blocks. A positive and negative point estimate in one condition indicates
  an observed reversal. Each interval applies to its own contrast.
- **Rating and parameter counts** keep each game's rating pool separate.
  Each seed-specific fit pairs one trained neural policy with the same fixed
  baselines. Rating ranges summarize the observed fits and conditional rating
  intervals resample duplicate deals. The horizontal coordinate is the count
  of scalar weights and biases trained for that policy configuration. GNN
  fixed tensor cells and the runtime's trainable count are separate fields.

For the figure and hydration steps, see the
[manuscript pipeline](../manuscript/guides/rendering_pipeline.md).
