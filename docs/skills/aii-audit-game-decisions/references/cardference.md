# Replay a Cardference deal or compare paired policies

Use the pinned checkout, committed lock, and README's public Kuhn example. Build the seat-zero `build_game_gnn_agent("kuhn", seat=0, players=2)`, pair it with `RandomAgent()`, initialize `Orchestrator` with `SeedTree(7)`, and play deal 0. Feed the returned episode to `engine.replay(result)`. Check that the last state is terminal, the replayed state equals the recorded final state, and the two Kuhn payoffs sum to zero. For each decision inspect the action and legal set, the finite posterior, the policy posterior normalization and the declared sign of `neg_efe`.

To compare policies, use identical deals and declared seats with explicit budgets. Write new artifacts to a fresh directory.

```sh
CARD_RUN="$(mktemp -d)"
uv run --locked python -m gnn_cards.bench.compare --game kuhn \
  --agents random,first-legal --reference random --deals 20 --root-seed 7 \
  --out "$CARD_RUN/kuhn.json" --report "$CARD_RUN/kuhn.md"
```

Retain the input, model and environment pins, numeric observations, and route outcome. Preserve per-deal pairs when recomputing intervals. Compare timings only after checking matching hardware, workload, warmup, legal actions, and timing scope.

## Inspect the retained episode

The catalogue receipt `card-replay` binds source `193612180aa939c694251c421fde23404876d015`, the seeded episode, the fixture digest, and the wheel identity. It records two legal GNN decisions, the first action `pass`, terminal digest `996ef500e64f01dd037a262d8302d55a68fdc53c7b18518dfdbf5387f8dec539`, and payoffs `{0: -1.0, 1: 1.0}`. Pair each recorded posterior with the policy ordering from the actual trace before comparing component values.

A digest match and identical seat-indexed payoffs pass the terminal replay check. If the digest differs, use the earliest action or state difference to narrow the investigation. If one policy has missing episodes in a performance comparison, expose the unmatched deals and report how they affect the paired denominator.

## Compare matching deals without hiding a failed replay

Prepare the expected deal-and-seat keys before running two policies. Compare the legal action and terminal digest for each finished trajectory. If one policy fails before the terminal state for a key, keep that key in the planned cohort and mark its paired result incomplete. An exact zero-sum payoff checks replay integrity for a completed deal, even when the policy comparison remains incomplete.

## Check the seat mapping through a replay

Write the acting seat, pre-action state key, legal actions, and selected action before comparing the replay. For the terminal result, compare `(seat, payoff)` pairs rather than a sorted list of payoffs. Reversing the seat mapping preserves the multiset {−1, +1} and changes both payoffs assigned to the participants. If the replay has a different terminal digest, record the earliest move where the reconstructed state differs.
