---
name: aii-audit-game-decisions
description: "Explain why a simulated chess or card agent chose a legal action. Inspect expected free energy, replay a seeded episode, or compare policies on matched deals."
---


# Audit a simulated game decision

Use this workflow to check whether the emitted score explains a legal action in a public game simulation. Use Chessference for a fixed full-board position and Cardference for a seeded episode. Use a paired benchmark only when the question concerns policy performance on a defined set of deals. The discrete-perception prerequisite helps distinguish a posterior over states from a probability over candidate policies.

## Procedure

1. Freeze the source revision, lockfile or wheel identities, model variant, seat or player, and FEN or deal identifier. For cards also record the root seed, partner policy, and game rules. Match those identities before comparing an observation to a retained run.
2. Check the acting player, selected action against the legal set, and the normalization of each reported posterior over its declared support. Preserve the objective's sign and the enabled terms. Reconstruct a score from the exposed components before interpreting a preference for a move.
3. For a replay, compare recorded and replayed terminal status, state digest, and payoffs. For a comparison, run both policies on identical deals and declared seats. Retain all pairs, including failed or missing runs, so the denominator and exclusions can be reviewed.
4. Report the earliest failed check and its expected and observed values. If the action trace is incomplete, identify which terms or legal alternatives are missing before interpreting the choice.

## First check

For the fixed Chessference FEN in the reference, the retained `chess-decision` run evaluated 20 legal moves and chose `a1a8` with expected free energy close to `1.9715181794` and zero recorded decomposition residual. The retained `card-replay` run used Kuhn deal 0 and seed 7, selected `pass` first, and replayed the recorded terminal digest with seat-indexed payoffs −1 and +1. These observations cover their declared model and fixtures.

## Return a record

Give the source revision, fixture identity, objective sign, selected action with its legal set, and the relevant score components or trace rows. Add the posterior check and either terminal replay evidence or a paired comparison with its sample size and timing boundaries. State which of those checks were observed, failed, or remain unavailable.

## Choose a reference

- [Audit a Chessference position](references/chessference.md). Inspect the legal move set and reconstruct model-specific scores.
- [Replay a Cardference deal or compare paired policies](references/cardference.md). Keep a seeded terminal replay separate from paired performance evaluation.

## Inputs

- Pinned public Chessference or Cardference source checkout
- Offline FEN position or seeded Kuhn deal
- The source project's locked Python environment

## Expected outputs

- Legal action trace, policy probabilities, and model-specific score terms
- A replay-verified terminal state or a matched-deal comparison with scope

## Skill prerequisites

- aii-discrete-perception

## Sources

- <https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/3c19fe9d064980dacaff1fcbcc83cdec0c03f479/README.md>
- <https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/3c19fe9d064980dacaff1fcbcc83cdec0c03f479/src/gnn_chess/aif/efe.py>
- <https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/3c19fe9d064980dacaff1fcbcc83cdec0c03f479/tests/test_efe.py>
- <https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/193612180aa939c694251c421fde23404876d015/README.md>
- <https://github.com/ActiveInferenceInstitute/Active_Cardference/blob/193612180aa939c694251c421fde23404876d015/docs/benchmarks/reproduction.md>
