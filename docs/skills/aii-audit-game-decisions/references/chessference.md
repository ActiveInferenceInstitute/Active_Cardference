# Audit a Chessference position

Use the pinned source and its locked Python 3.12–3.14 environment. Analyze the fixed public position from the repository README.

```sh
uv sync --locked
uv run --locked --no-sync gnn-chess analyze --fen "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"
uv run --locked --no-sync python -m pytest -q tests/test_efe.py
```

1. Record the FEN, player to move, agent model and selected move. Confirm that the move is in the legal set.
2. Inspect the available policy scores and whether the agent uses state information gain, parameter information gain or a future term. Reconstruct the emitted total using the profile recorded for the analyzed position.
3. For the full-board model's default formula, start with expected preference cost, subtract the weighted parameter information gain, then add the future term. When state information gain is enabled, also subtract outcome entropy minus ambiguity. Preserve the source definition of each field.
4. Report why the action is selected under this model. Rank and explain close alternatives using the emitted components. If a client only reports the selected move, use the documented `GNNChessAgent` decision history to get the remaining trace.

## Read the fixed-position receipt

The catalogue receipt `chess-decision` at `3c19fe9d064980dacaff1fcbcc83cdec0c03f479` reports 20 legal moves and 20 evaluated moves, with `a1a8` selected. The selected total and expected preference cost both equal `1.9715181794422119` in the receipt. The selected epistemic and future terms are zero. State information gain is disabled and parameter information gain is enabled for this profile. The retained normalization and decomposition checks used the recorded outcome arrays and a maximum decomposition residual of `1e-12` for acceptance.

Record the model digest and enabled terms beside the legal and evaluated counts. Keep the distinction between an enabled term of magnitude zero and a disabled term. A different FEN, model, or term configuration calls for a separate observation.

## Detect a disabled information term

A zero gain leaves no numerical trace of a sign error. Use this synthetic component test with the [pinned Chessference scorer](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/3c19fe9d064980dacaff1fcbcc83cdec0c03f479/src/gnn_chess/aif/efe.py). Minimize cost. A costs 2 with future cost 1/4. Its parameter gain is 3/4 with weight 1/2. Its state gain is outcome entropy 7/8 less ambiguity 5/8. B has a fixed total of 7/4 and zero gains.

| Terms subtracted from A | A score | Choice |
| --- | ---: | --- |
| Neither | 9/4 | B |
| Weighted parameter gain | 15/8 | B |
| State gain | 2 | B |
| Both | 13/8 | A |

Omitting either enabled term in the last row changes the decision. These synthetic values exercise the arithmetic only. The retained board and its legal actions remain a separate observation.
