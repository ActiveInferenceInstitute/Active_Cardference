# Learning study at `cee4b482`

This run measures source commit `cee4b482025d59cb822d1c43edfb663799c1c5d2`
using the [learning study protocol](../../../docs/benchmarks/learning.md).
It covers 15 game and seat configurations, 11,520 training episodes, and
50,816 distinct held-out episodes over 480 deal blocks. The source map for
each of the ten games includes the shared game decoder.

- [Manuscript evidence receipt](gnn_learning_study.json)
- [Packaged copy used by the manuscript and dashboard](../../../src/gnn_cards/validation/golden/gnn_learning_study.json)
- [Verification record](verification.json)
- [Complete run archive](learning-study-cee4b482.tar.gz)
- [Preserved original learning-study receipt](../learning-study-original/gnn_learning_study.json)

The archive contains the 15 summary and raw shard pairs, the standalone
merge receipt, the merged raw blocks, and logs of the commands and
environment. Its SHA-256 is
`c322376c9b3eea2e22404b8296b30120b4aa4904ca1e3eb9db266c1d5d968535`.
The merge and manuscript builder produced byte-identical raw evidence.
All nine manuscript acceptance checks passed. The payoff estimates,
intervals, and model inventories matched the original receipt, whose bytes
are preserved in the linked archive.

## Verify the archive

From a repository root containing the archive and the measured commit,
create a detached worktree at that commit. Use Python 3.12.14, the recorded
interpreter. The builder verifies source-file digests against that checkout.
Compare its regenerated receipt and raw blocks with the archived evidence.

```sh
evidence="$PWD/output/benchmarks/learning-study-cee4b482"
source_commit=cee4b482025d59cb822d1c43edfb663799c1c5d2
scratch=$(mktemp -d)
git worktree add --detach "$scratch/source" "$source_commit"
tar -xzf "$evidence/learning-study-cee4b482.tar.gz" -C "$scratch"
runs_dir="$scratch/learning-study-cee4b482"
(
  cd "$scratch/source"
  uv run --locked --python 3.12.14 python scripts/manuscript/build_gnn_learning_evidence.py \
    --runs-dir "$runs_dir" --out "$scratch/receipt.json" --raw-out "$scratch/blocks.json"
)
cmp "$evidence/gnn_learning_study.json" "$scratch/receipt.json"
cmp "$runs_dir/all-blocks.json" "$scratch/blocks.json"
```
