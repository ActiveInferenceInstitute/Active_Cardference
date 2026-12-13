# Read and reproduce the Cardference paper

## Read the illustrated source edition

The [cover](../../output/figures/graphical_abstract.png) connects an audited Kuhn decision to an independently measured payoff contrast. The four opening pages separate the underlying questions.

Read the policy score as an ordering of legal moves under common
preferences. The [score derivation](05_active_inference.md) shows why
the normalizing constant cancels in the difference. A score in nats
and an observed payoff in chips answer separate questions.

| PDF page | Question | Supporting analysis |
| --- | --- | --- |
| 2 | [What can a seat observe?](front_engine.md) | [Engine and replay](04_engine.md) |
| 3 | [How does the agent choose?](front_inference.md) | [Beliefs and policy scores](05_active_inference.md) |
| 4 | [What changes against fixed peers?](front_focal.md) | [Matched deal design](07_benchmark_methods.md) |
| 5 | [What changes against a particular opponent?](front_matchup.md) | [Observed and fitted scores](08_results.md) |

The [figure catalogue](guides/figure_catalogue.md) identifies the source of each plate. The [rendering guide](guides/rendering_pipeline.md) builds the source edition locally. The earlier deposits below retain their original pagination.

## Read Preprint v1

- [Zenodo article and version DOI](https://doi.org/10.5281/zenodo.24837982)
- [GitHub release and complete offline archive](https://github.com/ActiveInferenceInstitute/Active_Cardference/releases/tag/paper-v1)

- [Archived combined PDF](https://github.com/ActiveInferenceInstitute/Active_Cardference/releases/download/manuscript-pdfs-v1/active_cardference_combined.pdf)
- [HTML reader](../../output/web/index.html)
- [Figure catalogue](guides/figure_catalogue.md)

The Zenodo DOI identifies the published Preprint v1. The archived combined
PDF above is a separate render from the source revision
[`a919798`](https://github.com/ActiveInferenceInstitute/Active_Cardference/tree/a91979884f614f54d819b328e9fe4a98c78355bc).
Use `scripts/fetch_release_assets.sh` from the
[checkout carrying the archive manifest](https://github.com/ActiveInferenceInstitute/Active_Cardference/tree/cf070c5ae94852e124fb35412af70e681875588b)
to restore the archived bytes and verify their
[SHA-256](../../output/pdf/release-manifest.tsv).

To verify this checkout, run the [locked two-pass render](guides/rendering_pipeline.md#source-current-two-pass-sequence).
It generates the current PDF and web reader together and records their source
and digests in the [render binding](../../output/reports/render_binding.json).
The current PDF stays untracked and visible to the renderer's artifact
inventory.

For offline reading, keep the complete `output/` directory together and open
`output/web/index.html`. The combined reader supplies the numbered sections and
bibliography. Individual chapter pages link to that edition for references
outside the current chapter. See the [bundled asset
notices](../licensing.md#offline-reader-assets) when sharing a copy.

## Follow a result to its evidence

See the [paper source index](../documentation-index.md#manuscript-and-publication)
for the editable sections, frontispieces, and preamble.

- [Reproducibility section](10_reproducibility.md) maps claims
  to the underlying artifacts and recorded commands.
- [Benchmark study](../benchmarks/README.md) covers the protocol, reported
  comparisons, and how to reproduce the receipts.
- [Render binding](../../output/reports/render_binding.json) identifies the
  reviewed source tree and records artifact digests.
- [Artifact manifest](../../output/reports/artifact_manifest.json) inventories
  the files carried by the rendered delivery.

## Build or prepare a release

Use the [rendering pipeline](guides/rendering_pipeline.md) for the locked Template,
hydration, two-pass render, and release binding check. The [manuscript editing
guide](AGENTS.md) owns source conventions. The [publication
guide](../publication.md) covers article metadata, software citation, and the
final review before publication.
