# Read and reproduce the Cardference paper

## Read Preprint v1

- [Zenodo article and version DOI](https://doi.org/10.5281/zenodo.24837982)
- [GitHub release and complete offline archive](https://github.com/ActiveInferenceInstitute/Active_Cardference/releases/tag/paper-v1)

- [Manuscript PDF](https://github.com/ActiveInferenceInstitute/Active_Cardference/releases/download/manuscript-pdfs-v1/active_cardference_combined.pdf)
- [HTML reader](../../output/web/index.html)
- [Figure catalogue](guides/figure_catalogue.md)

The combined PDF is a release asset, not tracked source: clone, then restore it
at the bound path with `scripts/fetch_release_assets.sh`, which verifies the
SHA-256 recorded in
[`output/pdf/release-manifest.tsv`](../../output/pdf/release-manifest.tsv). Keep
the restored file untracked but not Git-ignored so the locked renderer can admit
it to the stable inventory; `./run.sh manuscript` refuses a tracked copy. The
`manuscript-pdfs-v1` release carries the re-bound render of the post-Preprint-v1
source tree; `output/reports/render_binding.json` names the source commit and
artifact digests it describes. The Zenodo DOI above remains the published
Preprint v1 edition, and its PDF is not byte-identical to this release asset.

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
