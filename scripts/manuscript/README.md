# `scripts/manuscript/` — render driver

Thin driver that renders the manuscript through the locked Template producer.
It verifies the `rendering.template_renderer` lock in
`docs/manuscript/config.yaml`, checks that the project mount resolves to this
repository, pins `SOURCE_DATE_EPOCH` to this repository's HEAD commit time, and
runs the Template stages.

```bash
uv run python scripts/manuscript/render.py --template-root /path/to/template
uv run python scripts/manuscript/render.py --template-root /path/to/template --check-only
uv run python scripts/manuscript/render.py --template-root /path/to/template --stages render,validate
uv run python scripts/manuscript/render.py --template-root /path/to/template --skip-hydration
uv run python scripts/manuscript/render.py --require-current
uv run python scripts/manuscript/hydrate.py --check
```

A completed render writes `output/reports/render_binding.json`, which names the
source commit and tree the render was minted against plus the digest of every
rendered surface (including the hydration receipt and the variables file).
`--require-current` is the release gate: it exits `2` when the binding no longer
describes this tree, and it needs no Template checkout. `--skip-hydration` is
the source-current pass and refuses to run when an injected
`output/manuscript/` already exists, so it can never consume a stale hydrated
tree.

`hydrate.py` is the analysis producer for hydrated values: it reads the
receipts pinned in `docs/manuscript/hydration_bindings.json`, refuses when a source
receipt moved, and writes `output/data/manuscript_variables.json` plus
`output/reports/hydration_receipt.json`. The Template-required entry point is
[`../z_generate_manuscript_variables.py`](../z_generate_manuscript_variables.py),
which stage 03 runs before rendering; it injects the resolved tree with the
Template's own writer, imported at the leaf
(`hydrate.import_template_injector`) so that the project environment needs no
publication-only dependencies.

The full sequence and the receipt contract are documented in
[`../../docs/manuscript/rendering_pipeline.md`](../../docs/manuscript/guides/rendering_pipeline.md).
