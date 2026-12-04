# Manuscript (`manuscript/`) — editing rules

Source tree for the Active Cardference framework paper. The render pipeline,
locked producer, and receipt contract are documented in
[`../docs/manuscript/rendering_pipeline.md`](../docs/manuscript/rendering_pipeline.md).
The repository-level contract is [`../AGENTS.md`](../AGENTS.md).

## File inventory

| File | Role |
|---|---|
| `00_abstract.md` | Abstract; scope and reproducibility contract |
| `01_introduction.md` | Gap, program, current claims, contract for later revisions |
| `02_validation_snapshot.md` | Evidence map and scope of the classical validation records |
| `03_game_model.md`–`06_gnn_binding.md` | Game, engine, active inference, and GNN formalisms |
| `07_benchmark_methods.md`–`10_reproducibility.md` | Benchmark protocol, results, limitations, and artifact reproduction |
| `12_gnn_supplement.md` | Executable GNN methods, declaration examples, and verification commands |
| `front_*.md` | Ordered visual pages before the table of contents |
| `99_references.md` | Bibliography pointer (`references.bib`) |
| `config.yaml` | Paper metadata, render toggles, and the fail-closed producer lock |
| `hydration_bindings.json` | Token → receipt → extract → pinned SHA-256 bindings |
| `preamble.md` | Source-owned LaTeX declarations |
| `references.bib` | BibTeX; only source-checked entries |
| `AGENTS.md` | This guide |

Ordinary body order is filename order; `99_*` is the references section. Add a
new section by adding a numbered file — do not renumber existing files.

## Numbers and claims

- Every numeric value in prose is a `{{TOKEN}}` placeholder with a binding in
  `hydration_bindings.json`; `scripts/manuscript/hydrate.py` substitutes it at
  render time from the pinned receipt. Never hand-type a value, and never edit
  a binding digest without reading the new receipt first: a moved receipt fails
  the render by design.
- Every reported run is reproducible from a recorded command, artifact, and
  SHA-256 digest. "Not run" is a valid status; a planned experiment is never a
  finding.
- Do not add a figure, table, or claim without the producer that generates it
  and the receipt that binds it to the rendered artifact.

## Figures

- Regenerate the figures and their digest receipt with
  `uv run --extra plot python scripts/manuscript/build_figures.py`.
- Change figure rcParams in `FIGURE_RC` in `scripts/manuscript/figure_style.py`.
  The build runs inside `figure_rc()`, which starts from matplotlib's built-in
  defaults, so a host matplotlibrc (its `text.hinting`, for example) cannot
  change the figure bytes.
- Use labeled display math for equations and the locked Template's numbered
  fenced formalism blocks for definitions, propositions, and remarks. Cite
  their labels so inserted blocks can renumber across PDF and HTML.

- Reference figures with project-root-relative paths
  (`../output/figures/<file>`), never bare filenames.
- The figure registry (`output/figures/figure_registry.json`) must describe
  every labelled figure (`{#fig:...}`) with non-empty alternative text before a
  render; the locked renderer fails closed on mismatched paths or blank
  alternatives.
- Captions state axes, source relation, estimand, units, uncertainty
  disposition, and the no-claim boundary.

## Rendering

Run renders through [`../scripts/manuscript/render.py`](../scripts/manuscript/render.py),
which verifies the `rendering.template_renderer` lock before invoking the
Template stages and pins `SOURCE_DATE_EPOCH` to this repository's HEAD commit
time.

```bash
uv run python scripts/manuscript/render.py --template-root /path/to/template
uv run python scripts/manuscript/render.py --template-root /path/to/template --skip-hydration
```

The source-current two-pass sequence runs the driver with `--skip-hydration`
first (it refuses when `output/manuscript/` already exists, so a stale hydrated
tree is never rendered), then hydrates via
`scripts/z_generate_manuscript_variables.py`, then renders again without the
flag so the Template stage performs the hydration it records a receipt for. See
[`../docs/manuscript/rendering_pipeline.md`](../docs/manuscript/rendering_pipeline.md#source-current-two-pass-sequence).

## Publication

Repository writes use a topic branch → pull request → merge commit; never
squash, rebase a published branch, or force-push. Confirm author metadata in
`config.yaml` before any external release or DOI deposit.

The manuscript PDF deposit uses its reserved DOI in `publication.doi`.
Generate the three software sidecars from the DOI-filtered configuration in
the [rendering guide](../docs/manuscript/rendering_pipeline.md#doi-readiness-and-deposit-metadata).
