# Manuscript pipeline

The manuscript source lives in [`../../manuscript/`](../../manuscript/); this
directory documents how it becomes a rendered PDF, HTML reader, and receipt.

| Page | Contents |
|---|---|
| This page | Renderer lock, hydration bindings, source-current two-pass sequence, pipeline constraints, receipts |
| [`../../manuscript/AGENTS.md`](../../manuscript/AGENTS.md) | Manuscript editing rules (file order, tokens, figures) |

## Current status

The driver verifies the Template lock and hydrates manuscript variables from
digest-pinned receipts. The figure builder redraws the [catalogued
figures](figure_catalogue.md) and records their input digests. See the
[manuscript guide](README.md) for the rendered editions and evidence.

## Locked producer

`manuscript/config.yaml` carries the fail-closed renderer lock:

```yaml
rendering:
  template_renderer:
    schema_version: "template-renderer-lock-v1"
    repository: "docxology/template"
    git_commit: "7558ee58c624f7554d45b85dce1c9cc42f754610"
    git_tree_state: "clean"
```

Rendering requires a `docxology/template` checkout at exactly that 40-hex
commit with a clean worktree. The Template preflight and the render receipt
enforce the lock at the render boundary; the lock is not advisory and is not
bumped without a fresh source-current run and updated receipt.

Hydration uses the mounted Cardference project's `.venv`. The locked Template
requires Python 3.14 or newer in that environment. To resolve the manuscript's
PDF and HTML cross-references, use the converter pair pinned by the Template
acceptance setup. This lock specifies Pandoc 3.11 and pandoc-crossref release
`v0.3.25a`. [Template toolchain pins](https://github.com/docxology/template/blob/7558ee58c624f7554d45b85dce1c9cc42f754610/.github/actions/setup-acceptance-documents/action.yml).

The manuscript selects the Template's local HTML asset mode. Prepare the
Template's lockfile dependencies before rendering with `npm ci --ignore-scripts --no-audit --no-fund`
in the Template checkout. An existing installation of the two verified
MathJax packages from the same lock also works. The local asset manifest
records their identities and file digests. [Template browser verification guide](https://github.com/docxology/template/blob/7558ee58c624f7554d45b85dce1c9cc42f754610/docs/guides/native-browser-observers.md).

## Mount the Cardference source

Mount the repository at the project path the renderer expects. The project
directory name determines the combined-PDF filename
(`<project>_combined.pdf`), so the mount must be a real directory named
`active_cardference`:

```bash
TEMPLATE_REPO=/path/to/template
CARD_REPO=/path/to/Cardference-worktree
CARD_REF=$(git -C "$CARD_REPO" rev-parse HEAD)
CARD_MOUNT="$TEMPLATE_REPO/projects/working/active_cardference"
git -C "$CARD_REPO" worktree add --detach "$CARD_MOUNT" "$CARD_REF"
cd "$CARD_MOUNT"
```

Then render through the driver, which verifies the lock, checks that the mount
resolves to this repository, pins `SOURCE_DATE_EPOCH` to this repository's HEAD
commit time, and runs the Template stages:

```bash
uv sync --locked --extra dev --python 3.14
uv run --locked --no-sync python scripts/manuscript/render.py --template-root "$TEMPLATE_REPO"
```

The driver runs render, validation, and copy. The default render hydrates
the manuscript and binds the hydration receipt. The PDF cover and HTML title
block use the edition and date from `publication.edition_label` and
`publication.manuscript_date`. An undated edition uses the current date in
`America/Los_Angeles`. Replay a date with `--manuscript-date YYYY-MM-DD`,
using `manuscript_date` from the render binding. `SOURCE_DATE_EPOCH` governs
build metadata and can be replayed independently with `--source-date-epoch`.
[Locked Template stages](https://github.com/docxology/template/tree/7558ee58c624f7554d45b85dce1c9cc42f754610/scripts/pipeline).

## Source-current two-pass sequence

Use this sequence in a fresh mount to check the manuscript sources before
the hydrated render. The release check is `./run.sh manuscript`.

```bash
# Reuse CARD_MOUNT and TEMPLATE_REPO from the mount step above.
cd "$CARD_MOUNT"

# Pass 1: source-current render. It refuses when output/manuscript/ already
# exists, so it can never consume a stale hydrated tree.
uv sync --locked --extra dev --python 3.14
uv run --locked --no-sync python scripts/manuscript/render.py \
  --template-root "$TEMPLATE_REPO" --skip-hydration

# Check that the pinned receipts can supply every manuscript variable.
uv run --locked --no-sync python scripts/manuscript/hydrate.py --check

# Run the fast repository test gate against the worktree used for hydration.
./run.sh test

# Pass 2: hydrated render. Hydration runs through the Template stage itself, so
# omit --skip-hydration. The driver refuses to finish without a
# hydration receipt.
uv run --locked --no-sync python scripts/manuscript/render.py --template-root "$TEMPLATE_REPO"
```

The first pass verifies that the source tree renders on its own. The second
pass replaces the intermediate render with the hydrated artifact.

## Hydration

`manuscript/hydration_bindings.json` declares every numeric token in
`manuscript/*.md`: the receipt it comes from, the JSON extract that names the
value inside it, and the SHA-256 that receipt must have. The producer
(`scripts/manuscript/hydrate.py`) refuses when

- a source receipt is missing or its bytes no longer match the pinned digest;
- a token appears in rendered prose with no binding;
- a pointer is absent, out of range, or descends into a scalar.

On success it writes `output/data/manuscript_variables.json` and
`output/reports/hydration_receipt.json`; the receipt names every source path and
digest, the variable digest, and the `SOURCE_DATE_EPOCH`-derived timestamp.
`scripts/z_generate_manuscript_variables.py` is the Template-required entry
point (stage 03 runs it before rendering unless `--skip-manuscript-hydration`):
it calls the producer, then the Template's own `write_resolved_manuscript_tree`,
and refuses if any token survives into `output/manuscript/`.

A token inside a backtick code span is documentation of the syntax, not a
target; code spans are stripped before scanning, the same rule the Template
applies to `config.yaml`. The injector still logs one `Unresolved {{TOKEN}}`
notice per code-span example (`TOKEN` is the placeholder name used in prose),
and those lines are expected rather than a failure. `output/manuscript/` is a
renderer intermediate and is git-ignored; the variables file and the hydration
receipt are committed evidence.

Stage 03 runs the entry point with the project's own `.venv` interpreter when
the project has one, so the entry point imports the Template's
`infrastructure.rendering.manuscript_injection` leaf directly instead of the
`infrastructure.rendering` package: the package facade re-exports every
renderer and would require the whole publication dependency set (Pillow,
matplotlib, pypdf, ...) inside the project environment. The leaf needs stdlib
plus `infrastructure.core`, so hydration works without adding publish-only
dependencies to the project. The Template's optional transmission-bookend step
needs PyYAML and skips itself when it is absent; it writes nothing unless
`config.yaml` enables transmission, and this manuscript does not.

## Pipeline constraints (settled template behaviour)

1. **Project directory name determines the combined-PDF filename.** Name the
   project directory exactly what the PDF should be called
   (`active_cardference` → `active_cardference_combined.pdf`).
2. **Mount the project by a real path.** The stable-output inventory refuses a
   symlinked output directory, and a symlink whose target directory has a
   different basename breaks the expected-filename lookup. A git worktree at
   the `projects/working/active_cardference` path satisfies both.
3. **The project must be a git repository with sources tracked.** The stage-04
   rendered-provenance receipt fingerprints source files via
   `git ls-files --cached`.
4. **Published outputs must not be git-ignored.** The stable-output inventory
   admits only artifacts a fresh clone would ship; `.gitignore` ignores
   renderer intermediates only.
5. **Figure references are project-root-relative**
   (`../output/figures/<file>`); bare filenames render but fail the figure
   registry's exact-path check.
6. **The released combined PDF is untracked, never Git-ignored.** The combined
   PDF is a `manuscript-pdfs-v1` release asset, not tracked source, but the
   locked stable-output inventory admits only enabled deliverables Git would
   ship. A project-specific ignore would hide the PDF from stage 04, so the
   path stays out of `.gitignore` and out of the index; `scripts/fetch_release_assets.sh`
   restores it and `./run.sh manuscript` refuses a tracked copy.

## DOI readiness and deposit metadata

The [publication guide](../publication.md) owns release preflight, the article
deposit and repository cross-links. Start there to prepare the source before
running this pipeline.

### Manuscript article and software metadata

Follow the [metadata procedure](../publication.md#manuscript-article-and-software-metadata)
for the article DOI and the software citation files. Then return to the
[source-current two-pass sequence](#source-current-two-pass-sequence).

## Receipts

The Template writes into the project tree:

- `output/reports/rendered_provenance.json` — schema
  `template-rendered-provenance-v2`; binds source, configuration, output, and
  stage fingerprints for the rendered surface.
- `output/reports/manuscript_composition.json` — ordered consumed manuscript
  inputs.
- `output/reports/validation_report.json` / `.md` — the stage-04 check results.
- `output/reports/hydration_receipt.json` — schema
  `manuscript-hydration-receipt-v1`; the pinned source paths and digests behind
  every hydrated value, the declared-but-unused tokens, and the digest of the
  variables it produced.
- `output/data/manuscript_variables.json` — the token-to-string variables the
  renderer consumed.
- `output/reports/render_binding.json` — schema `manuscript-render-binding-v1`;
  the source commit and tree this render was minted against, the locked
  producer, the artifact digests, and the commits that moved since the previous
  binding.

These files are committed with the render they describe. Do not edit them by
hand; regenerate from the same source state instead.

### Artifact manifest

The render driver writes `render_binding.json` after the Template stages
finish. Refresh the stable output inventory from the locked Template checkout
after the final hydrated render so the inventory hashes the new binding:

```bash
cd "$TEMPLATE_REPO"
uv run --locked python scripts/maintenance/refresh_artifact_manifests.py \
  --project working/active_cardference
```

Commit the refreshed manifest with the render and its binding.

### Render binding

`output/reports/render_binding.json` (schema `manuscript-render-binding-v1`) is
written by the driver after a successful render and committed with it. It
records the source commit and tree the render was minted against, the commit
subject and time, the displayed manuscript date, the locked producer, the
stage list, the SHA-256 and size of each rendered surface, and
`movement_since_previous`: the previous binding's
source commit, whether it is still reachable, how many commits moved since, and
the commit list (capped at 20 entries).

Refresh the binding in batches at meaningful points, not after every unrelated
merge; a refresh that only chases another lane's merge adds an output-only
commit to `main` and noise to a custody chain people read. Every refreshed
binding is described in the pull request and in the companion record by the
source commit it was minted against and the range of commits that moved since
the previous one.

Before anything consumes the receipt as a gate (publication snapshot, release
bundle, Zenodo deposit), run:

```bash
uv run python scripts/manuscript/render.py --require-current
# the same check through the repository gate:
./run.sh manuscript
```

Exit `0` requires a reachable source commit with the recorded tree, a clean
and unchanged source outside `output/`, and matching hashes and byte counts
for the PDF, HTML index, render provenance, hydration receipt, and variables.
The source-only pass produces an intermediate binding. Runs that only validate
or copy keep the existing binding. On exit `2`, render with hydration from the
current source and commit the refreshed binding before releasing.

A branch is not opened for review while its committed renders describe an
earlier tree. When a branch merges `main` after its render, the refresh runs
again on the merged tree, and the commit that carries the refreshed outputs is
the branch's final commit before review — so every render a reviewer reads
belongs to the tree they are reviewing. The binding names the commit the render
ran from (the merge commit, not the outputs commit); `--require-current` still
exits `0` afterwards because the source fingerprint excludes `output/`.
