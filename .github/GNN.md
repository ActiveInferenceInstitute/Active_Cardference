# GNN conformance

`gnn conformance (pinned)` is the display name of the CI job whose key is
`test` in `.github/workflows/ci.yml`. Its conformance step is the `gnn` arm of
[`../run.sh`](../run.sh) (`./run.sh gnn`); the arms are defined once, in
[`../scripts/gate.py`](../scripts/gate.py), and CI and a local run call the same
code.

The arm reads [`../specs/gnn-pin.json`](../specs/gnn-pin.json) (schema
`gnn-importer-pin/v1`), which pins
`ActiveInferenceInstitute/Generalized_Notation_Notation` at `v6.0.0`
(`574a43ed25670d52e1e6c0a8418ab25cb2f47041`) and records the SHA-256 of the five
parser files the validator re-checks against the installed package.
The ordinary installed runtime uses the upstream wheel pinned by URL and
SHA-256 in [`../pyproject.toml`](../pyproject.toml).

## The reader

Pin and pointer validation have one owner in this estate: `gnn.importers`, which
ships in the pinned revision. Once the arm has materialized that revision it
runs, in that environment:

```bash
python -m gnn.importers check --repo . --require-pointer \
    --workflow .github/workflows/ci.yml --job test --typecheck
```

That call checks the pin's shape and revision, this pointer, and every committed
`*.gnn.md` with the parser the pin names, including the type checker. Pin schema
changes belong in `gnn.importers`.

The fourteen committed GNN documents changed after Preprint v1: each `G[pi]`
declaration now carries the document's numeric policy count, so the GNN 6.0
type checker resolves the expected-free-energy dimension. The manuscript
binding that records the old bytes is re-bound in issue 007; do not treat the
Preprint v1 artifact digests as covering this revision.

## The parser arm

It uses the locked interpreter by default, runs the `gnn_runtime` tests with
skips rejected, then
runs `uv run python scripts/validate_gnn_spec.py --gnn-runtime <runtime> --spec
<spec> --json` over the fourteen committed documents matched by
`specs/*.gnn.md` and `src/gnn_cards/gnn/templates/*.gnn.md`. The validator
compares each document's model name, StateSpaceBlock dimensions, connections
and InitialParameterization with an independent local reader and requires the
upstream parser's semantic, B-orientation and consistency checks to pass. It
also binds the parsed model and compares its tensors and two steps of NumPy
inference. The two listed globs define the validator's scope.

A missing runtime or checkout exits `2`, which the arm treats as a failure:
conformance is never inferred from absence.
