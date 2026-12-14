# Active Inference Skills in Cardference

Use [Audit a simulated game decision](aii-audit-game-decisions/SKILL.md)
to inspect a seeded Kuhn episode. Start with a synthetic deal. Record the
generator seed and deal, acting seat, inference model, legal set, selected
action, terminal state digest, and seat-indexed payoffs. Compare the recorded
and replayed digests and payoffs before making a replay claim.

Use [Reproduce a research artifact](aii-reproduce-artifact/SKILL.md) to
bind a released result to its data, command, and runtime. A single seeded
episode supports a replay finding for that fixture. A matched performance
comparison needs a paired set of deals and an explicit denominator.
See the [benchmark reproduction guide](../benchmarks/reproduction.md),
[matched tournaments](../tournaments.md), and the [local run guide](../RUN_GUIDE.md).

## Bundle origin

This portable bundle was generated from [Skills revision bf2042e70430](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/bf2042e70430b9ec5787559c7fca26b87d3c15aa).
The [install receipt](.aii-skills-install.json) records SHA-256 digests for the exported entry points, references, and license files.
The [catalog selection](repository-selection.json) lists the reviewed upstream revisions and
the scope of retained checks. Read each skill's license alongside the enclosing
project's MIT license.

## Install for an agent

The checked-in skills can be read as Markdown. For agent discovery, export
the same selection from a clean Skills checkout at the pinned revision into
your chosen project. Use Python 3.14 or 3.15 and choose `codex`, `claude`, or `portable` as the target.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/your-project
target=codex
test "$(git -C "$skills_source" rev-parse HEAD)" = "bf2042e70430b9ec5787559c7fca26b87d3c15aa" && \
test -z "$(git -C "$skills_source" status --porcelain)" && \
PYTHONPATH="$skills_source/src" python3 -m aii_skills export \
  --target "$target" --out "$project" --repository ActiveInferenceInstitute/Active_Cardference
```

The selection includes [Run a discrete perception model](aii-discrete-perception/SKILL.md)
to work through a categorical Bayesian update and
[Trace a research claim to its evidence](aii-trace-research-claim/SKILL.md)
to verify the evidence behind a reported result.

Use the local project
documentation above to choose a fixture and runtime before running the procedure.
