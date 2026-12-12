# Reproduce payoff, rating, and cost receipts

Use an identified repository revision and its locked environment. Read the
command, seed and configuration recorded in a receipt to reproduce that
run. Use new output paths to keep the original evidence. Run the
repository's validation gate before interpreting a new experiment.

New receipts identify the running distribution version and package source
digest. The Git revision is populated for a verified source checkout, so
an installed run can record its provenance from any working directory.

## Run the comparative study

The study command runs the focal design and the eligible head-to-head
round robins. This example specifies both workloads and their resampling
budgets.

~~~sh
uv run --locked python -B -m gnn_cards.bench.study \
  --games all --focal-deals 64 --h2h-deals 48 --root-seed 71 \
  --resamples 1000 --rating-resamples 500 --workers 4 \
  --out /tmp/cardference-study.json
~~~

Use `--peer` to set the policy broadcast to each nonfocal seat and
`--reference` to set the primary focal baseline. The defaults are
`rule-stochastic` and `rule-informed` respectively.

Verify the policy and game declaration identities, configuration, payoff
block digests and summaries. `focal[].blocks` retains each candidate's
outcome by seat. `focal[].pairwise_focal` records each candidate pair's
signed contrast and its interval. The head-to-head section keeps match
outcomes, pair summaries and fitted ratings by configuration. Keep all
pair results and both seat assignments together in a head-to-head deal
when recomputing rating intervals. The experiment's root seed addresses
separate focal and head-to-head namespaces.

## Profile the same decision workloads

The published policy-cost receipt describes a historical NumPy workload. Its
package-relative `source_sha256` entries match the source snapshot at
`39755f556c4e35b28a1be028705fcbfd21315b66`. Its `source_base` records the
earlier base revision. Consult the receipt for the measured command, machine,
and runtime. [Packaged policy-cost receipt](../../src/gnn_cards/validation/golden/policy_cost_study.json)

Use a new output path to collect a fresh sample for your checkout.

~~~sh
uv run --locked python -B -m gnn_cards.bench.policy_costs \
  --all-seat-counts --deals 8 --warmup-deals 1 --root-seed 7 \
  --out /tmp/cardference-costs.json
~~~

Compare policy identities, `configurations[].context_sha256`, sample counts and
inventory fields before comparing the elapsed times. A rerun on an equivalent
workload produces a fresh timing sample. Record the runtime, hardware,
thread settings, timer scope, warmup and legal action workload with any
comparison. The decision-cost report also separates the automatic War path
from policy latency.

The [manuscript rendering pipeline](../manuscript/guides/rendering_pipeline.md)
describes how figure, hydration and render receipts bind reported study
artifacts to the manuscript and web release.
