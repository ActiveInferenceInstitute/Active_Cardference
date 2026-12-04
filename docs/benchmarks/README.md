# Policy benchmark study

The study evaluates the shipped policy families across every declared
decision-game seat configuration. Use the protocol, commands, and
interpretation together when comparing two results.

| Guide | Use it to |
|---|---|
| [Experimental protocol](protocol.md) | Understand policy substitution, the head-to-head round robin, and the fixed decision workload. |
| [Reproduction and receipts](reproduction.md) | Repeat the study, check deterministic outcome digests, and collect new timing measurements. |
| [Interpreting results](interpretation.md) | Read paired payoffs, expected-score ratings, model size, and latency in their reported units. |
| [Recorded results](results.md) | Find the archived configuration coverage, figures, and evidence receipts. |
| [Likelihood and transition learning study](learning.md) | Refit the A-only, B-only, and joint GNN variants and compare frozen checkpoints with fixed GNN and neural RL. |
| [Independent-training robustness study](robustness.md) | Reproduce the held-out, multi-roster comparison and read the model inventories and rating plots. |

See [matched tournaments](../tournaments.md) for a smaller custom focal
comparison and [the manuscript pipeline](../manuscript/README.md) for
figure and release provenance. The [architecture guide](../architecture.md)
maps the experiment runners to the engine and policy layers.
