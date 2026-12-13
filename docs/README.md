# Cardference documentation

| To do this | Start here |
|---|---|
| Read the paper or open it offline | [Manuscript and reader](manuscript/README.md) |
| Trace or reproduce a result | [Benchmark study](benchmarks/README.md) and [figure catalogue](manuscript/guides/figure_catalogue.md) |
| Prepare a paper or software release | [Publication guide](publication.md) and [licensing](licensing.md) |
| Play and inspect an executable model | [Dashboard guide](dashboard.md) |
| Inspect a replay or reproduce an artifact | [Active Inference Skills bundle](skills/README.md) |
| Configure a smaller matched tournament | [Tournament guide](tournaments.md) |
| Work on the engine, decks, or policies | [Architecture](architecture.md) and [design notes](design/README.md) |
| Run a local check or inspect its evidence | [Run guide](RUN_GUIDE.md), [testing](testing.md), and [gate metrics](gate-metrics.md) |
| See which capabilities are implemented | [Roadmap](roadmap.md) |

Use the [documentation index](documentation-index.md) for the complete
inventory.

## What did a seat know when it chose a move?

Use the [game model](manuscript/03_game_model.md) to reconstruct a deal from one seat’s
perspective. Trace only that seat’s observations into the
[GNN binding](manuscript/06_gnn_binding.md). Check a selected action against the legal
moves before interpreting the agent’s beliefs about hidden cards.
