# Heads-up fixed-limit Texas Hold'em

The engine plays a single hand between two seats from a French52 deck. The
configured button posts the small blind and acts first preflop. The other
seat posts the big blind, receives the first card, and opens each later
betting round. The big blind can check or raise after an unraised call.
These position rules follow the
[Poker Tournament Directors Association rules](https://www.pokertda.com/view-poker-tda-rules/).

Before each community-card street, the engine burns one card face down. It
deals the flop, then the turn, then the river. Bets and raises use the big
blind size on the first two streets and the configured big bet on the last
two, following the street-based structure in the
[World Poker Federation guide](https://worldpokerfederation.org/poker/how-to-play-poker/variants-and-rules/how-to-play-texas-holdem/).

The default cap permits three raises above an opening bet or big blind.
The declaration describes a fixed button for one configuration, so a
duplicate benchmark can rotate the agents across seats on the same stock.
Contributions are tracked in integer chips with no stack or all-in rules.

An observation includes the board, contributions, actor, button, amount to
call, and the seat's own hole cards. The event history carries public betting
actions and the seat's authorized card observations. A fold awards the pot
without exposing either hand. At showdown both hands are revealed and the
shared evaluator chooses each seat's best five cards from its hole cards and
the board. Equal keys split the pot. Payoffs are net of each seat's
contribution.

```python
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import load_game

table = Orchestrator(load_game("holdem"), [FirstLegalAgent(), FirstLegalAgent()], SeedTree(7))
result = table.play_episode(0)
assert table.replay(result).zone("board").count == 5
```

The game accepts conventional agents through `load_game("holdem")`. Its shipped,
seat-relative play model is `gnn/templates/holdem_play.gnn.md`, loaded through
`build_game_gnn_agent("holdem", ...)`; tests exercise its exact parameters and
legal engine decisions. This compact belief model is not an equilibrium solver.
The exact Hold'em equity evaluator is independently available in
`gnn_cards.eval.equity`.
