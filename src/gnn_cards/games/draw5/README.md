# Five-card draw

This heads-up fixed-limit variant deals five private cards to each seat from one
French52 deck. Both seats ante one chip. Seat 0 opens both betting rounds and
draws first. The opening bet and the single allowed raise each cost two chips
before the draw and four chips after it. A round ends on two checks or a call.
A fold awards the pot immediately and keeps both hands hidden.

On a draw turn, an integer action from 0 through 31 identifies the cards to
discard. Bit 0 refers to the first card in `Observation.private["hand"]`, bit
1 to the second, and so on. Action 0 stands pat and action 31 replaces all
five. Kept cards retain their order, and replacements append to the hand.
Opponents see how many cards were drawn. Discarded cards stay in the muck.
The engine reveals both final hands at showdown and splits the pot on equal
five-card evaluator keys. Payoffs are net of each player's contributions.

```python
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import load_game

table = Orchestrator(load_game("draw5"), [FirstLegalAgent(), FirstLegalAgent()], SeedTree(7))
result = table.play_episode(0)
assert table.replay(result).zone("hand[0]").count == 5
```

The engine and conventional agents can play this variant. The shipped,
seat-relative `gnn/templates/draw5_play.gnn.md` model is available through
`build_game_gnn_agent("draw5", ...)`; tests exercise its exact parameters and
legal engine decisions without presenting it as an equilibrium model.
