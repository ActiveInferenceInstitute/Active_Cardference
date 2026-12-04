# Klondike

One player uses a French deck and seven tableau columns. The leftmost
column starts with one exposed card, and each successive column starts
with one additional covered card. The remaining cards form the stock.
A draw turns one stock card onto the waste. When stock runs out, the
player can turn over the remaining waste up to twice, keeping its
original draw order. Only the waste top is available to play.

Build the tableau down by alternating colors. Move an exposed suffix
as a unit and fill an empty column with a king or a run headed by a
king. The engine flips a newly uncovered tableau card automatically.
Build each foundation up from ace to king in its suit. A foundation
top may return to the tableau when it fits. See the definitions of
Klondike and foundation returns in [The Winnability of Solitaire and Patience Games](https://sites.cs.st-andrews.ac.uk/people/ipg1/Klondike/WinnabilityArxivVersion5-August2024.pdf).

Winning requires every card in the foundations and yields payoff one.
A deal that runs out of legal moves is stalled. The declared variant
also ends after four hundred moves to bound play with reversible
tableau and foundation moves. A stall or move-limit stop yields payoff
zero and has a separate status.

## Engine interface

The phases are `play` and `settle`. Actions are `draw`, `redeal`, or
`move:<source>:<count>:<destination>`, with public pile identifiers and a
one-based tableau column number. Observation shows exposed tableau runs,
foundation and waste tops, and counts for hidden piles. Full replay
retains covered cards and stock order.

```bash
uv run pytest -q tests/games/test_klondike_game.py
```
