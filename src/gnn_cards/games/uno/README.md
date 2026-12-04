# UNO

This single-round shedding game uses the classic `uno108` deck and
supports two to four seats. Each seat starts with seven cards. Seat zero
opens in ascending seat order. The first numeric card from the top of
the shuffled remainder becomes the opening discard. Any action cards
above it remain in stock.

## Turn and score

A colored card can be played by matching the active color or discard
value, including action symbols. Wild chooses any of the four colors.
Wild Draw Four requires a hand without a card of the active color and
also sets a new color. Legality is enforced by the engine. Draw Two and
Wild Draw Four make the next seat draw and miss its turn. Skip also
misses the next turn, and Reverse reverses the order. In a two-seat
game Reverse gives the current player another turn.

A player can draw a card even when a play is available. The follow-up
decision always occurs, so its presence conveys no information about
the drawn face. The player may pass or play only the drawn card if
legal. When the stock is empty, the engine returns all but the current
discard top to the stock and shuffles the returned cards. A player can
pass with an empty stock only when play and recycling are both blocked.
A draw penalty takes as many cards as are available.

The first seat to empty its hand wins after any final draw penalty.
The winner earns one unit and each other seat loses an equal share of
that unit. A full circuit of blocked passes or the configured turn
limit ends the round with zero payoffs. The variant uses engine-enforced
Wild Draw Four eligibility and a single-round result, with play
independent of spoken UNO calls, challenges, and multi-round scores.

## Engine interface

`load_game("uno", players=3)` selects a supported table size. The
engine phases are `deal`, `play`, `after_draw`, and `settle`.
Legal action IDs use zero-based hand slots, as in `play:0` or
`play:0:green` for a wild, plus `draw` and `pass`. The acting seat
receives descriptive action labels and its own card faces. Other hands
and the stock expose counts. The discard top, active color, direction,
and public card plays are visible to all seats.

[Mattel classic UNO instructions](https://service.mattel.com/instruction_sheets/B0001-Eng.pdf)
