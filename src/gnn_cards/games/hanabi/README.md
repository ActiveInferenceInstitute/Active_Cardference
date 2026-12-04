# Hanabi

This cooperative variant uses the base `hanabi50` deck and supports two
to five seats. Seats start with five cards at two or three players and
four cards at four or five players. Seat zero opens. Every seat can see
its partners' cards in slot order, while its own hand shows slot backs
and the constraints learned through clues.

## Turn and score

On a turn the acting seat gives a clue, plays a card, or discards a
card. A color or rank clue costs one of the team's eight clue tokens and
identifies every matching slot in one partner's hand. The corresponding
attribute is excluded from every unmatched slot. Clue constraints stay
attached to the physical card when neighboring slots shift. A new card
enters with the full declared color and rank domains.

Each color's firework starts with its lowest rank and grows in rank
order. An out-of-order play goes to the discard pile and uses one of the
three fuses. Discarding is allowed when at least one clue token is spent,
and restores one token. Completing a firework also restores one token,
up to the opening maximum. A play or discard draws a replacement when
stock remains and the game continues.

After the last draw each seat gets one further turn, including the seat
that drew the last card. Completing every firework or losing the last
fuse ends the game immediately. Play continues under those termination
rules even if an indispensable card has already been discarded. The
team payoff is the sum of the firework heights, awarded to each seat.
Losing all fuses sets the team payoff to zero. The public tableau keeps
the assembled firework score for inspection.

## Engine interface

`load_game("hanabi", players=3)` selects a supported table size. The
engine phases are `deal`, `play`, and `settle`. Legal action IDs use
zero-based hand slots and seats, as in `play:0`, `discard:0`,
`hint:1:color:red`, or `hint:1:rank:2`. The acting seat receives
human-readable labels, and clues record matching slots publicly. The
stock order and own card faces stay out of the acting seat's event
projection. The variant currently exposes game hooks and seat
observations for policy development.

[R&R Games Hanabi rules and clarifications](https://rnrgames.com/hanabi)
