# Hearts

Four seats play a single hand from one French deck. Each hand is a separate
engine episode. The deal key selects a three-card pass to the left, right,
across, or a hold in rotation. A seat chooses its three cards individually.
The engine delivers the cards only after all four selections are complete.
The two of clubs opens play. Each seat follows suit when able. A player
void in clubs on the first trick must avoid penalty cards if possible.
On later tricks a player can lead a heart after a heart has been played
or when the player holds only hearts. The highest rank in the led suit
wins the trick and leads the next.

A heart costs one point and the queen of spades costs thirteen. A player
who takes every penalty card scores zero and each other player scores
twenty-six. The engine returns the negative hand score for each seat.
The variant uses a single-hand score for both interactive play and
engine episodes. [Tabletopia Hearts rules](https://c.tabletopia.com/games/hearts/rules/hearts-rules/en)

## Engine interface

The phases are `pass`, `play`, and `settle`. A pass or play action is the
instance identifier of an allowed card in the current player's hand.
The observation exposes symbolic faces for that hand and the seat's
current pass selection, plus public trick cards, scores, and hand
counts. Full replay retains the shuffle and pass transfers. Seat event
history shows a card when the seat is entitled to see it.

```bash
uv run pytest -q tests/games/test_hearts_game.py
```
