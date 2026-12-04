"""Pure placement rules for draw-one Klondike."""

from __future__ import annotations

from gnn_cards.core.deck import DeckSpec
from gnn_cards.decks.views import FRENCH_SUIT_COLORS
from gnn_cards.games.decode import card_attributes, rank_index


def _rank(deck: DeckSpec, card: int) -> int:
    """Use the deck's rank order with aces moved below twos."""
    return 1 if card_attributes(deck, card)["rank"] == "A" else rank_index(deck, card) + 2


def tableau_accepts(deck: DeckSpec, card: int, top: int | None) -> bool:
    face = card_attributes(deck, card)
    if top is None:
        return face["rank"] == "K"
    other = card_attributes(deck, top)
    # The shared French suit-color view uses uppercase lookup keys.
    color = FRENCH_SUIT_COLORS[face["suit"].upper()]
    other_color = FRENCH_SUIT_COLORS[other["suit"].upper()]
    return color != other_color and _rank(deck, card) + 1 == _rank(deck, top)


def foundation_accepts(deck: DeckSpec, suit: str, card: int, count: int) -> bool:
    return card_attributes(deck, card)["suit"] == suit and _rank(deck, card) == count + 1
