"""Pure card-play and scoring rules for one four-seat Hearts hand."""

from __future__ import annotations

from collections.abc import Sequence

from gnn_cards.core.deck import DeckSpec
from gnn_cards.games.decode import card_attributes, rank_index

N_PLAYERS = 4
HAND_SIZE = 13
PASS_SIZE = 3
PASS_DIRECTIONS = ("left", "right", "across", "hold")
PASS_OFFSETS = (1, -1, 2, 0)
MOON_POINTS = 26


def is_opening_card(deck: DeckSpec, card: int) -> bool:
    face = card_attributes(deck, card)
    return face["rank"] == "2" and face["suit"] == "c"


def _suit(deck: DeckSpec, card: int) -> str:
    return card_attributes(deck, card)["suit"]


def is_heart(deck: DeckSpec, card: int) -> bool:
    return _suit(deck, card) == "h"


def penalty(deck: DeckSpec, card: int) -> int:
    face = card_attributes(deck, card)
    if face["suit"] == "h":
        return 1
    return 13 if face["suit"] == "s" and face["rank"] == "Q" else 0


def playable(
    deck: DeckSpec,
    hand: tuple[int, ...],
    trick: tuple[int, ...],
    *,
    first_trick: bool,
    hearts_broken: bool,
) -> tuple[int, ...]:
    if not trick:
        if first_trick:
            return tuple(card for card in hand if is_opening_card(deck, card))
        if not hearts_broken:
            return tuple(card for card in hand if not is_heart(deck, card)) or hand
        return hand
    lead = _suit(deck, trick[0])
    followers = tuple(card for card in hand if _suit(deck, card) == lead)
    if followers:
        return followers
    if first_trick:
        return tuple(card for card in hand if penalty(deck, card) == 0) or hand
    return hand


def winning_offset(deck: DeckSpec, trick: tuple[int, ...]) -> int:
    lead = _suit(deck, trick[0])
    return max(
        (offset for offset, card in enumerate(trick) if _suit(deck, card) == lead),
        key=lambda offset: rank_index(deck, trick[offset]),
    )


def hand_points(raw: Sequence[int]) -> tuple[int, ...]:
    if MOON_POINTS in raw:
        return tuple(0 if score == MOON_POINTS else MOON_POINTS for score in raw)
    return tuple(raw)
