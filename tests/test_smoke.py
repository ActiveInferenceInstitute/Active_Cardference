"""Smoke tests for the installed package and registered game surface."""

from __future__ import annotations

from importlib.metadata import version

import gnn_cards
from gnn_cards.games import available_games
from gnn_cards.games.kuhn import CARD_LABELS, GAME_NAME, OUTCOME_ORDER, TYPE_PRIOR


def test_package_version() -> None:
    assert gnn_cards.__version__ == version("gnn-cards")


def test_game_registry_lists_the_catalog() -> None:
    assert available_games() == (
        "baccarat",
        "blackjack",
        "draw5",
        "hanabi",
        "hearts",
        "holdem",
        "klondike",
        "kuhn",
        "leduc",
        "uno",
        "war",
    )


def test_kuhn_constants_are_frozen() -> None:
    assert GAME_NAME == "kuhn"
    assert CARD_LABELS == ("J", "Q", "K")
    assert OUTCOME_ORDER == ("ongoing", -2, -1, 1, 2)
    assert sum(TYPE_PRIOR) == 1.0
