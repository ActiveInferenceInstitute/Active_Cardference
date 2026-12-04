"""Shared fixtures for the core-lane tests (``tests/core/`` only)."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.zones import State, empty_state


@pytest.fixture
def deck4() -> DeckSpec:
    """Four-card deck with four distinct types: instances ``0..3``."""
    return load_deck("explicit(A,B,C,D)")


@pytest.fixture
def deck6() -> DeckSpec:
    """Six-card deck, two copies each of three types: instances ``0..5``."""
    return load_deck("explicit(A,A,B,B,C,C)")


@pytest.fixture
def deck52() -> DeckSpec:
    """The standard French 52-card deck."""
    return load_deck("french52")


@pytest.fixture
def table_state() -> Callable[..., State]:
    """Builder for a small table (two or more players).

    Zones: ``deck`` (hidden, full), ``tableau`` (``top``), ``hand[0]`` and
    ``hand[1]`` (owner-private, opponents see counts), ``discard`` (``all``).
    """

    def build(deck: DeckSpec, n_players: int = 2) -> State:
        state = empty_state(
            deck,
            ["deck", "tableau", "hand[0]", "hand[1]", "discard"],
            n_players=n_players,
        )
        return state.update_zones(
            {
                "deck": state.zone("deck")
                .with_cards(tuple(range(deck.n_instances)))
                .with_visibility("none"),
                "tableau": state.zone("tableau").with_visibility("top"),
                "hand[0]": state.zone("hand[0]")
                .with_owner(0)
                .with_visibility({0: "all", 1: "count"}),
                "hand[1]": state.zone("hand[1]")
                .with_owner(1)
                .with_visibility({1: "all", 0: "count"}),
                "discard": state.zone("discard").with_visibility("all"),
            }
        )

    return build
