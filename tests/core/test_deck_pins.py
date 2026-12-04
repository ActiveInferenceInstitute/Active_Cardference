"""Tripwire pins for every committed deck: identity, landmark ids, view outputs.

`reports/cards-core.md` and `docs/architecture.md` §5 tabulate the committed
decks so other lanes can bind to them. This module turns that table into a test:
for each deck it pins the type and instance counts, the copies per type, the
labels of the landmark card ids (first, last, and sentinels such as jokers, the
Fool, and the UNO wilds), the distribution of one declared attribute, and the
output of every view that applies — plus the views that must raise
`DeckViewError` on a deck whose labels are not classical.

A future deck edit, schema change, or view regression therefore fails here
instead of quietly changing a number three lanes depend on. Every value was
printed from the loader and the views before being written down; the commands
that reproduce them are in `docs/roadmap.md` (M0 evidence).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.decks import available_decks
from gnn_cards.decks.views import (
    DeckViewError,
    baccarat_value,
    blackjack_value,
    cribbage_rank_order,
    cribbage_value,
    poker_rank_order,
    suit_colors,
)

_Overrides = Mapping[str, Any] | None
_View = Callable[[DeckSpec, _Overrides], npt.NDArray[Any]]


def _blackjack(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return blackjack_value(deck, overrides=overrides).hard


def _poker_high(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return poker_rank_order(deck, overrides=overrides).high


def _poker_low(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return poker_rank_order(deck, overrides=overrides).low


def _baccarat(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return baccarat_value(deck, overrides=overrides)


def _cribbage_value(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return cribbage_value(deck, overrides=overrides)


def _cribbage_order(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return cribbage_rank_order(deck, overrides=overrides)


def _suit_colors(deck: DeckSpec, overrides: _Overrides) -> npt.NDArray[Any]:
    return suit_colors(deck, colors=overrides)


_VIEWS: Final[Mapping[str, _View]] = {
    "blackjack": _blackjack,
    "poker_high": _poker_high,
    "poker_low": _poker_low,
    "baccarat": _baccarat,
    "cribbage_value": _cribbage_value,
    "cribbage_order": _cribbage_order,
    "suit_colors": _suit_colors,
}


@dataclass(frozen=True, slots=True)
class DeckPin:
    """One deck's pinned identity, landmark ids, and view samples.

    Attributes:
        n_types: distinct card types.
        n_instances: physical cards (sum of the multiplicity vector).
        copies: ``(min, max)`` copies per type.
        labels: card-type id to ``card_labels()`` entry.
        counts: card-type id to copies, for types that are not uniform.
        attribute_counts: ``(attribute, per-code type counts)`` over a declared
            attribute, checking the deck's shape without restating every label.
        views: view name to ``{card-type id: expected value}`` samples.
        colors: ``suit_colors`` samples, for decks whose suits are red or black.
        overrides: labels supplied to the rank views (``joker54``'s jokers).
        color_overrides: labels supplied to ``suit_colors`` when the suit domain
            is not the French one.
        raises: view names that must raise ``DeckViewError`` when called with no
            overrides, because their labels are not classical.
    """

    n_types: int
    n_instances: int
    copies: tuple[int, int]
    labels: Mapping[int, str]
    counts: Mapping[int, int] = field(default_factory=dict)
    attribute_counts: tuple[str, tuple[int, ...]] | None = None
    views: Mapping[str, Mapping[int, int]] = field(default_factory=dict)
    colors: Mapping[int, str] = field(default_factory=dict)
    overrides: Mapping[str, int] | None = None
    color_overrides: Mapping[str, str] | None = None
    raises: tuple[str, ...] = ()


PINS: Final[Mapping[str, DeckPin]] = {
    "french52": DeckPin(
        n_types=52,
        n_instances=52,
        copies=(1, 1),
        labels={0: "2c", 4: "3c", 32: "Tc", 47: "Ks", 51: "As"},
        attribute_counts=("suit", (13, 13, 13, 13)),
        views={
            "blackjack": {0: 2, 32: 10, 47: 10, 51: 1},
            "poker_high": {0: 2, 47: 13, 51: 14},
            "poker_low": {51: 1},
            "baccarat": {0: 2, 31: 9, 32: 0, 44: 0, 48: 1},
            "cribbage_value": {12: 5, 47: 10, 48: 1},
            "cribbage_order": {0: 2, 47: 13, 48: 1},
        },
        colors={0: "black", 1: "red", 2: "red", 3: "black"},
    ),
    "kuhn3": DeckPin(
        n_types=3,
        n_instances=3,
        copies=(1, 1),
        labels={0: "J", 1: "Q", 2: "K"},
        views={
            "blackjack": {0: 10, 1: 10, 2: 10},
            "poker_high": {0: 11, 1: 12, 2: 13},
            "poker_low": {0: 11, 2: 13},
            "baccarat": {0: 0, 2: 0},
            "cribbage_value": {0: 10, 2: 10},
            "cribbage_order": {0: 11, 2: 13},
        },
        raises=("suit_colors",),
    ),
    "leduc6": DeckPin(
        n_types=3,
        n_instances=6,
        copies=(2, 2),
        labels={0: "J", 2: "K"},
        views={
            "blackjack": {0: 10, 2: 10},
            "poker_high": {0: 11, 2: 13},
            "poker_low": {0: 11, 2: 13},
            "cribbage_order": {0: 11, 2: 13},
        },
        raises=("suit_colors",),
    ),
    "euchre24": DeckPin(
        n_types=24,
        n_instances=24,
        copies=(1, 1),
        labels={0: "9c", 4: "Tc", 20: "Ac", 23: "As"},
        attribute_counts=("suit", (6, 6, 6, 6)),
        views={
            "blackjack": {0: 9, 4: 10, 20: 1, 23: 1},
            "poker_high": {0: 9, 23: 14},
            "poker_low": {23: 1},
            "baccarat": {0: 9, 23: 1},
            "cribbage_order": {0: 9, 23: 1},
        },
        colors={0: "black", 1: "red"},
    ),
    "piquet32": DeckPin(
        n_types=32,
        n_instances=32,
        copies=(1, 1),
        labels={0: "7c", 3: "7s", 28: "Ac", 31: "As"},
        attribute_counts=("suit", (8, 8, 8, 8)),
        views={
            "blackjack": {0: 7, 28: 1, 31: 1},
            "poker_high": {0: 7, 31: 14},
            "baccarat": {0: 7, 31: 1},
            "cribbage_value": {28: 1, 31: 1},
        },
        colors={0: "black", 1: "red"},
    ),
    "hanabi50": DeckPin(
        n_types=25,
        n_instances=50,
        copies=(1, 3),
        labels={0: "red1", 4: "red5", 20: "white1", 24: "white5"},
        counts={0: 3, 4: 1, 20: 3, 24: 1},
        attribute_counts=("color", (5, 5, 5, 5, 5)),
        raises=("blackjack", "poker_high", "baccarat", "cribbage_value", "suit_colors"),
    ),
    "joker54": DeckPin(
        n_types=54,
        n_instances=54,
        copies=(1, 1),
        labels={0: "2c", 51: "As", 52: "jokerRjoker", 53: "jokerBjoker"},
        views={"blackjack": {0: 2, 51: 1, 52: 0, 53: 0}},
        colors={52: "black", 53: "black"},
        overrides={"jokerR": 0, "jokerB": 0},
        color_overrides={"joker": "black"},
        raises=("blackjack", "poker_high", "baccarat", "cribbage_value", "suit_colors"),
    ),
    "tarot78": DeckPin(
        n_types=78,
        n_instances=78,
        copies=(1, 1),
        labels={0: "cA", 13: "cK", 14: "dA", 56: "trumpI", 76: "trumpXXI", 77: "trumpfool"},
        attribute_counts=("suit", (14, 14, 14, 14, 22)),
        raises=(
            "blackjack",
            "poker_high",
            "poker_low",
            "baccarat",
            "cribbage_value",
            "suit_colors",
        ),
    ),
    "uno108": DeckPin(
        n_types=54,
        n_instances=108,
        copies=(1, 4),
        labels={0: "red0", 12: "reddraw2", 13: "yellow0", 52: "wildwild", 53: "wildwild4"},
        counts={0: 1, 1: 2, 12: 2, 52: 4, 53: 4},
        attribute_counts=("color", (13, 13, 13, 13, 2)),
        raises=("blackjack", "poker_high", "baccarat", "cribbage_value", "suit_colors"),
    ),
}


def test_every_committed_deck_is_pinned() -> None:
    assert sorted(PINS) == list(available_decks())


@pytest.mark.parametrize("name", sorted(PINS))
def test_deck_identity_is_pinned(name: str) -> None:
    deck = load_deck(name)
    pin = PINS[name]
    assert deck.name == name
    assert deck.n_types == pin.n_types
    assert deck.n_instances == pin.n_instances
    assert deck.instances().shape == (pin.n_instances,)
    counts = deck.type_counts()
    assert int(counts.min()) == pin.copies[0]
    assert int(counts.max()) == pin.copies[1]
    assert int(counts.sum()) == pin.n_instances
    labels = deck.card_labels()
    assert len(labels) == pin.n_types
    for type_id, expected in pin.labels.items():
        assert labels[type_id] == expected, f"{name} id {type_id}"
    for type_id, expected in pin.counts.items():
        assert int(counts[type_id]) == expected, f"{name} copies of id {type_id}"
    if pin.attribute_counts is not None:
        attribute, expected = pin.attribute_counts
        domain = deck.attributes[attribute]
        column = tuple(deck.attributes).index(attribute)
        observed = np.bincount(deck.cards[:, column], minlength=len(domain))
        assert observed.tolist() == list(expected), f"{name} {attribute} distribution"


@pytest.mark.parametrize("name", sorted(PINS))
def test_view_samples_are_pinned(name: str) -> None:
    deck = load_deck(name)
    pin = PINS[name]
    for view_name, samples in pin.views.items():
        values = _VIEWS[view_name](deck, pin.overrides)
        assert values.shape == (pin.n_types,), f"{name} {view_name}"
        for type_id, expected in samples.items():
            assert int(values[type_id]) == expected, f"{name} {view_name} id {type_id}"
    if pin.colors:
        colors = _VIEWS["suit_colors"](deck, pin.color_overrides)
        assert colors.shape == (pin.n_types,), f"{name} suit_colors"
        for type_id, expected in pin.colors.items():
            assert str(colors[type_id]) == expected, f"{name} suit_colors id {type_id}"


@pytest.mark.parametrize("name", sorted(PINS))
def test_views_that_must_raise_are_pinned(name: str) -> None:
    deck = load_deck(name)
    pin = PINS[name]
    for view_name in pin.raises:
        with pytest.raises(DeckViewError):
            _VIEWS[view_name](deck, None)
