"""The games-level decode helpers follow the deck declaration, not id arithmetic.

``rank_keys`` must map exactly the cards a deck contains. Iterating
``range(deck.n_instances)`` assumed contiguous instance ids, which holds for
seven of the nine committed decks but not for two:

- ``hanabi50`` has 25 types and 50 instances with ids up to 70;
- ``uno108`` has 54 types and 108 instances with ids up to 215, because types
  with a single copy leave a hole in every later copy.

On ``uno108`` the old helper returned a 108-entry map -- the right *size* -- in
which ids 54, 67, 80 and 93 answered with another card's attribute (54 is copy 1's
type 0, a card this deck does not have; it decoded as type 0 via ``id % n_types``)
and the four real ids at or past 108 were absent. Nothing raised, so a caller
only noticed by decoding a card it actually held.

These tests rebuild the expected mapping from the deck's own declaration, so they
do not depend on the helper under test.
"""

from __future__ import annotations

import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.games import decode

SPARSE = ("hanabi50", "uno108")
CONTIGUOUS = ("french52", "kuhn3", "leduc6", "tarot78", "euchre24", "piquet32", "joker54")


def declared_keys(deck: DeckSpec, attribute: str) -> dict[int, int]:
    """Rebuild one attribute's instance map from the declaration alone.

    Copy-major expansion (``copy_index * n_types + type_id``) and the declared
    attribute codes, spelled out here so the expectation does not come from
    ``DeckSpec.instances`` or from ``gnn_cards.games.decode``.
    """
    keys: dict[int, int] = {}
    for copy_index in range(int(deck.multiplicity.max())):
        for type_id, count in enumerate(deck.multiplicity):
            if int(count) > copy_index:
                value = deck.type_attributes(type_id)[attribute]
                keys[copy_index * deck.n_types + type_id] = deck.attribute_index(
                    attribute, value
                )
    return keys


@pytest.mark.parametrize("name", SPARSE)
def test_rank_keys_covers_exactly_the_cards_a_sparse_deck_contains(name: str) -> None:
    deck = load_deck(name)
    instances = {int(one) for one in deck.instances()}
    assert len(instances) == deck.n_instances
    assert max(instances) > deck.n_instances
    for attribute in deck.attributes:
        keys = decode.rank_keys(deck, attribute=attribute)
        assert set(keys) == instances
        assert keys == declared_keys(deck, attribute)


def test_rank_keys_skips_the_holes_and_keeps_the_ids_past_n_instances() -> None:
    uno = load_deck("uno108")
    keys = decode.rank_keys(uno, attribute="value")
    # Types 0, 13, 26 and 39 have one copy, so their later-copy ids are holes.
    assert [hole for hole in (54, 67, 80, 93) if hole in keys] == []
    # The wild types have four copies, and their last ids are past n_instances.
    assert [real for real in (160, 161, 214, 215) if real not in keys] == []
    assert 215 in keys and keys[215] == declared_keys(uno, "value")[215]
    assert len(keys) == uno.n_instances == 108
    assert max(keys) == 215

    hanabi = load_deck("hanabi50")
    keys = decode.rank_keys(hanabi)
    assert [hole for hole in (29, 34, 39, 44, 49) if hole in keys] == []
    assert [real for real in (50, 55, 60, 65, 70) if real not in keys] == []
    assert len(keys) == hanabi.n_instances == 50
    assert max(keys) == 70


def test_the_default_attribute_still_has_to_be_declared() -> None:
    # uno108 declares value, not rank; a missing attribute is an error, not a
    # silent fallback, and hanabi50 declares the default one.
    with pytest.raises(KeyError, match="no attribute 'rank'"):
        decode.rank_keys(load_deck("uno108"))
    assert "rank" in load_deck("hanabi50").attributes


@pytest.mark.parametrize("name", CONTIGUOUS)
def test_rank_keys_is_unchanged_on_the_contiguous_decks(name: str) -> None:
    deck = load_deck(name)
    ids = [int(one) for one in deck.instances()]
    assert ids == list(range(deck.n_instances)), "the assumption the old loop relied on"
    for attribute in deck.attributes:
        keys = decode.rank_keys(deck, attribute=attribute)
        assert set(keys) == set(ids)
        assert keys == declared_keys(deck, attribute)


def test_the_six_deck_shoe_is_contiguous_and_fully_covered() -> None:
    shoe = load_deck("repeat(french52, 6)")
    keys = decode.rank_keys(shoe)
    assert len(keys) == shoe.n_instances == 312
    assert keys[0] == 0  # 2c, the lowest rank
    assert keys[51] == 12  # As, the ace is high
    assert keys[311] == 12
    assert decode.card_faces(shoe, [0, 311]) == [
        {"rank": "2", "suit": "c"},
        {"rank": "A", "suit": "s"},
    ]


def test_a_missing_instance_raises_rather_than_decoding_a_neighbour() -> None:
    """The core's instance predicate rejects ids the deck does not contain.

    Before that predicate, ``card_attributes`` answered a hole id with the card
    of ``id % n_types``: a real card, quietly and wrongly. The games helpers are
    thin wrappers, so the error must come from the deck.
    """
    uno = load_deck("uno108")
    with pytest.raises((ValueError, KeyError)):
        decode.card_attributes(uno, 54)
    with pytest.raises((ValueError, KeyError)):
        decode.rank_index(uno, 54, attribute="value")
    with pytest.raises((ValueError, KeyError)):
        decode.card_faces(uno, [214, 54])
    # A real id past n_instances still decodes.
    assert decode.card_faces(uno, [215]) == [{"color": "wild", "value": "wild4"}]
