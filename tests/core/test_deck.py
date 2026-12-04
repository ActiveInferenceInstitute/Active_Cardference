"""Tests for the L1 deck algebra operators."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.core.deck import (
    DeckSpec,
    explicit,
    filter_deck,
    product,
    repeat,
    union,
)

RANKS = (2, 3, 4, 5, 6, 7, 8, 9, "T", "J", "Q", "K", "A")
SUITS = ("c", "d", "h", "s")


def _rank_deck() -> DeckSpec:
    return DeckSpec(
        name="rank",
        attributes={"rank": RANKS},
        cards=np.array([[index] for index in range(len(RANKS))], dtype=np.int8),
        multiplicity=np.ones(len(RANKS), dtype=np.int64),
    )


def _suit_deck() -> DeckSpec:
    return DeckSpec(
        name="suit",
        attributes={"suit": SUITS},
        cards=np.array([[index] for index in range(len(SUITS))], dtype=np.int8),
        multiplicity=np.ones(len(SUITS), dtype=np.int64),
    )


@pytest.fixture()
def french52() -> DeckSpec:
    return product(_rank_deck(), _suit_deck())


def test_product_is_rank_major(french52: DeckSpec) -> None:
    assert french52.n_types == 52
    assert tuple(french52.attributes) == ("rank", "suit")
    assert french52.card_labels()[0] == "2c"
    assert french52.card_labels()[1] == "2d"
    assert french52.card_labels()[4] == "3c"
    assert french52.card_labels()[51] == "As"
    assert np.array_equal(french52.type_counts(), np.ones(52, dtype=np.int64))
    assert np.array_equal(french52.instances(), np.arange(52, dtype=np.int64))


def test_deck_arrays_are_read_only(french52: DeckSpec) -> None:
    assert not french52.cards.flags.writeable
    assert not french52.multiplicity.flags.writeable


def test_repeat_multiplies_copies_copy_major(french52: DeckSpec) -> None:
    shoe = repeat(french52, 6)
    assert shoe.n_types == 52
    assert np.array_equal(shoe.type_counts(), np.full(52, 6, dtype=np.int64))
    instances = shoe.instances()
    assert instances.shape == (312,)
    assert np.array_equal(instances[:52], np.arange(52, dtype=np.int64))
    assert np.array_equal(instances[52:104], np.arange(52, 104, dtype=np.int64))
    with pytest.raises(ValueError):
        repeat(french52, 0)


def test_union_merges_duplicate_types(french52: DeckSpec) -> None:
    doubled = union(french52, french52)
    assert doubled.n_types == 52
    assert np.array_equal(doubled.type_counts(), np.full(52, 2, dtype=np.int64))
    assert doubled.card_labels() == french52.card_labels()


def test_filter_keeps_order_and_renumbers(french52: DeckSpec) -> None:
    aces = filter_deck(french52, lambda values: values["rank"] == "A")
    assert aces.n_types == 4
    assert aces.card_labels() == ("Ac", "Ad", "Ah", "As")
    assert tuple(aces.attributes) == ("rank", "suit")
    assert np.array_equal(aces.type_counts(), np.ones(4, dtype=np.int64))


def test_explicit_uses_first_occurrence_order_and_merges_duplicates() -> None:
    deck = explicit([{"rank": "J"}, {"rank": "J"}, {"rank": "Q"}, {"rank": "K"}], "kuhn3")
    assert deck.card_labels() == ("J", "Q", "K")
    assert np.array_equal(deck.type_counts(), np.array([2, 1, 1], dtype=np.int64))
    assert deck.attributes["rank"] == ("J", "Q", "K")


def test_explicit_multiplicity_vector() -> None:
    deck = explicit(
        [{"rank": "J"}, {"rank": "Q"}, {"rank": "K"}], "leduc6", multiplicity=[2, 2, 2]
    )
    assert np.array_equal(deck.type_counts(), np.array([2, 2, 2], dtype=np.int64))
    with pytest.raises(ValueError):
        explicit([{"rank": "J"}], "bad", multiplicity=[1, 2])


def test_view_maps_codes_without_mutating(french52: DeckSpec) -> None:
    mapping = {
        rank: (11 if rank == "A" else 10 if rank in ("T", "J", "Q", "K") else rank)
        for rank in RANKS
    }
    values = french52.view("rank", mapping)
    assert values.shape == (52,)
    assert int(values[0]) == 2  # 2c
    assert int(values[51]) == 11  # As
    assert int(values[47]) == 10  # Ks
    assert not french52.cards.flags.writeable
    with pytest.raises(KeyError):
        french52.view("nope", {})


def test_type_attributes_decode_card_types(french52: DeckSpec) -> None:
    assert french52.type_attributes(0) == {"rank": 2, "suit": "c"}
    assert french52.type_attributes(32) == {"rank": "T", "suit": "c"}
    assert french52.type_attributes(51) == {"rank": "A", "suit": "s"}
    with pytest.raises(ValueError):
        french52.type_attributes(52)
    with pytest.raises(ValueError):
        french52.type_attributes(True)


def test_card_attributes_decode_instances_through_type_of(french52: DeckSpec) -> None:
    shoe = repeat(french52, 6)
    assert shoe.card_attributes(0) == {"rank": 2, "suit": "c"}
    assert shoe.card_attributes(8) == {"rank": 4, "suit": "c"}
    assert shoe.card_attributes(60) == {"rank": 4, "suit": "c"}
    assert shoe.card_attributes(311) == french52.type_attributes(shoe.type_of(311))
    with pytest.raises(ValueError):
        shoe.card_attributes(312)
    with pytest.raises(ValueError):
        shoe.card_attributes(-1)


def test_attribute_index_is_the_inverse_of_the_declared_codes(french52: DeckSpec) -> None:
    assert french52.attribute_index("rank", "A") == 12
    assert french52.attribute_index("rank", 2) == 0
    assert french52.attribute_index("rank", "2") == 0
    assert french52.attribute_index("suit", "s") == 3
    for type_id in range(french52.n_types):
        decoded = french52.type_attributes(type_id)
        assert french52.attribute_index("rank", decoded["rank"]) == int(french52.cards[type_id, 0])
        assert french52.attribute_index("suit", decoded["suit"]) == int(french52.cards[type_id, 1])
    with pytest.raises(KeyError):
        french52.attribute_index("nope", "A")
    with pytest.raises(KeyError):
        french52.attribute_index("rank", "joker")


def test_union_requires_identical_schemas(french52: DeckSpec) -> None:
    with pytest.raises(ValueError):
        union(french52, _rank_deck())


def test_invalid_decks_are_rejected() -> None:
    with pytest.raises(ValueError):
        DeckSpec(
            name="empty",
            attributes={},
            cards=np.zeros((1, 0), dtype=np.int8),
            multiplicity=[1],
        )
    with pytest.raises(ValueError):
        DeckSpec(name="bad", attributes={"a": (1, 2)}, cards=[[2]], multiplicity=[1])
    with pytest.raises(ValueError):
        DeckSpec(name="dup", attributes={"a": (1, 2)}, cards=[[0], [0]], multiplicity=[1, 1])
    with pytest.raises(ValueError):
        product()
