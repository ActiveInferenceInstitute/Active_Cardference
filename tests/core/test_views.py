"""Tests for the per-game deck views over card-type ids."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.core.deck import load_deck, repeat
from gnn_cards.decks.views import (
    BLACKJACK_RANK_VALUES,
    DeckViewError,
    baccarat_natural,
    baccarat_total,
    baccarat_value,
    blackjack_total,
    blackjack_value,
    card_counts,
    cribbage_rank_order,
    cribbage_value,
    poker_rank_order,
    rank_values,
    suit_colors,
)


def test_blackjack_values_follow_the_published_id_table() -> None:
    values = blackjack_value(load_deck("french52"))
    assert values.hard.shape == (52,)
    assert int(values.hard[0]) == 2  # 2c
    assert int(values.hard[32]) == 10  # Tc
    assert int(values.hard[47]) == 10  # Ks
    assert int(values.hard[51]) == 1  # As
    assert np.array_equal(np.flatnonzero(values.aces), np.array([48, 49, 50, 51]))
    assert np.array_equal(values.soft[48:52], np.full(4, 11, dtype=np.int64))
    assert np.array_equal(values.soft[:48], values.hard[:48])
    assert not values.hard.flags.writeable


def test_a_shoe_keeps_the_type_view_and_decodes_every_instance() -> None:
    french = load_deck("french52")
    shoe = repeat(french, 6)
    base = blackjack_value(french)
    view = blackjack_value(shoe)
    assert view.hard.shape == (52,)  # card types, not the 312 instances
    assert shoe.n_instances == 312
    types = np.array([shoe.type_of(int(instance)) for instance in shoe.instances()])
    assert types.shape == (312,)
    assert np.array_equal(view.hard[types], base.hard[types])
    assert shoe.card_attributes(60) == {"rank": 4, "suit": "c"}  # instance 60 is type 8


def test_subsets_of_the_classical_labels_do_not_raise() -> None:
    kuhn = load_deck("kuhn3")
    assert poker_rank_order(kuhn).high.tolist() == [11, 12, 13]
    assert poker_rank_order(kuhn).low.tolist() == [11, 12, 13]
    assert blackjack_value(kuhn).hard.tolist() == [10, 10, 10]
    leduc = load_deck("leduc6")
    assert poker_rank_order(leduc).high.tolist() == [11, 12, 13]
    assert cribbage_rank_order(leduc).tolist() == [11, 12, 13]


def test_non_classical_labels_raise_naming_attribute_and_value() -> None:
    with pytest.raises(DeckViewError, match=r"attribute 'rank' label 1"):
        blackjack_value(load_deck("hanabi50"))
    with pytest.raises(DeckViewError, match=r"attribute 'rank' label 'C'"):
        blackjack_value(load_deck("tarot78"))
    with pytest.raises(DeckViewError, match=r"has no attribute 'rank'"):
        blackjack_value(load_deck("uno108"))


def test_overrides_supply_joker_values_without_making_them_aces() -> None:
    joker = load_deck("joker54")
    with pytest.raises(DeckViewError, match=r"label 'jokerR'"):
        blackjack_value(joker)
    values = blackjack_value(joker, overrides={"jokerR": 0, "jokerB": 0})
    assert values.hard.shape == (54,)
    assert values.hard[:52].tolist() == blackjack_value(load_deck("french52")).hard.tolist()
    assert values.hard[52:].tolist() == [0, 0]
    assert not bool(values.aces[52]) and not bool(values.aces[53])
    assert int(values.soft[52]) == 0


def test_blackjack_totals_flex_exactly_one_ace() -> None:
    french = load_deck("french52")
    values = blackjack_value(french)
    ids = {"A": 48, "K": 47, "Q": 43, "T": 32, "2": 0, "5": 12, "6": 16, "9": 28}

    def total(*labels: str) -> int:
        return values.total(card_counts(french, [ids[label] for label in labels]))

    assert total("A", "K") == 21
    assert total("A", "A", "9") == 21
    assert total("A", "A") == 12
    assert total("A", "A", "A", "9") == 12
    assert total("A", "5", "6") == 12
    assert total("K", "Q", "2") == 22
    assert blackjack_total(9, 1) == 19  # A + 8: the soft total fits
    assert blackjack_total(20, 1) == 20  # A + 9 + 10: the soft 30 busts
    assert blackjack_total(21, 1) == 21
    assert blackjack_total(11, 3) == 21
    with pytest.raises(ValueError):
        blackjack_total(-1, 0)
    with pytest.raises(ValueError):
        values.total(np.zeros(51, dtype=np.int64))
    with pytest.raises(ValueError):
        card_counts(french, [52])


def test_baccarat_values_totals_and_naturals() -> None:
    values = baccarat_value(load_deck("french52"))
    assert int(values[0]) == 2  # 2c
    assert int(values[31]) == 9  # 9s
    assert int(values[32]) == 0  # Tc
    assert int(values[44]) == 0  # Kc
    assert int(values[48]) == 1  # Ac
    assert baccarat_total([9, 8]) == 7
    assert baccarat_total([6, 7, 8]) == 1
    assert baccarat_total([0, 0]) == 0  # two tens
    assert baccarat_total([]) == 0
    assert baccarat_total(values[[48, 0, 31]]) == 2  # A + 2 + 9 = 12 -> 2
    assert baccarat_natural(8) and baccarat_natural(9)
    assert not baccarat_natural(7)
    assert not baccarat_natural(8, n_cards=3)
    assert baccarat_natural(8, n_cards=2)


def test_poker_rank_order_high_low_and_wheel() -> None:
    order = poker_rank_order(load_deck("french52"))
    assert int(order.high[0]) == 2  # 2c
    assert int(order.high[47]) == 13  # Ks
    assert int(order.high[51]) == 14  # As
    assert int(order.low[51]) == 1  # the A-5 wheel
    assert int(order.low[47]) == 13
    assert order.high[:48].reshape(12, 4).tolist() == [[rank] * 4 for rank in range(2, 14)]
    assert not order.low.flags.writeable
    frozen = poker_rank_order(load_deck("french52"), ace_low_allowed=False)
    assert np.array_equal(frozen.low, frozen.high)


def test_cribbage_values_and_order() -> None:
    french = load_deck("french52")
    values = cribbage_value(french)
    order = cribbage_rank_order(french)
    assert int(values[48]) == 1  # Ac
    assert int(values[47]) == 10  # Ks
    assert int(values[12]) == 5  # 5c
    assert int(order[48]) == 1  # Ac runs low
    assert int(order[47]) == 13  # Ks
    assert int(order[0]) == 2  # 2c
    assert cribbage_rank_order(load_deck("euchre24"))[:4].tolist() == [9, 9, 9, 9]


def test_views_follow_a_decks_own_ids_after_filtering() -> None:
    piquet = blackjack_value(load_deck("piquet32"))
    assert piquet.hard.shape == (32,)
    assert int(piquet.hard[0]) == 7  # 7c
    assert int(piquet.hard[28]) == 1  # Ac
    assert int(piquet.hard[31]) == 1  # As
    euchre = blackjack_value(load_deck("euchre24"))
    assert int(euchre.hard[0]) == 9  # 9c
    assert int(euchre.hard[23]) == 1  # As


def test_suit_colors_defaults_and_overrides() -> None:
    colors = suit_colors(load_deck("french52"))
    assert colors.shape == (52,)
    assert colors[:4].tolist() == ["black", "red", "red", "black"]  # 2c, 2d, 2h, 2s
    joker = load_deck("joker54")
    with pytest.raises(DeckViewError, match=r"attribute 'suit' label 'joker'"):
        suit_colors(joker)
    assert suit_colors(joker, colors={"joker": "black"})[52:].tolist() == ["black", "black"]


def test_rank_values_is_the_generic_form() -> None:
    french = load_deck("french52")
    values = rank_values(french, {**BLACKJACK_RANK_VALUES, "A": 99})
    assert int(values[48]) == 99
    assert not values.flags.writeable
    with pytest.raises(DeckViewError, match="label 2"):
        rank_values(french, {"A": 1})
    with pytest.raises(DeckViewError, match=r"has no attribute 'suits'"):
        rank_values(french, {"A": 1}, attribute="suits")


def test_views_do_not_mutate_the_deck() -> None:
    french = load_deck("french52")
    labels = french.card_labels()
    blackjack_value(french)
    baccarat_value(french)
    poker_rank_order(french)
    cribbage_value(french)
    cribbage_rank_order(french)
    suit_colors(french)
    assert french.card_labels() == labels
    assert not french.cards.flags.writeable
    assert not french.multiplicity.flags.writeable
