"""The French 52 id convention is checked against the deck, not assumed.

``gnn_cards.eval.evaluators`` translates card ids with ``id // 4`` and
``id % 4``.  That is the repository convention for the committed ``french52``
deck, but it is only meaningful for ids that really are that deck's types: a
deck with another layout (``uno108`` has 54 types over a 108-card id space, and
a deck could declare the same two domains in the other order) would be
mistranslated silently, which is the failure mode that produced the
``rank_keys`` defect.

``require_french52_layout`` decodes the deck's whole type space and
:func:`french52_type_ids` maps a deck's physical instances through it, so a
caller holding a six-deck shoe gets French 52 *type* ids instead of guessing.
The bare-int evaluator API still rejects anything outside 0..51, so an instance
id from a shoe cannot pass itself off as a type id.

Command: ``uv run pytest tests/validation/test_eval_card_ids.py -q``
(the enumeration case is marked ``slow``: ``uv run pytest -m slow -q``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gnn_cards.core.deck import load_deck
from gnn_cards.eval.card_ids import (
    FRENCH52_RANKS,
    FRENCH52_SUITS,
    N_FRENCH52,
    RANK_INDEX,
    SUIT_INDEX,
    french52_id,
    french52_rank_suit,
    french52_suit_index,
    french52_type_ids,
    require_french52_layout,
)
from gnn_cards.eval.evaluators import (
    HAND_CLASS_NAMES,
    enumerate_five_card_counts,
    five_card_key,
)

SHOE = "repeat(french52, 6)"

#: The classical five-card table (handoff §11.1), produced by
#: ``enumerate_five_card_counts`` over all 2 598 960 hands.
FIVE_CARD_COUNTS = {
    "high_card": 1302540,
    "one_pair": 1098240,
    "two_pair": 123552,
    "three_of_a_kind": 54912,
    "straight": 10200,
    "flush": 5108,
    "full_house": 3744,
    "four_of_a_kind": 624,
    "straight_flush": 40,
}


def test_the_convention_round_trips_over_all_fifty_two_types() -> None:
    for card_id in range(N_FRENCH52):
        rank, suit = french52_rank_suit(card_id)
        assert french52_id(rank, suit) == card_id
        assert french52_suit_index(card_id) == SUIT_INDEX[suit]
        assert card_id // 4 == RANK_INDEX[rank]
    assert french52_rank_suit(0) == ("2", "c")
    assert french52_rank_suit(51) == ("A", "s")
    assert FRENCH52_RANKS[12] == "A" and FRENCH52_SUITS == ("c", "d", "h", "s")


def test_the_layout_guard_accepts_the_decks_that_follow_it() -> None:
    require_french52_layout(load_deck("french52"))
    # A shoe multiplies copies, not types, so its type space is still french52's.
    require_french52_layout(load_deck(SHOE))


def test_the_layout_guard_rejects_a_deck_with_another_type_space() -> None:
    for name in ("uno108", "hanabi50", "kuhn3", "leduc6"):
        deck = load_deck(name)
        with pytest.raises(ValueError, match="card types"):
            require_french52_layout(deck)


def test_the_layout_guard_rejects_the_same_domains_in_another_order() -> None:
    """52 types, both domains intact, paired the other way: still not french52."""
    deck = load_deck("french52")
    transposed = replace(
        deck,
        name="suit-major-52",
        cards=np.ascontiguousarray(deck.cards.reshape(13, 4, 2).transpose(1, 0, 2).reshape(52, 2)),
    )
    assert transposed.n_types == N_FRENCH52
    assert sorted(map(str, transposed.attributes["rank"])) == sorted(FRENCH52_RANKS)
    # Type 1 is 3c here, where french52 has 2d: same domains, same type count,
    # different pairing, and nothing about the domains alone says so.
    assert {k: str(v) for k, v in transposed.type_attributes(1).items()} == {
        "rank": "3",
        "suit": "c",
    }
    assert french52_rank_suit(1) == ("2", "d")
    with pytest.raises(ValueError, match="type 1"):
        require_french52_layout(transposed)
    with pytest.raises(ValueError, match="type 1"):
        french52_type_ids(transposed, [0])


def test_shoe_instances_map_to_their_types_and_never_pass_as_types() -> None:
    shoe = load_deck(SHOE)
    # Every copy of a type maps to the same type id; the highest instance is As.
    assert french52_type_ids(shoe, [0, 52, 100, 311]) == (0, 0, 48, 51)
    assert french52_type_ids(shoe, [int(card) for card in range(shoe.n_instances)]) == tuple(
        card % N_FRENCH52 for card in range(shoe.n_instances)
    )
    # The bare-int evaluator API takes type ids only, so an instance id from a
    # shoe is an error rather than another hand.
    with pytest.raises(ValueError, match="out of range"):
        five_card_key([0, 52, 53, 54, 55])
    with pytest.raises(ValueError, match="out of range"):
        five_card_key([0, 1, 2, 3, 311])


@pytest.mark.slow
def test_the_five_card_enumeration_matches_the_published_counts() -> None:
    counts = enumerate_five_card_counts()
    assert counts == FIVE_CARD_COUNTS
    assert sum(counts.values()) == 2_598_960
    assert tuple(HAND_CLASS_NAMES) == tuple(FIVE_CARD_COUNTS)
