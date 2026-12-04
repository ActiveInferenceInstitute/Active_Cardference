"""Copy-major instance ids are sparse for decks whose multiplicities differ.

``DeckSpec.instances()`` expands physical copies as
``instance_id = copy_index * n_types + type_id``, so a deck that mixes copy
counts (``uno108``, ``hanabi50``) has ids past ``n_instances`` and holes inside
the id space. ``type_of`` and the L2 card validators used to bound ids by
``n_instances``, which rejected real cards (uno108's id 160) and accepted ids
that name no card; ``DeckSpec.is_instance`` is the single predicate they now
share. These tests pin that contract for every committed deck, so a game on
``uno108`` or ``hanabi50`` can place its cards.
"""

from __future__ import annotations

import pytest

from gnn_cards.core.deck import load_deck
from gnn_cards.core.ops import peek, reveal
from gnn_cards.core.zones import State, Zone
from gnn_cards.decks import available_decks

#: Deck name -> whether its instance ids are dense (``ids == 0..n_instances-1``).
DENSE = {
    "french52": True,
    "joker54": True,
    "piquet32": True,
    "euchre24": True,
    "tarot78": True,
    "kuhn3": True,
    "leduc6": True,
    "uno108": False,
    "hanabi50": False,
}


def test_every_committed_deck_is_classified() -> None:
    assert set(DENSE) == set(available_decks())


@pytest.mark.parametrize("name", sorted(DENSE))
def test_instance_ids_agree_with_the_deck_everywhere(name: str) -> None:
    deck = load_deck(name)
    ids = [int(instance) for instance in deck.instances()]
    declared = [
        type_id
        for type_id in range(deck.n_types)
        for _ in range(int(deck.multiplicity[type_id]))
    ]
    assert len(ids) == deck.n_instances
    assert len(set(ids)) == len(ids)
    assert all(deck.is_instance(instance) for instance in ids)
    assert max(ids) <= deck.n_instance_ids - 1
    assert sorted(deck.type_of(instance) for instance in ids) == declared


@pytest.mark.parametrize("name", sorted(DENSE))
def test_sparse_ids_exactly_where_multiplicities_differ(name: str) -> None:
    deck = load_deck(name)
    ids = sorted(int(instance) for instance in deck.instances())
    holes = [instance for instance in range(deck.n_instance_ids) if not deck.is_instance(instance)]
    if DENSE[name]:
        assert deck.n_instance_ids == deck.n_instances
        assert ids == list(range(deck.n_instances))
        assert holes == []
    else:
        assert deck.n_instance_ids > deck.n_instances
        assert max(ids) >= deck.n_instances
        assert holes
        assert len(ids) + len(holes) == deck.n_instance_ids


def test_type_of_rejects_ids_that_name_no_card() -> None:
    deck = load_deck("uno108")
    # Ids 0..53 are copy 0 of every type; 54 would be a second copy of red 0,
    # which the deck gives one copy, so it names no card even though it sits
    # inside the id space.
    assert deck.is_instance(53)
    assert not deck.is_instance(54)
    for bad in (54, deck.n_instance_ids, deck.n_instance_ids + 1, -1):
        assert not deck.is_instance(bad)
        with pytest.raises(ValueError, match="is not a card"):
            deck.type_of(bad)
    assert not deck.is_instance(True)
    with pytest.raises(ValueError, match="must be an int"):
        deck.type_of(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be an int"):
        deck.type_of(1.5)  # type: ignore[arg-type]


def test_sparse_instance_ids_decode_to_their_type() -> None:
    deck = load_deck("uno108")
    instances = [int(instance) for instance in deck.instances()]
    holes = [instance for instance in range(deck.n_instance_ids) if not deck.is_instance(instance)]
    # Copy 2 of type 52 (the first wild) is 2 * 54 + 52 == 160.
    assert 160 in instances
    assert deck.type_of(160) == 52
    assert deck.card_attributes(160) == deck.type_attributes(52)
    assert holes[0] == 54


def test_state_accepts_every_real_card_and_rejects_the_rest() -> None:
    deck = load_deck("uno108")
    ids = tuple(int(instance) for instance in deck.instances())
    state = State(deck=deck, zones={"deck": Zone(id="deck", cards=ids)})
    assert state.zone("deck").cards == ids
    for bad in (54, deck.n_instance_ids):
        with pytest.raises(ValueError, match="is not a card"):
            State(deck=deck, zones={"deck": Zone(id="deck", cards=(bad,))})


def test_ops_accept_real_sparse_cards_and_reject_holes() -> None:
    deck = load_deck("uno108")
    ids = tuple(int(instance) for instance in deck.instances())
    state = State(
        deck=deck,
        n_players=2,
        zones={"deck": Zone(id="deck", cards=ids, visibility="none")},
    )
    # Copy 2 of the first wild is id 160, past n_instances = 108: a real card.
    revealed, events = reveal(state, 160, to=[0])
    assert events and revealed is not state
    peeked, peek_events = peek(state, 160, player=1)
    assert peek_events and peeked is not state
    # A hole in the id space must be rejected as a card reference, not accepted
    # and then reported as unplaced.
    for bad in (54, 67, 80, 93):
        assert not deck.is_instance(bad)
        with pytest.raises(ValueError, match="is not a card"):
            reveal(state, bad, to=[0])
        with pytest.raises(ValueError, match="is not a card"):
            peek(state, bad, player=0)


def test_unplaced_instances_follow_the_sparse_ids() -> None:
    deck = load_deck("uno108")
    ids = tuple(int(instance) for instance in deck.instances())
    state = State(deck=deck, zones={"deck": Zone(id="deck", cards=(53, 160))})
    unplaced = state.unplaced_instances()
    assert set(unplaced) == set(ids) - {53, 160}
    assert len(unplaced) == deck.n_instances - 2
    assert list(unplaced) == sorted(unplaced)
    assert 54 not in unplaced  # a hole in the id space is not a card
