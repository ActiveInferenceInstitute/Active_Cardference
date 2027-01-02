"""L2 zone and immutable state invariants."""

from __future__ import annotations

import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.zones import Counters, State, Zone, empty_state


def test_zone_validation() -> None:
    with pytest.raises(ValueError):
        Zone(id="")
    with pytest.raises(ValueError):
        Zone(id="hand", ordering="pile")
    with pytest.raises(ValueError):
        Zone(id="hand", visibility="peek")
    with pytest.raises(ValueError):
        Zone(id="hand", visibility={-1: "all"})
    with pytest.raises(ValueError):
        Zone(id="hand", visibility={0: "everything"})
    with pytest.raises(ValueError):
        Zone(id="hand", owner=-1)
    with pytest.raises(ValueError):
        Zone(id="hand", cards=(1, 1))
    with pytest.raises(ValueError):
        Zone(id="hand", cards=(0, 1), capacity=1)
    with pytest.raises(ValueError):
        Zone(id="hand", capacity=-1)


def test_zone_capacity_rejects_bool() -> None:
    """Capacity is a card count. True/False must not be stored as 1/0."""
    with pytest.raises(ValueError, match="capacity"):
        Zone(id="hand", capacity=True)
    with pytest.raises(ValueError, match="capacity"):
        Zone(id="hand", capacity=False)
    assert Zone(id="hand", capacity=0).capacity == 0
    assert Zone(id="hand", capacity=1).capacity == 1


def test_zone_accessors_and_copies() -> None:
    zone = Zone(id="hand", owner=0, visibility={0: "all"}, cards=(2, 0, 7))
    assert zone.count == 3
    assert zone.top == 7
    assert zone.bottom == 2
    assert zone.with_cards((1,)).cards == (1,)
    assert zone.with_owner(1).owner == 1
    assert zone.with_ordering("set").ordering == "set"
    assert zone.with_visibility("count").visibility == "count"
    assert Zone(id="empty").top is None


def test_zone_visibility_is_frozen() -> None:
    zone = Zone(id="hand", visibility={0: "all"})
    assert not isinstance(zone.visibility, str)
    with pytest.raises(TypeError):
        zone.visibility[1] = "count"  # type: ignore[index]


def test_zone_take() -> None:
    zone = Zone(id="deck", cards=(0, 1, 2, 3))
    assert zone.take(2) == ((2, 3), (0, 1))
    assert zone.take(0) == ((), (0, 1, 2, 3))
    assert zone.take(2, where="bottom") == ((0, 1), (2, 3))
    assert zone.take(1, where="index", index=1) == ((1,), (0, 2, 3))
    assert zone.take(1, where="index", index=-1) == ((3,), (0, 1, 2))
    assert zone.take(1, where="card", card=0) == ((0,), (1, 2, 3))
    with pytest.raises(ValueError):
        zone.take(5)
    with pytest.raises(ValueError):
        zone.take(-1)
    with pytest.raises(ValueError):
        zone.take(1, where="middle")
    with pytest.raises(ValueError):
        zone.take(2, where="index", index=0)
    with pytest.raises(ValueError):
        zone.take(1, where="index")
    with pytest.raises(ValueError):
        zone.take(1, where="card", card=9)
    with pytest.raises(ValueError):
        zone.take(1, where="index", index=4)


def test_state_rejects_duplicate_instances(deck4: DeckSpec) -> None:
    with pytest.raises(ValueError, match="appears in zones"):
        State(
            deck=deck4,
            zones={"a": Zone(id="a", cards=(1,)), "b": Zone(id="b", cards=(1,))},
        )


def test_state_rejects_out_of_range_instances(deck4: DeckSpec) -> None:
    with pytest.raises(ValueError, match="is not a card"):
        State(deck=deck4, zones={"a": Zone(id="a", cards=(4,))})


def test_state_rejects_mismatched_zone_key(deck4: DeckSpec) -> None:
    with pytest.raises(ValueError, match="does not match"):
        State(deck=deck4, zones={"a": Zone(id="b")})


def test_state_rejects_unplaced_reveals(deck4: DeckSpec) -> None:
    state = empty_state(deck4, ["deck"])
    with pytest.raises(ValueError, match="face_up"):
        state.with_face_up(frozenset({2}))
    with pytest.raises(ValueError, match="privately revealed"):
        state.with_private_reveals({0: frozenset({2})})


def test_state_seat_validation(deck4: DeckSpec) -> None:
    with pytest.raises(ValueError, match="owner"):
        State(deck=deck4, zones={"h": Zone(id="h", owner=2)}, n_players=2)
    with pytest.raises(ValueError, match="not a seat"):
        State(
            deck=deck4,
            zones={"deck": Zone(id="deck", cards=(0,))},
            n_players=1,
            private_reveals={2: frozenset({0})},
        )
    with pytest.raises(ValueError):
        empty_state(deck4, ["deck"], n_players=-1)


def test_state_lookups_and_updates(deck4: DeckSpec) -> None:
    state = empty_state(deck4, ["deck", "hand"], n_players=1)
    state = state.set_zone(state.zone("deck").with_cards((0, 1, 2)))
    state = state.update_zones({"hand": state.zone("hand").with_cards((3,))})
    assert state.card_owner(3) == "hand"
    assert state.card_owner(2) == "deck"
    assert state.card_owner(9) is None
    assert state.placed_instances() == (0, 1, 2, 3)
    assert state.unplaced_instances() == ()
    assert state.has_zone("hand") and not state.has_zone("muck")
    with pytest.raises(KeyError):
        state.zone("muck")
    thin = state.set_zone(state.zone("hand").with_cards(()))
    assert thin.unplaced_instances() == (3,)


def test_state_reveal_to_and_counters(deck4: DeckSpec) -> None:
    state = empty_state(deck4, ["deck"])
    state = state.set_zone(state.zone("deck").with_cards((0, 1)))
    state = state.reveal_to(1, frozenset({0}))
    assert state.private_reveals == {1: frozenset({0})}
    assert state.reveal_to(1, frozenset({1})).private_reveals[1] == frozenset({0, 1})
    with_counters = state.add_counter("pot", 3).add_counter("pot", 4)
    assert state.counters.get("pot") == 0
    assert with_counters.counters.get("pot") == 7
    assert with_counters.counters.get("missing", default=-1) == -1


def test_counters_are_immutable_and_validated() -> None:
    counters = Counters()
    added = counters.add("pot", 5)
    assert counters.get("pot") == 0
    assert added.get("pot") == 5
    assert added.add("pot", -7).get("pot") == -2
    with pytest.raises(ValueError):
        counters.add("", 1)
    with pytest.raises(ValueError):
        counters.add("pot", True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Counters(values={"pot": 1.5})  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        Counters(values={"": 1})


def test_empty_state(deck4: DeckSpec) -> None:
    state = empty_state(deck4, ["deck", "hand[0]", "hand[1]"], n_players=2)
    assert state.zone("deck").cards == ()
    assert state.zones["hand[1]"].ordering == "stack"
    assert state.n_players == 2
    with pytest.raises(ValueError, match="duplicate zone id"):
        empty_state(deck4, ["deck", "deck"])


def test_deck_instance_helpers() -> None:
    kuhn = load_deck("kuhn3")
    assert kuhn.n_instances == 3
    assert [kuhn.type_of(int(card)) for card in kuhn.instances()] == [0, 1, 2]
    deck6 = load_deck("explicit(A,A,B,B,C,C)")
    assert deck6.n_instances == 6
    assert deck6.n_types == 3
    assert [deck6.type_of(card) for card in range(6)] == [0, 1, 2, 0, 1, 2]
    assert deck6.instances().tolist() == list(range(6))
    with pytest.raises(ValueError):
        deck6.type_of(6)
    with pytest.raises(ValueError):
        deck6.type_of(True)  # type: ignore[arg-type]
