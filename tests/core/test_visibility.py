"""L2 visibility levels, projections, and leak canaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.log import EventLog
from gnn_cards.core.ops import reveal
from gnn_cards.core.visibility import (
    VisibilityLevel,
    VisibilityMask,
    known_instances,
    level_for_zone,
    public_instances,
    public_view,
    unknown_instances,
    visible_count,
    visible_instances,
    visible_view,
)
from gnn_cards.core.zones import State, Zone

_FULL = VisibilityLevel.ALL


def build_state(
    deck: DeckSpec,
    layout: Mapping[str, Sequence[Any]],
    *,
    n_players: int,
    face_up: frozenset[int] = frozenset(),
    private: Mapping[int, frozenset[int]] | None = None,
) -> State:
    """Build a state from ``{zone_id: (cards, visibility, owner)}`` entries."""
    zones = {}
    for zone_id, entry in layout.items():
        cards, visibility, owner = entry[0], entry[1], (entry[2] if len(entry) > 2 else None)
        zones[zone_id] = Zone(id=zone_id, cards=tuple(cards), visibility=visibility, owner=owner)
    return State(
        deck=deck,
        zones=zones,
        n_players=n_players,
        face_up=face_up,
        private_reveals=private or {},
    )


def test_global_levels(deck6: DeckSpec) -> None:
    state = build_state(
        deck6,
        {
            "hidden": ((0, 1), "none"),
            "counted": ((2,), "count"),
            "stack": ((3, 4), "top"),
            "open": ((5,), "all"),
        },
        n_players=2,
    )
    view = visible_view(state, 0)
    assert view["zones"]["hidden"]["count"] is None
    assert view["zones"]["hidden"]["known"] == ()
    assert view["zones"]["hidden"]["cards"] is None
    assert view["zones"]["counted"]["count"] == 1
    assert view["zones"]["counted"]["known"] == ()
    assert view["zones"]["stack"]["count"] == 2
    assert view["zones"]["stack"]["known"] == (4,)
    assert view["zones"]["stack"]["cards"] is None
    assert view["zones"]["open"]["cards"] == (5,)
    assert level_for_zone(state.zone("open"), 1) is _FULL
    assert level_for_zone(state.zone("hidden"), 1) is VisibilityLevel.NONE
    assert visible_count(state, "hidden", 0) is None
    assert visible_instances(state, "stack", 0) == (4,)
    assert public_instances(state, "open") == (5,)
    assert public_instances(state, "hidden") == ()


def test_owner_level(deck6: DeckSpec) -> None:
    state = build_state(
        deck6,
        {"hand0": ((0, 1), "owner", 0), "hand1": ((2,), {1: "all", 0: "count"}, 1)},
        n_players=2,
    )
    owner_view = visible_view(state, 0)
    other_view = visible_view(state, 1)
    assert owner_view["zones"]["hand0"]["cards"] == (0, 1)
    assert owner_view["zones"]["hand0"]["level"] == "owner"
    assert other_view["zones"]["hand0"]["cards"] is None
    assert other_view["zones"]["hand0"]["count"] == 2
    assert other_view["zones"]["hand1"]["cards"] == (2,)
    assert owner_view["zones"]["hand1"]["cards"] is None
    assert owner_view["zones"]["hand1"]["count"] == 1
    assert public_instances(state, "hand0") == ()


@pytest.mark.parametrize(
    ("n_players", "owner", "visibility", "expected"),
    [
        (1, 0, "owner", (2, 0, 1)),
        (1, None, "owner", ()),
        (2, 1, {0: "all", 1: "owner"}, (2, 0, 1)),
        (2, 0, {0: "owner", 1: "top"}, (1,)),
        (2, 0, {0: "all", 1: "owner"}, ()),
        (3, 0, {0: "owner", 1: "all"}, ()),
    ],
)
def test_public_owner_grants_match_the_intersection_of_seat_views(
    deck6: DeckSpec,
    n_players: int,
    owner: int | None,
    visibility: str | dict[int, str],
    expected: tuple[int, ...],
) -> None:
    cards = (2, 0, 1)
    state = build_state(deck6, {"stack": (cards, visibility, owner)}, n_players=n_players)
    views = [visible_instances(state, "stack", p) for p in range(n_players)]
    assert tuple(card for card in cards if all(card in view for view in views)) == expected
    assert public_instances(state, "stack") == expected
    assert public_view(state)["zones"]["stack"]["cards"] == expected


def test_public_owner_grants_preserve_face_up_and_private_cards(deck6: DeckSpec) -> None:
    state = build_state(
        deck6,
        {"stack": ((2, 0, 1), {0: "owner", 1: "top"}, 0)},
        n_players=2,
        face_up=frozenset({2}),
        private={0: frozenset({0})},
    )
    assert public_instances(state, "stack") == (2, 1)
    assert visible_instances(state, "stack", 1) == (2, 1)
    assert public_instances(state.with_n_players(0), "stack") == (2,)


def test_revealing_an_owner_zone_to_the_other_seat_publishes_the_cards(deck6: DeckSpec) -> None:
    state = build_state(deck6, {"hand": ((2, 0, 1), "owner", 0)}, n_players=2)
    after, events = reveal(state, "hand", to=[1])
    assert public_instances(state, "hand") == ()
    assert public_instances(after, "hand") == (2, 0, 1)
    assert events[0].public["cards"] == [0, 1, 2]
    assert not events[0].private
    log = EventLog.begin(state).append(events)
    assert log.replay(deck6) == after
    for player in range(2):
        assert log.for_player(player)[0]["cards"] == [0, 1, 2]


def test_mapping_levels_default_to_none(deck6: DeckSpec) -> None:
    state = build_state(deck6, {"tableau": ((0, 1, 2), {0: "all"})}, n_players=2)
    assert visible_instances(state, "tableau", 0) == (0, 1, 2)
    assert visible_instances(state, "tableau", 1) == ()
    assert visible_count(state, "tableau", 1) is None
    assert public_instances(state, "tableau") == ()


def test_public_top_is_visible_under_a_mix_of_top_and_all_grants(deck6: DeckSpec) -> None:
    state = build_state(
        deck6, {"stack": ((0, 1, 2), {0: "top", 1: "all"})}, n_players=2
    )
    assert public_instances(state, "stack") == (2,)
    assert visible_instances(state, "stack", 1) == (0, 1, 2)


def test_face_up_reaches_every_seat(deck4: DeckSpec) -> None:
    state = build_state(deck4, {"burn": ((1,), "none"), "open": ((0,), "all")}, n_players=2)
    state = state.with_face_up(frozenset({1}))
    assert visible_instances(state, "burn", 0) == (1,)
    assert visible_instances(state, "burn", 1) == (1,)
    assert public_instances(state, "burn") == (1,)
    assert visible_count(state, "burn", 0) is None
    assert known_instances(state, 0) == frozenset({0, 1})


def test_private_reveals_reach_one_seat_only(deck4: DeckSpec) -> None:
    state = build_state(deck4, {"deck": ((0, 1, 2, 3), "none")}, n_players=2)
    state = state.reveal_to(1, frozenset({2}))
    assert visible_instances(state, "deck", 1) == (2,)
    assert visible_instances(state, "deck", 0) == ()
    assert public_instances(state, "deck") == ()
    assert known_instances(state, 1) == frozenset({2})
    assert unknown_instances(state, 1) == frozenset({0, 1, 3})
    assert known_instances(state, 0) == frozenset()


def test_projection_lists_every_known_card_once(deck52: DeckSpec) -> None:
    state = build_state(
        deck52,
        {
            "deck": (tuple(range(0, 20)), "none"),
            "hand0": ((20, 21), {0: "all", 1: "count"}, 0),
            "hand1": ((22, 23), {1: "all", 0: "count"}, 1),
            "board": ((24, 25, 26), "all"),
        },
        n_players=2,
    )
    for player in (0, 1):
        view = visible_view(state, player)
        mentioned: set[int] = set()
        for zone_view in view["zones"].values():
            mentioned.update(zone_view["known"])
            if zone_view["cards"] is not None:
                mentioned.update(zone_view["cards"])
        mentioned.update(view["face_up"])
        assert mentioned == set(known_instances(state, player))
    view0 = visible_view(state, 0)
    view1 = visible_view(state, 1)
    assert set(view0["known"]) == {20, 21, 24, 25, 26}
    assert set(view1["known"]) == {22, 23, 24, 25, 26}
    assert view0["zones"]["hand1"]["cards"] is None
    assert view1["zones"]["hand0"]["cards"] is None
    assert set(view0["zones"]["deck"]["known"]) == set()


def test_unknown_instances_partition_the_placement(deck52: DeckSpec) -> None:
    state = build_state(
        deck52,
        {"deck": (tuple(range(2, 52)), "none"), "board": ((0, 1), "all")},
        n_players=2,
    )
    known = known_instances(state, 0)
    unknown = unknown_instances(state, 0)
    assert known & unknown == frozenset()
    assert known | unknown == frozenset(state.placed_instances())
    assert unknown == frozenset(range(2, 52))


def test_public_view_is_the_common_subset(deck6: DeckSpec) -> None:
    state = build_state(
        deck6,
        {"hidden": ((0, 1), "none"), "open": ((2, 3), "all"), "counted": ((4,), "count")},
        n_players=2,
        face_up=frozenset({0}),
    )
    view = public_view(state)
    assert view["zones"]["open"]["cards"] == (2, 3)
    assert view["zones"]["hidden"]["cards"] == (0,)
    assert view["zones"]["counted"]["cards"] == ()
    public_ids = {card for zone in view["zones"].values() for card in zone["cards"]}
    assert public_ids == {0, 2, 3}
    for player in (0, 1):
        assert public_ids <= set(known_instances(state, player))
    assert set(view["face_up"]) == {0}


def test_visible_view_player_validation(deck4: DeckSpec) -> None:
    state = build_state(deck4, {"deck": ((0, 1, 2, 3), "none")}, n_players=2)
    with pytest.raises(ValueError):
        visible_view(state, -1)
    with pytest.raises(ValueError):
        visible_view(state, 2)


def test_visibility_mask_api() -> None:
    global_mask = VisibilityMask.from_spec("count")
    assert global_mask.level_for(0) is VisibilityLevel.COUNT
    assert global_mask.level_for(7) is VisibilityLevel.COUNT
    mapping = VisibilityMask.from_spec({0: "top"})
    assert mapping.level_for(0) is VisibilityLevel.TOP
    assert mapping.level_for(1) is VisibilityLevel.NONE
    wide = mapping.with_player(1, VisibilityLevel.ALL)
    assert wide.level_for(1) is VisibilityLevel.ALL
    assert mapping.level_for(1) is VisibilityLevel.NONE
    with pytest.raises(ValueError):
        VisibilityMask(levels={-1: VisibilityLevel.ALL})
    with pytest.raises(ValueError):
        VisibilityMask(levels={0: "peek"})  # type: ignore[dict-item]


def test_hidden_state_is_not_serializable_by_accident(deck52: DeckSpec) -> None:
    state = build_state(
        deck52,
        {"deck": (tuple(range(2, 52)), "none"), "hand": ((0, 1), {0: "all", 1: "count"}, 0)},
        n_players=2,
    )
    view1 = visible_view(state, 1)
    assert view1["zones"]["deck"]["cards"] is None
    assert view1["zones"]["hand"]["cards"] is None
    assert 0 not in view1["zones"]["hand"]["known"]


def test_load_deck_via_expression_is_deterministic() -> None:
    first = load_deck("explicit(A,B,C,D)")
    second = load_deck("explicit(A,B,C,D)")
    assert first.card_labels() == ("A", "B", "C", "D")
    assert second.cards.tolist() == first.cards.tolist()
