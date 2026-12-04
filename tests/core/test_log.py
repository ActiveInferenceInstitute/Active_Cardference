"""L2 event log: renumbering, JSON round trips, replay equality, projections."""

from __future__ import annotations

import json

import numpy as np
import pytest

from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.log import (
    Event,
    EventLog,
    apply_delta,
    state_delta,
    state_from_snapshot,
    state_snapshot,
)
from gnn_cards.core.ops import (
    chance,
    counter_add,
    cut,
    deal_lazy,
    move,
    peek,
    reveal,
    shuffle,
)
from gnn_cards.core.zones import State


def test_projection_preserves_both_public_and_private_cards_and_copies_them() -> None:
    event = Event(
        seq=0,
        op="move",
        zone="deck",
        payload={"hidden": [3]},
        public={"cards": [0]},
        private={1: {"cards": [2]}},
    )
    log = EventLog(events=(event,))
    (seat_one,) = log.for_player(1)
    assert seat_one["cards"] == [0, 2]
    assert "hidden" not in seat_one
    (seat_zero,) = log.for_player(0)
    assert seat_zero["cards"] == [0]
    seat_zero["cards"].clear()
    assert event.public["cards"] == [0]


def _scripted_log(table_state, deck: DeckSpec) -> tuple[EventLog, State]:
    """Build a log touching shuffle, peek, move, reveal, counters, lazy deal, cut."""
    state = table_state(deck)
    log = EventLog.begin(state)
    rng = np.random.default_rng(9)
    state, events = shuffle(state, "deck", "uniform", rng)
    log = log.append(events)
    state, events = peek(state, state.zone("deck").cards[0], player=1)
    log = log.append(events)
    state, events = move(state, "deck", "hand[0]", 2)
    log = log.append(events)
    state, events = reveal(state, state.zone("hand[0]").cards[0], to=[0, 1])
    log = log.append(events)
    state, events = counter_add(state, "pot", 7)
    log = log.append(events)
    state, events = deal_lazy(state, "deck", "tableau", 1, rng=rng)
    log = log.append(events)
    state, events = cut(state, "tableau", 0)
    log = log.append(events)
    return log, state


def test_append_renumbers_events(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    log = EventLog.begin(state)
    _, events = move(state, "deck", "discard", 1)
    log = log.append(events).append(events)
    assert [event.seq for event in log.events] == [0, 1]
    assert len(log) == 2
    assert [entry["seq"] for entry in log.for_player(0)] == [0, 1]


def test_replay_matches_the_direct_state(table_state, deck6: DeckSpec) -> None:
    log, final = _scripted_log(table_state, deck6)
    assert log.replay(deck6) == final


def test_json_round_trip_is_exact(table_state, deck6: DeckSpec) -> None:
    log, final = _scripted_log(table_state, deck6)
    text = log.to_json()
    restored = EventLog.from_json(text)
    assert restored.to_json() == text
    replayed = restored.replay(deck6)
    assert replayed == final
    assert replayed.zone("hand[0]").visibility == {0: "all", 1: "count"}
    assert replayed.zone("hand[1]").visibility == {1: "all", 0: "count"}
    assert set(replayed.private_reveals) == {1}


def test_replay_without_initial_snapshot(table_state, deck6: DeckSpec) -> None:
    log, final = _scripted_log(table_state, deck6)
    streamed = EventLog(events=log.events)
    replayed = streamed.replay(deck6)
    for zone_id in ("deck", "tableau", "hand[0]"):
        assert replayed.zone(zone_id).cards == final.zone(zone_id).cards
        assert replayed.zone(zone_id).visibility == final.zone(zone_id).visibility
    assert replayed.counters.get("pot") == 7
    assert replayed.face_up == final.face_up
    assert replayed.private_reveals == final.private_reveals


def test_for_player_projection_hides_private_information(table_state, deck6: DeckSpec) -> None:
    log, final = _scripted_log(table_state, deck6)
    peeked = next(iter(final.private_reveals[1]))
    history0 = log.for_player(0)
    history1 = log.for_player(1)
    assert len(history0) == len(log.events) == len(history1)
    peek_view0 = next(entry for entry in history0 if entry["op"] == "peek")
    peek_view1 = next(entry for entry in history1 if entry["op"] == "peek")
    assert peek_view0["cards"] == []
    assert peek_view1["cards"] == [peeked]
    move_view0 = next(entry for entry in history0 if entry["op"] == "move")
    move_view1 = next(entry for entry in history1 if entry["op"] == "move")
    assert len(move_view0["cards"]) == 2
    assert set(move_view1["cards"]) <= {peeked}


def test_event_validation() -> None:
    with pytest.raises(ValueError, match="seq"):
        Event(seq=-1, op="move", zone=None, payload={}, public={}, private={})
    with pytest.raises(ValueError, match="op"):
        Event(seq=0, op="", zone=None, payload={}, public={}, private={})
    event = Event(seq=3, op="move", zone="deck", payload={"a": 1}, public={}, private={1: {"b": 2}})
    assert event.payload["a"] == 1
    assert event.private[1]["b"] == 2


def test_log_version_check() -> None:
    with pytest.raises(ValueError, match="version"):
        EventLog.from_json('{"version": 99, "events": []}')


def test_snapshot_and_delta_helpers(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    snapshot = json.loads(json.dumps(state_snapshot(state)))
    assert state_from_snapshot(deck6, snapshot) == state
    after, _ = move(state, "deck", "discard", 2, face="up")
    delta = state_delta(state, after)
    assert set(delta["zones"]) == {"deck", "discard"}
    assert delta["face_up"] == [4, 5]
    assert "counters" not in delta
    assert apply_delta(state, json.loads(json.dumps(delta))) == after
    assert state_delta(state, state) == {}


def test_replay_of_a_chance_event_does_not_redraw(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    log = EventLog.begin(state)
    state, events = chance(state, [0.2, 0.8], np.random.default_rng(1))
    log = log.append(events)
    chosen = log.events[0].payload["chosen"]
    assert log.replay(deck4) == state
    assert log.events[0].payload["chosen"] == chosen
