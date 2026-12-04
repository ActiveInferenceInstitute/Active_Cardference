"""L2 event log, state deltas, and replay.

Handoff §6.2. Every operation returns events carrying a full replay payload and
public/private projections. The log is the transcript; an observation is the
projection of the log for one player. Replay must reconstruct the same state
without hidden randomness.

Replay model: each event carries a ``delta`` — the after-image of every zone,
counter set, face-up set, and private-reveal map that changed. ``replay`` folds
those deltas over a starting state, so replay depends only on logged data and
never re-draws a shuffle. ``EventLog.begin(state)`` records the initial
snapshot, making a log self-contained; a log without one can still be replayed
onto any state with the same zone ids (useful for streaming logs).

The initial snapshot and every delta are JSON-safe: seat keys are written as
strings and restored to ``int`` on load, card lists are plain integer lists,
and zone metadata is explicit.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from gnn_cards.api import ZoneId
from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.zones import Counters, State, Zone

LOG_VERSION = 1


@dataclass(frozen=True, slots=True)
class Event:
    """One logged event.

    ``payload`` is the full replay detail (including the ``delta``).
    ``public`` is the projection every player sees. ``private`` maps player ids
    to their private projections. ``seq`` is assigned by ``EventLog.append``.
    """

    seq: int
    op: str
    zone: ZoneId | None
    payload: Mapping[str, Any]
    public: Mapping[str, Any]
    private: Mapping[int, Mapping[str, Any]]

    def __post_init__(self) -> None:
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError(f"seq must be a non-negative int, got {self.seq!r}")
        if not self.op:
            raise ValueError("event op must not be empty")
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "public", MappingProxyType(dict(self.public)))
        object.__setattr__(
            self,
            "private",
            MappingProxyType(
                {int(player): MappingProxyType(dict(body)) for player, body in self.private.items()}
            ),
        )

    def projection(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Copy a projected body so recipients cannot alter the log or each other."""
        return {"seq": self.seq, "op": self.op, "zone": self.zone, **deepcopy(dict(body))}


@dataclass(frozen=True, slots=True)
class EventLog:
    """An append-only sequence of events plus an optional initial snapshot."""

    events: tuple[Event, ...] = ()
    initial: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "events", tuple(self.events))
        if self.initial is not None:
            object.__setattr__(self, "initial", MappingProxyType(dict(self.initial)))

    def __len__(self) -> int:
        return len(self.events)

    @classmethod
    def begin(cls, state: State) -> EventLog:
        """Return an empty log whose snapshot reproduces ``state`` on replay."""
        return cls(events=(), initial=state_snapshot(state))

    def append(self, events: Sequence[Event]) -> EventLog:
        """Return a new log with ``events`` appended and renumbered."""
        start = len(self.events)
        ordered = tuple(replace(event, seq=start + index) for index, event in enumerate(events))
        return EventLog(events=self.events + ordered, initial=self.initial)

    def for_player(self, player: int) -> tuple[Mapping[str, Any], ...]:
        """Return the observation history ``player`` receives from this log.

        Each entry merges the event's public projection with that player's
        private projection; hidden information never reaches another seat.
        """
        history: list[Mapping[str, Any]] = []
        for event in self.events:
            private = event.private.get(player, {})
            body = {**event.public, **private}
            # Core operations publish disjoint lists of public and private cards.
            # A seat that can see both groups retains both in its history.
            public_cards = event.public.get("cards")
            private_cards = private.get("cards")
            if isinstance(public_cards, list) and isinstance(private_cards, list):
                cards = [*public_cards, *private_cards]
                if all(isinstance(card, int) for card in cards):
                    body["cards"] = sorted(set(cards))
            history.append(MappingProxyType(event.projection(body)))
        return tuple(history)

    def to_json(self) -> str:
        """Serialize the log to JSON (stable key order)."""
        initial = None if self.initial is None else dict(self.initial)
        document = {
            "version": LOG_VERSION,
            "initial": initial,
            "events": [
                {
                    "seq": event.seq,
                    "op": event.op,
                    "zone": event.zone,
                    "payload": dict(event.payload),
                    "public": dict(event.public),
                    "private": {
                        str(player): dict(body) for player, body in sorted(event.private.items())
                    },
                }
                for event in self.events
            ],
        }
        return json.dumps(document, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> EventLog:
        """Deserialize a log from JSON."""
        document = json.loads(text)
        if not isinstance(document, Mapping) or document.get("version") != LOG_VERSION:
            raise ValueError(f"unsupported event log version: {document.get('version')!r}")
        events = tuple(
            Event(
                seq=int(entry["seq"]),
                op=str(entry["op"]),
                zone=None if entry.get("zone") is None else str(entry["zone"]),
                payload=entry["payload"],
                public=entry["public"],
                private={int(player): body for player, body in entry["private"].items()},
            )
            for entry in document["events"]
        )
        return cls(events=events, initial=document.get("initial"))

    def replay(self, deck: DeckSpec) -> State:
        """Reconstruct the final state from the snapshot and the logged deltas."""
        if self.initial is not None:
            state = state_from_snapshot(deck, self.initial)
        else:
            state = State(deck=deck, zones=MappingProxyType(dict[str, Zone]()))
        for event in self.events:
            delta = event.payload.get("delta")
            if delta:
                state = apply_delta(state, delta)
        return state


def zone_image(zone: Zone) -> dict[str, Any]:
    """Return the JSON-safe after-image of ``zone``."""
    visibility: str | dict[str, str]
    if isinstance(zone.visibility, str):
        visibility = zone.visibility
    else:
        visibility = {str(player): level for player, level in sorted(zone.visibility.items())}
    return {
        "owner": zone.owner,
        "ordering": zone.ordering,
        "visibility": visibility,
        "capacity": zone.capacity,
        "cards": list(zone.cards),
    }


def zone_from_image(zone_id: ZoneId, image: Mapping[str, Any]) -> Zone:
    """Rebuild a zone from ``zone_image`` output."""
    raw_visibility = image["visibility"]
    visibility: Mapping[int, str] | str
    if isinstance(raw_visibility, Mapping):
        visibility = {int(player): str(level) for player, level in raw_visibility.items()}
    else:
        visibility = str(raw_visibility)
    return Zone(
        id=zone_id,
        owner=image.get("owner"),
        ordering=str(image.get("ordering", "stack")),
        visibility=visibility,
        cards=tuple(int(card) for card in image.get("cards", ())),
        capacity=image.get("capacity"),
    )


def state_snapshot(state: State) -> dict[str, Any]:
    """Return a JSON-safe snapshot that reproduces ``state``."""
    return {
        "zones": {zone_id: zone_image(zone) for zone_id, zone in state.zones.items()},
        "counters": dict(state.counters.values),
        "face_up": sorted(state.face_up),
        "n_players": state.n_players,
        "private_reveals": {
            str(player): sorted(cards) for player, cards in sorted(state.private_reveals.items())
        },
    }


def state_from_snapshot(deck: DeckSpec, snapshot: Mapping[str, Any]) -> State:
    """Rebuild a state from ``state_snapshot`` output."""
    zones = {
        str(zone_id): zone_from_image(str(zone_id), image)
        for zone_id, image in snapshot.get("zones", {}).items()
    }
    counters = Counters(
        values={str(name): int(value) for name, value in snapshot.get("counters", {}).items()}
    )
    reveals = {
        int(player): frozenset(int(card) for card in cards)
        for player, cards in snapshot.get("private_reveals", {}).items()
    }
    return State(
        deck=deck,
        zones=zones,
        counters=counters,
        face_up=frozenset(int(card) for card in snapshot.get("face_up", ())),
        n_players=int(snapshot.get("n_players", 0)),
        private_reveals=reveals,
    )


def state_delta(before: State, after: State) -> dict[str, Any]:
    """Return the after-image of every part of ``after`` that differs from ``before``."""
    zones: dict[str, Any] = {}
    for zone_id, zone in after.zones.items():
        previous = before.zones.get(zone_id)
        if previous is None or zone_image(previous) != zone_image(zone):
            zones[zone_id] = zone_image(zone)
    delta: dict[str, Any] = {}
    if zones:
        delta["zones"] = zones
    if dict(after.counters.values) != dict(before.counters.values):
        delta["counters"] = dict(after.counters.values)
    if after.face_up != before.face_up:
        delta["face_up"] = sorted(after.face_up)
    if dict(after.private_reveals) != dict(before.private_reveals):
        delta["private_reveals"] = {
            str(player): sorted(cards) for player, cards in sorted(after.private_reveals.items())
        }
    return delta


def apply_delta(state: State, delta: Mapping[str, Any]) -> State:
    """Apply one ``state_delta`` to ``state`` and return the new state."""
    if not delta:
        return state
    zones = dict(state.zones)
    for zone_id, image in delta.get("zones", {}).items():
        zones[str(zone_id)] = zone_from_image(str(zone_id), image)
    counters = state.counters
    if "counters" in delta:
        counters = Counters(
            values={str(name): int(value) for name, value in delta["counters"].items()}
        )
    face_up = (
        state.face_up
        if "face_up" not in delta
        else frozenset(int(card) for card in delta["face_up"])
    )
    reveals = state.private_reveals
    if "private_reveals" in delta:
        reveals = {
            int(player): frozenset(int(card) for card in cards)
            for player, cards in delta["private_reveals"].items()
        }
    return State(
        deck=state.deck,
        zones=zones,
        counters=counters,
        face_up=face_up,
        n_players=state.n_players,
        private_reveals=reveals,
    )
