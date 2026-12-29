"""L2 visibility levels and observation projections.

Handoff §6.1. A zone's visibility is a per-player mask: none, count, top, all,
or owner. An observation is the projection of the event log and state for one
player; hidden-state leaks are correctness bugs.

Level semantics (declared on the zone, interpreted here):

- ``all``: every seat sees the full contents.
- ``top``: every seat sees the top card (last element of a stack) plus the count.
- ``count``: every seat sees the count, no cards.
- ``owner``: the owner sees the full contents; every other seat sees the count.
- ``none``: nobody sees the count or the contents.

A zone's declaration is either one global level or a mapping from seat to level;
seats missing from a mapping default to ``none``. Cards in ``State.face_up``
are on public display and are visible to every seat wherever they are; cards in
``State.private_reveals[player]`` were privately shown to that seat (a ``peek``
or a ``reveal`` to a subset of seats).

Projections:

- ``visible_view(state, player)`` is one seat's view: zone metadata, counts,
  the cards that seat can enumerate, and the counters.
- ``public_view(state)`` is the subset every seat sees at once.
- ``known_instances`` / ``unknown_instances`` split the placed instances by
  whether a seat knows the card's identity; ``unknown_instances`` is the
  information-set complement the AIF lane conditions on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from gnn_cards.api import ZoneId
from gnn_cards.core.zones import State, Zone


class VisibilityLevel(StrEnum):
    """The amount of a zone a player may see."""

    NONE = "none"
    COUNT = "count"
    TOP = "top"
    ALL = "all"
    OWNER = "owner"


@dataclass(frozen=True, slots=True)
class VisibilityMask:
    """A per-player visibility assignment with a default for unlisted seats.

    A global zone level (``zone.visibility == "count"``) is represented as an
    empty ``levels`` mapping plus ``default=count``; a per-player mapping keeps
    the default at ``none``.
    """

    levels: Mapping[int, VisibilityLevel]
    default: VisibilityLevel = VisibilityLevel.NONE

    def __post_init__(self) -> None:
        levels: dict[int, VisibilityLevel] = {}
        for player, level in self.levels.items():
            if isinstance(player, bool) or not isinstance(player, int) or player < 0:
                raise ValueError(f"visibility key {player!r} is not a player index")
            levels[int(player)] = VisibilityLevel(level)
        object.__setattr__(self, "levels", MappingProxyType(levels))
        object.__setattr__(self, "default", VisibilityLevel(self.default))

    def level_for(self, player: int) -> VisibilityLevel:
        """Return the level for ``player``; default to the mask's default."""
        return self.levels.get(player, self.default)

    def with_player(self, player: int, level: VisibilityLevel) -> VisibilityMask:
        """Return a new mask with ``player`` set to ``level``."""
        levels = dict(self.levels)
        levels[player] = VisibilityLevel(level)
        return VisibilityMask(levels=levels, default=self.default)

    @classmethod
    def from_spec(cls, spec: Mapping[int, str] | str) -> VisibilityMask:
        """Build a mask from a zone's visibility declaration."""
        if isinstance(spec, str):
            return cls(levels={}, default=VisibilityLevel(spec))
        return cls(levels={int(player): VisibilityLevel(level) for player, level in spec.items()})


def level_for_zone(zone: Zone, player: int) -> VisibilityLevel:
    """Return ``player``'s visibility level for ``zone``."""
    return VisibilityMask.from_spec(zone.visibility).level_for(player)


def _effective_level(zone: Zone, player: int, level: VisibilityLevel) -> VisibilityLevel:
    """Resolve an owner grant without changing the declared level in the view."""
    if level is VisibilityLevel.OWNER:
        return VisibilityLevel.ALL if zone.owner == player else VisibilityLevel.COUNT
    return level


def visible_instances(state: State, zone_id: ZoneId, player: int) -> tuple[int, ...]:
    """Return the zone's instance ids that ``player`` can enumerate, in zone order."""
    zone = state.zone(zone_id)
    level = _effective_level(zone, player, level_for_zone(zone, player))
    if level is VisibilityLevel.ALL:
        return zone.cards
    known = state.face_up | state.private_reveals.get(player, frozenset())
    if level is VisibilityLevel.TOP and zone.top is not None:
        known = known | {zone.top}
    return tuple(card for card in zone.cards if card in known)


def visible_count(state: State, zone_id: ZoneId, player: int) -> int | None:
    """Return the number of cards ``player`` knows the zone holds, or ``None``."""
    zone = state.zone(zone_id)
    level = level_for_zone(zone, player)
    if level is VisibilityLevel.NONE:
        return None
    return zone.count


def public_instances(state: State, zone_id: ZoneId) -> tuple[int, ...]:
    """Return cards shared by zone grants or face up, in zone order."""
    zone = state.zone(zone_id)
    spec = zone.visibility
    if isinstance(spec, str):
        # A global owner grant can cover every seat only at a one-seat table.
        level = VisibilityLevel(spec)
        levels = {_effective_level(zone, 0, level) if state.n_players == 1 else level}
    else:
        mask = VisibilityMask.from_spec(spec)
        levels = {
            _effective_level(zone, player, mask.level_for(player))
            for player in range(state.n_players)
        }
    if levels == {VisibilityLevel.ALL}:
        return zone.cards
    # An unspecified seat count cannot make a per-seat mapping public.
    top = zone.top if levels and levels <= {VisibilityLevel.ALL, VisibilityLevel.TOP} else None
    return tuple(card for card in zone.cards if card == top or card in state.face_up)


def known_instances(state: State, player: int) -> frozenset[int]:
    """Return the placed instances whose identity ``player`` currently knows."""
    known: set[int] = set()
    for zone_id in state.zones:
        known.update(visible_instances(state, zone_id, player))
    known |= state.face_up
    known |= state.private_reveals.get(player, frozenset())
    return frozenset(known)


def unknown_instances(state: State, player: int) -> frozenset[int]:
    """Return the placed instances ``player`` cannot identify."""
    return frozenset(state.placed_instances()) - known_instances(state, player)


def visible_view(state: State, player: int) -> Mapping[str, Any]:
    """Project ``state`` into the information set available to ``player``."""
    if player < 0 or (state.n_players and player >= state.n_players):
        raise ValueError(f"player {player} is not a seat (n_players={state.n_players})")
    zones: dict[str, Any] = {}
    for zone_id, zone in state.zones.items():
        level = level_for_zone(zone, player)
        known = visible_instances(state, zone_id, player)
        sees_all = _effective_level(zone, player, level) is VisibilityLevel.ALL
        zones[zone_id] = MappingProxyType(
            {
                "owner": zone.owner,
                "ordering": zone.ordering,
                "level": str(level),
                "count": visible_count(state, zone_id, player),
                "cards": known if sees_all else None,
                "known": known,
            }
        )
    return MappingProxyType(
        {
            "player": player,
            "n_players": state.n_players,
            "zones": MappingProxyType(zones),
            "counters": MappingProxyType(dict(state.counters.values)),
            "face_up": tuple(sorted(state.face_up)),
            "known": tuple(sorted(known_instances(state, player))),
        }
    )


def public_view(state: State) -> Mapping[str, Any]:
    """Project ``state`` to what every seat sees at once (the public view)."""
    zones: dict[str, Any] = {}
    for zone_id, zone in state.zones.items():
        zones[zone_id] = MappingProxyType(
            {
                "owner": zone.owner,
                "ordering": zone.ordering,
                "cards": public_instances(state, zone_id),
            }
        )
    return MappingProxyType(
        {
            "zones": MappingProxyType(zones),
            "counters": MappingProxyType(dict(state.counters.values)),
            "face_up": tuple(sorted(state.face_up)),
        }
    )
