"""L2 zones and immutable game state.

Handoff §6.1. A zone has an id, owner, ordering, per-player visibility mask,
and optional capacity. ``State`` is a frozen value object; operations return a
new state and a list of events and never mutate the input.

Invariants enforced by ``State``:

- every zone key matches its zone id;
- every placed instance id is a valid physical card of the deck;
- an instance is in **at most one** zone (no duplicates);
- ``face_up``, ``private_reveals``, and zone owners refer to existing cards,
  zones, and seats;
- a zone never exceeds its capacity.

Visibility is *declared*, not inferred: a zone's ``visibility`` is either one
global level (``"none"``, ``"count"``, ``"top"``, ``"all"``, ``"owner"``) or a
per-player mapping from seat to level. ``gnn_cards.core.visibility`` turns that
declaration into a player's view; nothing here knows how to project.

Example: a two-player table with an eight-card deck:

    deck = load_deck("kuhn3")
    state = empty_state(deck, ["deck", "hand[0]", "hand[1]"], n_players=2)
    state = state.set_zone(
        state.zone("hand[0]").with_visibility({0: "all", 1: "count"})
    )

"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from gnn_cards.api import ZoneId
from gnn_cards.core.deck import DeckSpec

_ORDERINGS = frozenset({"stack", "set", "sequence"})
_VISIBILITY_LEVELS = frozenset({"none", "count", "top", "all", "owner"})
_TAKE_WHERE = frozenset({"top", "bottom", "index", "card"})


def _freeze_visibility(spec: Mapping[int, str] | str) -> Mapping[int, str] | str:
    if isinstance(spec, str):
        if spec not in _VISIBILITY_LEVELS:
            raise ValueError(f"unsupported visibility level: {spec!r}")
        return spec
    if not isinstance(spec, Mapping):
        raise ValueError("visibility must be a level string or a player-to-level mapping")
    levels: dict[int, str] = {}
    for player, level in spec.items():
        if isinstance(player, bool) or not isinstance(player, int) or player < 0:
            raise ValueError(f"visibility key {player!r} is not a player index")
        if level not in _VISIBILITY_LEVELS:
            raise ValueError(f"unsupported visibility level: {level!r}")
        levels[int(player)] = str(level)
    return MappingProxyType(levels)


@dataclass(frozen=True, slots=True)
class Zone:
    """One zone of cards.

    ``cards`` holds physical card instance ids. For a ``stack`` the top is the
    last element; for a ``set`` order is irrelevant; for a ``sequence`` the
    order is presentation-relevant but carries no information either.
    """

    id: ZoneId
    owner: int | None = None
    ordering: str = "stack"
    visibility: Mapping[int, str] | str = "none"
    cards: tuple[int, ...] = ()
    capacity: int | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("zone id must not be empty")
        if self.owner is not None and (
            isinstance(self.owner, bool) or not isinstance(self.owner, int) or self.owner < 0
        ):
            raise ValueError(f"owner must be a non-negative player index, got {self.owner!r}")
        if self.ordering not in _ORDERINGS:
            raise ValueError(f"unsupported ordering: {self.ordering!r}")
        if self.capacity is not None and (
            isinstance(self.capacity, bool)
            or not isinstance(self.capacity, int)
            or self.capacity < 0
        ):
            raise ValueError("capacity must be a non-negative int")
        cards = tuple(self.cards)
        if len(set(cards)) != len(cards):
            raise ValueError(f"zone {self.id!r} holds duplicate card instances")
        for card in cards:
            if isinstance(card, bool) or not isinstance(card, int) or card < 0:
                raise ValueError(f"card instance {card!r} is not a non-negative int")
        if self.capacity is not None and len(cards) > self.capacity:
            raise ValueError("zone exceeds capacity")
        object.__setattr__(self, "cards", cards)
        object.__setattr__(self, "visibility", _freeze_visibility(self.visibility))

    @property
    def count(self) -> int:
        """Number of cards in the zone."""
        return len(self.cards)

    @property
    def top(self) -> int | None:
        """The top card of a stack (last element), or ``None`` when empty."""
        return self.cards[-1] if self.cards else None

    @property
    def bottom(self) -> int | None:
        """The bottom card of a stack (first element), or ``None`` when empty."""
        return self.cards[0] if self.cards else None

    def with_cards(self, cards: Sequence[int]) -> Zone:
        """Return a copy of this zone holding ``cards``."""
        return replace(self, cards=tuple(cards))

    def with_visibility(self, visibility: Mapping[int, str] | str) -> Zone:
        """Return a copy of this zone with a new visibility declaration."""
        return replace(self, visibility=visibility)

    def with_owner(self, owner: int | None) -> Zone:
        """Return a copy of this zone assigned to ``owner``."""
        return replace(self, owner=owner)

    def with_ordering(self, ordering: str) -> Zone:
        """Return a copy of this zone with a new ordering."""
        return replace(self, ordering=ordering)

    def take(
        self,
        n: int,
        where: str = "top",
        *,
        index: int | None = None,
        card: int | None = None,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Split the zone into ``(taken, remaining)`` without mutating it.

        ``where`` is ``"top"`` (last element), ``"bottom"`` (first element),
        ``"index"`` (the card at ``index``), or ``"card"`` (the instance id
        ``card``). ``index`` and ``card`` take exactly one card.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative int")
        if where not in _TAKE_WHERE:
            raise ValueError(f"unsupported where: {where!r}")
        cards = self.cards
        if where == "top":
            if n > len(cards):
                raise ValueError(f"cannot take {n} cards from a zone with {len(cards)}")
            if n == 0:
                return (), cards
            return cards[len(cards) - n :], cards[: len(cards) - n]
        if where == "bottom":
            if n > len(cards):
                raise ValueError(f"cannot take {n} cards from a zone with {len(cards)}")
            return cards[:n], cards[n:]
        if n != 1:
            raise ValueError(f"where={where!r} takes exactly one card, got n={n}")
        if where == "index":
            if index is None:
                raise ValueError("where='index' requires index=<int>")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ValueError("index must be an int")
            if not -len(cards) <= index < len(cards):
                raise ValueError(f"index {index} is outside a zone with {len(cards)} cards")
            position = index % len(cards)
            return (cards[position],), cards[:position] + cards[position + 1 :]
        if card is None:
            raise ValueError("where='card' requires card=<instance id>")
        if card not in cards:
            raise ValueError(f"card {card!r} is not in zone {self.id!r}")
        position = cards.index(card)
        return (card,), cards[:position] + cards[position + 1 :]


@dataclass(frozen=True, slots=True)
class Counters:
    """Non-card counters in the same state as zones (chips, pot, score, hints)."""

    values: Mapping[str, int] = field(default_factory=lambda: dict[str, int]())

    def __post_init__(self) -> None:
        values: dict[str, int] = {}
        for name, value in self.values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("counter names must be non-empty strings")
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"counter {name!r} must be an int, got {value!r}")
            values[name] = int(value)
        object.__setattr__(self, "values", MappingProxyType(values))

    def get(self, name: str, default: int = 0) -> int:
        """Return the value of ``name`` or ``default``."""
        return int(self.values.get(name, default))

    def add(self, name: str, delta: int) -> Counters:
        """Return a new counter set with ``delta`` added to ``name``."""
        if not isinstance(name, str) or not name:
            raise ValueError("counter name must be a non-empty string")
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValueError("delta must be an int")
        values = dict(self.values)
        values[name] = values.get(name, 0) + int(delta)
        return Counters(values=values)


@dataclass(frozen=True, slots=True)
class State:
    """Immutable game state: a deck, zones, counters, and revealed instances.

    ``face_up`` holds instances currently on public display; a card that is
    covered again (moved ``face="down"``) leaves the set. ``private_reveals``
    maps a player to the instances they have privately seen (``peek`` and
    private ``reveal``). ``n_players`` is the number of seats; zero means "not
    specified", which loosens seat validation and makes
    ``visibility.public_instances`` fall back to global zone levels.
    """

    deck: DeckSpec
    zones: Mapping[ZoneId, Zone]
    counters: Counters = field(default_factory=Counters)
    face_up: frozenset[int] = frozenset()
    n_players: int = 0
    private_reveals: Mapping[int, frozenset[int]] = field(
        default_factory=lambda: MappingProxyType(dict[int, frozenset[int]]())
    )

    def __post_init__(self) -> None:
        if isinstance(self.n_players, bool) or not isinstance(self.n_players, int):
            raise ValueError("n_players must be an int")
        if self.n_players < 0:
            raise ValueError("n_players must be non-negative")
        zones: dict[ZoneId, Zone] = {}
        for key, zone in self.zones.items():
            if key != zone.id:
                raise ValueError(f"zone key {key!r} does not match its id {zone.id!r}")
            zones[str(key)] = zone
        seen: dict[int, ZoneId] = {}
        for zone in zones.values():
            if self.n_players and zone.owner is not None and not 0 <= zone.owner < self.n_players:
                raise ValueError(f"zone {zone.id!r} owner {zone.owner} is not a seat")
            for card in zone.cards:
                if not self.deck.is_instance(card):
                    raise ValueError(f"card instance {card} is not a card of this deck")
                if card in seen:
                    raise ValueError(
                        f"card instance {card} appears in zones {seen[card]!r} and {zone.id!r}"
                    )
                seen[card] = zone.id
        face_up = frozenset(int(card) for card in self.face_up)
        for card in face_up:
            if card not in seen:
                raise ValueError(f"face_up card {card} is not in any zone")
        reveals: dict[int, frozenset[int]] = {}
        for player, cards in self.private_reveals.items():
            if isinstance(player, bool) or not isinstance(player, int) or player < 0:
                raise ValueError(f"private_reveals key {player!r} is not a player index")
            if self.n_players and player >= self.n_players:
                raise ValueError(f"player {player} is not a seat (n_players={self.n_players})")
            known = frozenset(int(card) for card in cards)
            for card in known:
                if card not in seen:
                    raise ValueError(f"privately revealed card {card} is not in any zone")
            reveals[int(player)] = known
        object.__setattr__(self, "zones", MappingProxyType(zones))
        object.__setattr__(self, "face_up", face_up)
        object.__setattr__(self, "private_reveals", MappingProxyType(reveals))

    # -- lookups ------------------------------------------------------------

    def zone(self, zone_id: ZoneId) -> Zone:
        """Return the named zone or raise ``KeyError``."""
        try:
            return self.zones[zone_id]
        except KeyError as exc:
            raise KeyError(f"unknown zone {zone_id!r}") from exc

    def has_zone(self, zone_id: ZoneId) -> bool:
        """Return whether ``zone_id`` exists in this state."""
        return zone_id in self.zones

    def card_owner(self, instance_id: int) -> ZoneId | None:
        """Return the zone currently holding ``instance_id``, if any."""
        for zone in self.zones.values():
            if instance_id in zone.cards:
                return zone.id
        return None

    def placed_instances(self) -> tuple[int, ...]:
        """Return every placed instance id, sorted ascending."""
        placed: list[int] = []
        for zone in self.zones.values():
            placed.extend(zone.cards)
        placed.sort()
        return tuple(placed)

    def unplaced_instances(self) -> tuple[int, ...]:
        """Return deck instances that are in no zone.

        Walks the deck's own ``instances()``, so sparse instance ids (``uno108``,
        ``hanabi50``) are neither missed nor invented.
        """
        placed = set(self.placed_instances())
        return tuple(card for card in self.deck.instances() if card not in placed)

    def add_counter(self, name: str, delta: int) -> State:
        """Return a state with ``delta`` added to counter ``name``."""
        return self.with_counters(self.counters.add(name, delta))

    # -- pure updates -------------------------------------------------------

    def set_zone(self, zone: Zone) -> State:
        """Return a state with ``zone`` added or replaced."""
        zones = dict(self.zones)
        zones[zone.id] = zone
        return replace(self, zones=zones)

    def update_zones(self, zones: Mapping[ZoneId, Zone]) -> State:
        """Return a state with several zones replaced at once."""
        merged = dict(self.zones)
        merged.update(zones)
        return replace(self, zones=merged)

    def with_counters(self, counters: Counters) -> State:
        """Return a state with a new counter set."""
        return replace(self, counters=counters)

    def with_face_up(self, face_up: frozenset[int]) -> State:
        """Return a state with a new public face-up set."""
        return replace(self, face_up=face_up)

    def with_private_reveals(self, reveals: Mapping[int, frozenset[int]]) -> State:
        """Return a state with new per-player private reveals."""
        return replace(self, private_reveals=reveals)

    def with_n_players(self, n_players: int) -> State:
        """Return a state with a new seat count."""
        return replace(self, n_players=n_players)

    def reveal_to(self, player: int, cards: frozenset[int]) -> State:
        """Return a state where ``player`` privately knows ``cards``."""
        reveals = dict(self.private_reveals)
        reveals[player] = reveals.get(player, frozenset()) | cards
        return replace(self, private_reveals=reveals)


def empty_state(deck: DeckSpec, zone_ids: Sequence[ZoneId], *, n_players: int = 0) -> State:
    """Return a state with empty zones named by ``zone_ids``.

    Every zone starts as an empty ``stack`` with visibility ``none``. Games and
    tests adjust ownership, ordering, and visibility afterwards.
    """
    zones: dict[ZoneId, Zone] = {}
    for zone_id in zone_ids:
        if zone_id in zones:
            raise ValueError(f"duplicate zone id {zone_id!r}")
        zones[zone_id] = Zone(id=zone_id)
    return State(deck=deck, zones=zones, n_players=n_players)
