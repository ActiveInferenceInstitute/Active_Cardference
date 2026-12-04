"""L2 primitive operations as pure transitions.

Handoff §6.2. Every operation returns ``(state', events)`` and never mutates the
input state. ``deal``, ``draw``, ``burn``, ``discard``, and ``play`` are thin
aliases for ``move``. The event payload carries the after-image delta needed
for exact replay; the public and private projections are the observation views
(:meth:`gnn_cards.core.log.EventLog.for_player`).

Shuffle methods
---------------

``shuffle`` accepts ``"uniform"`` (Fisher-Yates), ``"riffle_gsr"``,
``"overhand"``, ``"csm"``, and ``"none"``, each with an optional integer
parameter after a colon (``"riffle_gsr:3"``, ``"overhand:5"``, ``"csm:2"``) for
passes, packets, or rounds. Every method except ``"none"`` requires an RNG; the
engine never draws from hidden global randomness.

Eager versus lazy dealing
-------------------------

``move``/``deal`` materialize the current order, so eager shuffling plus these
operations gives every compared agent the same card order for a given deal seed
(common random numbers). ``deal_lazy`` samples the next card from the remainder
at draw time; it is statistically identical but breaks CRN across agents that
draw different numbers of cards, so it is for validation and throughput runs
only (handoff §6.4). ``DealMode`` names the two modes for callers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

import numpy as np

from gnn_cards.api import CardRef, Players, ZoneId
from gnn_cards.core.log import Event, state_delta
from gnn_cards.core.rng import bounded_below, csm, fisher_yates, overhand, riffle_gsr
from gnn_cards.core.visibility import public_instances, visible_instances
from gnn_cards.core.zones import State

SHUFFLE_METHODS = frozenset({"uniform", "riffle_gsr", "overhand", "csm", "none"})
MOVE_WHERE = frozenset({"top", "bottom", "index", "card"})
_FACE = frozenset({"up", "down"})


class DealMode(StrEnum):
    """Dealing strategy; benchmark mode requires ``eager`` (handoff §6.4)."""

    EAGER = "eager"
    LAZY = "lazy"


def _parse_method(text: str) -> tuple[str, int | None]:
    name, _, parameter = str(text).partition(":")
    name = name.strip()
    if name not in SHUFFLE_METHODS:
        raise ValueError(f"unsupported shuffle method {text!r}")
    parameter = parameter.strip()
    if not parameter:
        return name, None
    if not parameter.isdigit() or int(parameter) < 1:
        raise ValueError(f"shuffle parameter must be a positive int, got {parameter!r}")
    return name, int(parameter)


def _players(players: Players | int) -> frozenset[int]:
    values = frozenset({players}) if isinstance(players, int) else frozenset(players)
    if not values:
        raise ValueError("at least one player is required")
    for player in values:
        if isinstance(player, bool) or not isinstance(player, int) or player < 0:
            raise ValueError(f"invalid player index {player!r}")
    return frozenset(int(player) for player in values)


def _require_card(state: State, card: CardRef) -> int:
    if isinstance(card, bool) or not isinstance(card, int):
        raise ValueError(f"card reference {card!r} must be an int instance id")
    if not state.deck.is_instance(card):
        raise ValueError(f"card instance {card} is not a card of this deck")
    if state.card_owner(card) is None:
        raise ValueError(f"card instance {card} is in no zone")
    return card


def _apply_face(state: State, cards: Sequence[int], face: str) -> State:
    if face not in _FACE:
        raise ValueError(f"face must be 'up' or 'down', got {face!r}")
    if face == "up":
        return state.with_face_up(state.face_up | set(cards))
    return state.with_face_up(state.face_up - set(cards))


def _notes(
    state: State, zones: Sequence[ZoneId | None]
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Return (public cards, per-player private cards) for the touched zones."""
    public: list[int] = []
    private: dict[int, list[int]] = {}
    for zone_id in zones:
        if zone_id is None or not state.has_zone(zone_id):
            continue
        seen_public = set(public_instances(state, zone_id))
        public.extend(seen_public)
        for player in range(state.n_players):
            for card in visible_instances(state, zone_id, player):
                if card not in seen_public:
                    private.setdefault(player, []).append(card)
    return (
        {"cards": sorted(set(public))},
        {player: {"cards": sorted(set(cards))} for player, cards in private.items()},
    )


def _transition(
    before: State,
    after: State,
    op: str,
    zone: ZoneId | None,
    *,
    zones: Sequence[ZoneId | None] = (),
    payload: Mapping[str, Any] | None = None,
) -> tuple[State, list[Event]]:
    public, private = _notes(after, zones)
    body: dict[str, Any] = {"delta": state_delta(before, after)}
    if payload:
        body.update(payload)
    event = Event(seq=0, op=op, zone=zone, payload=body, public=public, private=private)
    return after, [event]


def shuffle(
    state: State,
    zone: ZoneId,
    method: str = "uniform",
    rng: np.random.Generator | None = None,
) -> tuple[State, list[Event]]:
    """Shuffle ``zone`` in the returned state (never in place).

    ``method`` is one of :data:`SHUFFLE_METHODS`, optionally with an integer
    parameter after a colon. ``"none"`` is a logged no-op; every other method
    requires ``rng``.
    """
    target = state.zone(zone)
    name, parameter = _parse_method(method)
    cards = list(target.cards)
    if name != "none":
        if rng is None:
            raise ValueError("shuffle requires an rng unless method is 'none'")
        if name == "uniform":
            cards = list(fisher_yates(cards, rng))
        elif name == "riffle_gsr":
            cards = list(riffle_gsr(cards, rng, passes=parameter or 1))
        elif name == "overhand":
            cards = list(overhand(cards, rng, packets=parameter or 4))
        else:
            cards = list(csm(cards, rng, rounds=parameter or 1))
    after = state.set_zone(target.with_cards(cards))
    return _transition(
        before=state,
        after=after,
        op="shuffle",
        zone=zone,
        zones=(zone,),
        payload={"method": method},
    )


def cut(
    state: State,
    zone: ZoneId,
    position: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[State, list[Event]]:
    """Cut ``zone`` at ``position``, or at a uniform random position."""
    target = state.zone(zone)
    size = len(target.cards)
    if position is None:
        if rng is None:
            raise ValueError("a random cut requires an rng")
        position = bounded_below(rng, size + 1)
    if isinstance(position, bool) or not isinstance(position, int):
        raise ValueError("position must be an int")
    if not 0 <= position <= size:
        raise ValueError(f"position {position} is outside [0, {size}]")
    after = state.set_zone(target.with_cards(target.cards[position:] + target.cards[:position]))
    return _transition(
        before=state,
        after=after,
        op="cut",
        zone=zone,
        zones=(zone,),
        payload={"position": position},
    )


def move(
    state: State,
    src: ZoneId,
    dst: ZoneId,
    n: int = 1,
    *,
    where: str = "top",
    face: str = "down",
    index: int | None = None,
    card: int | None = None,
) -> tuple[State, list[Event]]:
    """Move ``n`` cards from ``src`` to ``dst``.

    ``where`` is ``"top"``, ``"bottom"``, ``"index"`` (with ``index=<int>``), or
    ``"card"`` (with ``card=<instance id>``); the last two move exactly one
    card. ``face="up"`` puts the moved cards on public display, ``face="down"``
    covers them again.
    """
    if src == dst:
        raise ValueError("move needs distinct source and destination zones")
    source, destination = state.zone(src), state.zone(dst)
    taken, remaining = source.take(n, where=where, index=index, card=card)
    if destination.capacity is not None and destination.count + len(taken) > destination.capacity:
        raise ValueError(f"zone {dst!r} would exceed its capacity")
    after = state.update_zones(
        {
            src: source.with_cards(remaining),
            dst: destination.with_cards(destination.cards + taken),
        }
    )
    after = _apply_face(after, taken, face)
    return _transition(
        before=state,
        after=after,
        op="move",
        zone=src,
        zones=(src, dst),
        payload={"src": src, "dst": dst, "n": len(taken), "where": where, "face": face},
    )


def deal(
    state: State, src: ZoneId, dst: ZoneId, n: int = 1, *, face: str = "down"
) -> tuple[State, list[Event]]:
    """Alias for :func:`move` taking from the top (handoff §6.2)."""
    return move(state, src, dst, n, where="top", face=face)


def draw(
    state: State, src: ZoneId, dst: ZoneId, n: int = 1, *, face: str = "down"
) -> tuple[State, list[Event]]:
    """Alias for :func:`move` taking from the top (handoff §6.2)."""
    return move(state, src, dst, n, where="top", face=face)


def burn(
    state: State, src: ZoneId, dst: ZoneId, n: int = 1, *, face: str = "down"
) -> tuple[State, list[Event]]:
    """Alias for :func:`move` taking from the top, face down by default."""
    return move(state, src, dst, n, where="top", face=face)


def discard(
    state: State, src: ZoneId, dst: ZoneId, n: int = 1, *, face: str = "up"
) -> tuple[State, list[Event]]:
    """Alias for :func:`move` taking from the top, face up by default."""
    return move(state, src, dst, n, where="top", face=face)


def play(
    state: State, src: ZoneId, dst: ZoneId, n: int = 1, *, face: str = "up"
) -> tuple[State, list[Event]]:
    """Alias for :func:`move` taking from the top, face up by default."""
    return move(state, src, dst, n, where="top", face=face)


def reveal(
    state: State, target: CardRef | ZoneId, to: Players
) -> tuple[State, list[Event]]:
    """Change visibility only.

    A zone id as ``target`` sets that zone's visibility to ``all`` for the
    given players. A card instance as ``target`` records the instance as
    publicly face up when every seat is covered, and as a private reveal
    otherwise.
    """
    players = _players(to)
    if state.n_players and max(players) >= state.n_players:
        raise ValueError(f"player {max(players)} is not a seat (n_players={state.n_players})")
    if isinstance(target, str):
        zone = state.zone(target)
        levels: dict[int, str] = {}
        if isinstance(zone.visibility, Mapping):
            levels = {int(player): str(level) for player, level in zone.visibility.items()}
        elif state.n_players:
            levels = {player: str(zone.visibility) for player in range(state.n_players)}
        for player in players:
            levels[player] = "all"
        after = state.set_zone(zone.with_visibility(levels))
        return _transition(
            before=state,
            after=after,
            op="reveal",
            zone=target,
            zones=(target,),
            payload={"target": target, "to": sorted(players), "scope": "zone"},
        )
    card = _require_card(state, target)
    covered = state.n_players > 0 and players >= frozenset(range(state.n_players))
    if covered:
        after = state.with_face_up(state.face_up | {card})
    else:
        reveals = dict(state.private_reveals)
        for player in players:
            reveals[player] = reveals.get(player, frozenset()) | {card}
        after = state.with_private_reveals(reveals)
    owner = state.card_owner(card)
    return _transition(
        before=state,
        after=after,
        op="reveal",
        zone=owner,
        zones=(owner,),
        payload={"target": card, "to": sorted(players), "scope": "card"},
    )


def peek(state: State, card: CardRef, player: int) -> tuple[State, list[Event]]:
    """Privately reveal ``card`` to ``player``."""
    if isinstance(player, bool) or not isinstance(player, int) or player < 0:
        raise ValueError("player must be a non-negative int")
    if state.n_players and player >= state.n_players:
        raise ValueError(f"player {player} is not a seat (n_players={state.n_players})")
    instance = _require_card(state, card)
    after = state.reveal_to(player, frozenset({instance}))
    owner = state.card_owner(instance)
    return _transition(
        before=state,
        after=after,
        op="peek",
        zone=owner,
        zones=(owner,),
        payload={"card": instance, "player": player},
    )


def return_and_reshuffle(
    state: State, src: ZoneId, dst: ZoneId, rng: np.random.Generator
) -> tuple[State, list[Event]]:
    """Move ``src`` into ``dst`` and shuffle without exposing the new order."""
    if src == dst:
        raise ValueError("return_and_reshuffle needs distinct zones")
    source, destination = state.zone(src), state.zone(dst)
    if destination.capacity is not None and destination.count + source.count > destination.capacity:
        raise ValueError(f"zone {dst!r} would exceed its capacity")
    cards = tuple(destination.cards + source.cards)
    if len(cards) > 1:
        cards = fisher_yates(cards, rng)
    after = state.update_zones({src: source.with_cards(()), dst: destination.with_cards(cards)})
    recycled = set(cards)
    after = after.with_face_up(state.face_up - recycled)
    after = after.with_private_reveals({
        player: known - recycled for player, known in state.private_reveals.items()
    })
    return _transition(
        before=state,
        after=after,
        op="return_and_reshuffle",
        zone=src,
        zones=(src, dst),
        payload={"src": src, "dst": dst, "method": "uniform"},
    )


def arrange(state: State, zone: ZoneId, key: str) -> tuple[State, list[Event]]:
    """Reorder ``zone`` for presentation only; no information changes.

    Supported keys: ``"id"`` (ascending instance id) and ``"-id"`` (descending).
    """
    target = state.zone(zone)
    if key in ("id", "instance"):
        cards = tuple(sorted(target.cards))
    elif key in ("-id", "-instance"):
        cards = tuple(sorted(target.cards, reverse=True))
    else:
        raise ValueError(f"unsupported arrange key {key!r}; use 'id' or '-id'")
    after = state.set_zone(target.with_cards(cards))
    return _transition(
        before=state,
        after=after,
        op="arrange",
        zone=zone,
        zones=(zone,),
        payload={"key": key},
    )


def counter_add(state: State, counter: str, delta: int) -> tuple[State, list[Event]]:
    """Add ``delta`` to the named counter."""
    if not isinstance(counter, str) or not counter:
        raise ValueError("counter name must be a non-empty string")
    if isinstance(delta, bool) or not isinstance(delta, int):
        raise ValueError("delta must be an int")
    after = state.add_counter(counter, delta)
    return _transition(
        before=state,
        after=after,
        op="counter_add",
        zone=None,
        payload={"counter": counter, "amount": delta},
    )


def chance(
    state: State, distribution: Sequence[float], rng: np.random.Generator
) -> tuple[State, list[Event]]:
    """Draw one index from ``distribution`` and log the chance event.

    The state does not change; the chosen index and the probabilities are in the
    event payload, so replay never re-draws.
    """
    probabilities = [float(value) for value in distribution]
    if not probabilities:
        raise ValueError("distribution must not be empty")
    if any(not math.isfinite(value) or value < 0 for value in probabilities):
        raise ValueError("probabilities must be finite and non-negative")
    total = math.fsum(probabilities)
    if total <= 0:
        raise ValueError("probabilities must sum to a positive value")
    draw = float(rng.random()) * total
    cumulative = 0.0
    chosen = len(probabilities) - 1
    for index, value in enumerate(probabilities):
        cumulative += value
        if draw < cumulative:
            chosen = index
            break
    return _transition(
        before=state,
        after=state,
        op="chance",
        zone=None,
        payload={"probabilities": probabilities, "chosen": chosen},
    )


def deal_lazy(
    state: State,
    src: ZoneId,
    dst: ZoneId,
    n: int = 1,
    *,
    face: str = "down",
    rng: np.random.Generator | None = None,
) -> tuple[State, list[Event]]:
    """Deal ``n`` cards without materializing a permutation (handoff §6.4).

    A partial Fisher-Yates draw samples the next card uniformly from the
    remainder at draw time, which is statistically identical to an eager
    uniform shuffle. It fixes the drawn cards but leaves the remaining order
    arbitrary, so it breaks common random numbers across agents that draw
    different numbers of cards: use it in ``DealMode.LAZY`` runs only, never in
    benchmark comparisons (``DealMode.EAGER``).
    """
    if src == dst:
        raise ValueError("deal_lazy needs distinct source and destination zones")
    source, destination = state.zone(src), state.zone(dst)
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative int")
    if n > source.count:
        raise ValueError(f"cannot deal {n} cards from a zone with {source.count}")
    if rng is None:
        raise ValueError("deal_lazy requires an rng")
    if destination.capacity is not None and destination.count + n > destination.capacity:
        raise ValueError(f"zone {dst!r} would exceed its capacity")
    order = list(source.cards)
    drawn: list[int] = []
    for index in range(n):
        other = index + bounded_below(rng, len(order) - index)
        order[index], order[other] = order[other], order[index]
        drawn.append(order[index])
    after = state.update_zones(
        {
            src: source.with_cards(order[n:]),
            dst: destination.with_cards(destination.cards + tuple(drawn)),
        }
    )
    after = _apply_face(after, drawn, face)
    return _transition(
        before=state,
        after=after,
        op="deal_lazy",
        zone=src,
        zones=(src, dst),
        payload={"src": src, "dst": dst, "n": n, "face": face, "mode": str(DealMode.LAZY)},
    )
