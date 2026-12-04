"""L6 duplicate dealing and seat rotation (handoff §12.1 F2).

A *duplicate group* is one deal replayed with every seat assignment. For a
heads-up match that is two episodes (seats swapped); for three agents it is six
permutations; for four or more agents the default is the cyclic rotations
(``n`` episodes), matching the handoff's "for 6-max use cyclic rotations".

A :class:`Seating` stores ``agents[seat] = agent_index``. Every agent appears in
every seat exactly once per group when the rotation is complete, which is what
makes the paired comparison balanced.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

__all__ = [
    "DealGroup",
    "Seating",
    "duplicate_groups",
    "seat_permutations",
]


@dataclass(frozen=True, slots=True)
class Seating:
    """One seat assignment: ``agents[seat]`` is the agent index at that seat."""

    agents: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.agents:
            raise ValueError("a seating must not be empty")
        if sorted(self.agents) != list(range(len(self.agents))):
            raise ValueError("a seating must be a permutation of the agent indices")

    @property
    def n_players(self) -> int:
        return len(self.agents)

    def seat_of(self, agent_index: int) -> int:
        """Return the seat index of ``agent_index`` in this seating."""
        return self.agents.index(agent_index)


def seat_permutations(n_players: int, *, rotation: str = "all") -> tuple[Seating, ...]:
    """Return the seat assignments for one duplicate group.

    Args:
        n_players: Number of agents and seats.
        rotation: ``"all"`` for every permutation (2 -> 2, 3 -> 6, up to 6 -> 720),
            ``"cyclic"`` for the ``n_players`` cyclic rotations, or ``"auto"``
            for permutations when ``n_players <= 3`` and cyclic otherwise.
    """
    if n_players < 2:
        raise ValueError("duplicate dealing needs at least two players")
    if rotation not in {"all", "cyclic", "auto"}:
        raise ValueError("rotation must be 'all', 'cyclic', or 'auto'")
    if rotation == "auto":
        rotation = "all" if n_players <= 3 else "cyclic"
    if rotation == "cyclic":
        base = tuple(range(n_players))
        return tuple(
            Seating(agents=base[offset:] + base[:offset]) for offset in range(n_players)
        )
    if n_players > 6:
        raise ValueError("rotation='all' is limited to six players; use 'cyclic'")
    return tuple(Seating(agents=permutation) for permutation in permutations(range(n_players)))


@dataclass(frozen=True, slots=True)
class DealGroup:
    """One deal block: a deal id and the seat assignments replayed on it."""

    group_id: int
    deal_id: int
    seatings: tuple[Seating, ...]

    def __post_init__(self) -> None:
        if self.group_id < 0:
            raise ValueError("group_id must be non-negative")
        if self.deal_id < 0:
            raise ValueError("deal_id must be non-negative")
        if not self.seatings:
            raise ValueError("a deal group needs at least one seating")


def duplicate_groups(
    n_deals: int,
    n_players: int,
    *,
    duplicate: bool = True,
    seat_rotation: bool = True,
    rotation: str = "auto",
) -> tuple[DealGroup, ...]:
    """Build the deal groups for one match.

    ``duplicate=False`` yields one episode per deal. ``duplicate=True`` with
    ``seat_rotation=False`` also yields one episode per deal: without rotation
    there is nothing to replay, and the configuration records the choice.
    """
    if n_deals <= 0:
        raise ValueError("n_deals must be positive")
    if duplicate and seat_rotation:
        seatings = seat_permutations(n_players, rotation=rotation)
    else:
        seatings = (Seating(agents=tuple(range(n_players))),)
    return tuple(
        DealGroup(group_id=index, deal_id=0, seatings=seatings) for index in range(n_deals)
    )
