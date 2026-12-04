"""Tests for duplicate dealing and seat rotation."""

from __future__ import annotations

import pytest

from gnn_cards.bench.duplicate import Seating, duplicate_groups, seat_permutations


def test_duplicate_groups_replay_one_deal_per_block() -> None:
    groups = duplicate_groups(4, 3)
    assert len(groups) == 4
    assert [group.group_id for group in groups] == [0, 1, 2, 3]
    assert {group.deal_id for group in groups} == {0}
    assert all(len(group.seatings) == 6 for group in groups)


def test_seat_rotation_is_balanced() -> None:
    for n_players in (2, 3, 4, 5):
        group = duplicate_groups(1, n_players)[0]
        repeats = len(group.seatings) // n_players
        for seat in range(n_players):
            occupants = sorted(seating.agents[seat] for seating in group.seatings)
            assert occupants == sorted(list(range(n_players)) * repeats)
        # A cyclic rotation is the tight case: every agent plays every seat
        # exactly once, which is what the paired comparison divides by.
        cyclic = duplicate_groups(1, n_players, rotation="cyclic")[0]
        for agent in range(n_players):
            seats = sorted(seating.seat_of(agent) for seating in cyclic.seatings)
            assert seats == list(range(n_players))


def test_rotation_modes_and_limits() -> None:
    assert len(seat_permutations(3, rotation="all")) == 6
    assert len(seat_permutations(3, rotation="cyclic")) == 3
    assert len(duplicate_groups(1, 3)[0].seatings) == 6  # auto: all for <= 3 players
    assert len(duplicate_groups(1, 4)[0].seatings) == 4  # auto: cyclic above 3
    assert len(duplicate_groups(1, 4, rotation="all")[0].seatings) == 24
    with pytest.raises(ValueError):
        seat_permutations(7, rotation="all")
    with pytest.raises(ValueError):
        seat_permutations(2, rotation="sometimes")


def test_duplication_and_rotation_switches() -> None:
    assert len(duplicate_groups(3, 4, duplicate=False)[0].seatings) == 1
    assert len(duplicate_groups(3, 4, seat_rotation=False)[0].seatings) == 1
    assert len(duplicate_groups(5, 2, duplicate=True, seat_rotation=True)) == 5
    with pytest.raises(ValueError):
        duplicate_groups(0, 2)


def test_seating_validation() -> None:
    seating = Seating(agents=(1, 0, 2))
    assert seating.n_players == 3
    assert seating.seat_of(1) == 0
    assert seating.seat_of(2) == 2
    with pytest.raises(ValueError):
        Seating(agents=(0, 0))
    with pytest.raises(ValueError):
        Seating(agents=())
