"""Lazy dealing: statistical equivalence to eager shuffling (handoff §6.4)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.ops import DealMode, deal_lazy
from gnn_cards.core.rng import fisher_yates
from gnn_cards.core.zones import State, Zone

_Z = 4.0


def _critical(df: int, z: float = _Z) -> float:
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def _base(deck: DeckSpec) -> State:
    zones = {
        "deck": Zone(id="deck", cards=tuple(range(deck.n_instances)), visibility="none"),
        "hand": Zone(id="hand", visibility="none"),
    }
    return State(deck=deck, zones=zones, n_players=2)


def _draw_lazy(deck: DeckSpec, n: int, rng: np.random.Generator) -> tuple[int, ...]:
    after, _ = deal_lazy(_base(deck), "deck", "hand", n, rng=rng)
    return after.zone("hand").cards


def test_ordered_pairs_are_uniform(deck4: DeckSpec) -> None:
    rng = np.random.default_rng(3)
    samples = 24_000
    cells: dict[tuple[int, ...], int] = {}
    for _ in range(samples):
        pair = _draw_lazy(deck4, 2, rng)
        cells[pair] = cells.get(pair, 0) + 1
    assert len(cells) == 12
    counts = np.array([cells.get(pair, 0) for pair in itertools.permutations(range(4), 2)])
    expected = samples / 12
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _critical(11)


def test_first_draw_marginals_match_eager_shuffling(deck6: DeckSpec) -> None:
    samples = 20_000
    lazy_rng = np.random.default_rng(13)
    lazy_counts = np.zeros(6, dtype=np.int64)
    for _ in range(samples):
        lazy_counts[_draw_lazy(deck6, 1, lazy_rng)[0]] += 1
    eager_rng = np.random.default_rng(13)
    eager_counts = np.zeros(6, dtype=np.int64)
    for _ in range(samples):
        order = fisher_yates(range(6), eager_rng)
        eager_counts[order[0]] += 1
    assert lazy_counts.sum() == eager_counts.sum() == samples
    statistic = float(((lazy_counts - eager_counts) ** 2 / (lazy_counts + eager_counts)).sum())
    assert statistic < _critical(5)


def test_type_draws_follow_the_hypergeometric_law(deck6: DeckSpec) -> None:
    rng = np.random.default_rng(7)
    samples = 30_000
    counts = np.zeros(9, dtype=np.int64)
    for _ in range(samples):
        first, second = _draw_lazy(deck6, 2, rng)
        counts[deck6.type_of(first) * 3 + deck6.type_of(second)] += 1
    probabilities = np.zeros((3, 3))
    for first_type in range(3):
        for second_type in range(3):
            second_probability = 1 / 5 if first_type == second_type else 2 / 5
            probabilities[first_type, second_type] = (1 / 3) * second_probability
    expected = probabilities.reshape(9) * samples
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _critical(8)


def test_lazy_conserves_cards_and_leaves_a_remainder(deck6: DeckSpec) -> None:
    rng = np.random.default_rng(11)
    state = _base(deck6)
    first, _ = deal_lazy(state, "deck", "hand", 3, rng=rng)
    assert first.zone("hand").count == 3
    assert first.zone("deck").count == 3
    assert len(set(first.zone("hand").cards)) == 3
    assert set(first.zone("hand").cards) <= set(range(6))
    assert sorted(first.placed_instances()) == list(range(6))
    second, events = deal_lazy(first, "deck", "hand", 3, rng=rng)
    assert second.zone("deck").count == 0
    assert second.zone("hand").count == 6
    assert sorted(second.zone("hand").cards) == list(range(6))
    assert events[0].op == "deal_lazy"
    assert events[0].payload["mode"] == "lazy"
    assert events[0].payload["n"] == 3
    assert DealMode.EAGER == "eager"
    assert DealMode.LAZY == "lazy"


def test_lazy_is_deterministic_given_the_stream(deck6: DeckSpec) -> None:
    assert _draw_lazy(deck6, 3, np.random.default_rng(5)) == _draw_lazy(
        deck6, 3, np.random.default_rng(5)
    )
    assert _draw_lazy(deck6, 3, np.random.default_rng(5)) != _draw_lazy(
        deck6, 3, np.random.default_rng(6)
    )


def test_lazy_validations(deck4: DeckSpec) -> None:
    state = _base(deck4)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="cannot deal"):
        deal_lazy(state, "deck", "hand", 5, rng=rng)
    with pytest.raises(ValueError, match="non-negative"):
        deal_lazy(state, "deck", "hand", -1, rng=rng)
    with pytest.raises(ValueError, match="requires an rng"):
        deal_lazy(state, "deck", "hand", 1)
    with pytest.raises(ValueError, match="distinct"):
        deal_lazy(state, "deck", "deck", 1, rng=rng)
    capped = state.set_zone(Zone(id="hand", visibility="none", capacity=0))
    with pytest.raises(ValueError, match="capacity"):
        deal_lazy(capped, "deck", "hand", 1, rng=rng)


def test_lazy_matches_an_exact_enumeration_for_two_cards() -> None:
    deck = load_deck("explicit(A,B,C)")
    rng = np.random.default_rng(23)
    samples = 12_000
    cells: dict[tuple[int, ...], int] = {}
    for _ in range(samples):
        drawn = _draw_lazy(deck, 2, rng)
        cells[drawn] = cells.get(drawn, 0) + 1
    counts = np.array([cells.get(pair, 0) for pair in itertools.permutations(range(3), 2)])
    expected = samples / 6
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _critical(5)
