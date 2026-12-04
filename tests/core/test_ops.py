"""L2 primitive operations: purity, events, projections, and validation."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.log import EventLog
from gnn_cards.core.ops import (
    SHUFFLE_METHODS,
    arrange,
    burn,
    chance,
    counter_add,
    cut,
    deal,
    deal_lazy,
    discard,
    draw,
    move,
    peek,
    play,
    return_and_reshuffle,
    reveal,
    shuffle,
)
from gnn_cards.core.visibility import visible_instances
from gnn_cards.core.zones import State, Zone

_Z = 4.0


def _critical(df: int, z: float = _Z) -> float:
    return df * (1 - 2 / (9 * df) + z * math.sqrt(2 / (9 * df))) ** 3


def test_shuffle_methods_are_permutations_and_deterministic(
    table_state, deck52: DeckSpec
) -> None:
    state = table_state(deck52)
    methods = ("uniform", "riffle_gsr", "riffle_gsr:3", "overhand", "overhand:2", "csm", "csm:2")
    for method in methods:
        first, events = shuffle(state, "deck", method, np.random.default_rng(11))
        second, _ = shuffle(state, "deck", method, np.random.default_rng(11))
        assert first.zone("deck").cards == second.zone("deck").cards
        assert sorted(first.zone("deck").cards) == list(range(52))
        assert events[0].op == "shuffle"
        assert events[0].payload["method"] == method
        assert state.zone("deck").cards == tuple(range(52))
    unchanged, none_events = shuffle(state, "deck", "none")
    assert unchanged == state
    assert none_events[0].payload["method"] == "none"
    assert {"uniform", "riffle_gsr", "overhand", "csm", "none"} == SHUFFLE_METHODS


def test_shuffle_validations(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    with pytest.raises(ValueError, match="requires an rng"):
        shuffle(state, "deck", "uniform")
    with pytest.raises(ValueError, match="unsupported shuffle method"):
        shuffle(state, "deck", "faro", np.random.default_rng(0))
    with pytest.raises(ValueError, match="positive int"):
        shuffle(state, "deck", "riffle_gsr:0", np.random.default_rng(0))
    with pytest.raises(ValueError, match="positive int"):
        shuffle(state, "deck", "overhand:x", np.random.default_rng(0))
    with pytest.raises(KeyError):
        shuffle(state, "missing", "none")


def test_cut_rotates_and_validates(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    cut_state, events = cut(state, "deck", 2)
    assert cut_state.zone("deck").cards == (2, 3, 0, 1)
    assert events[0].payload["position"] == 2
    assert cut(state, "deck", 0)[0].zone("deck").cards == (0, 1, 2, 3)
    assert cut(state, "deck", 4)[0].zone("deck").cards == (0, 1, 2, 3)
    random_state, random_events = cut(state, "deck", rng=np.random.default_rng(7))
    assert 0 <= random_events[0].payload["position"] <= 4
    assert sorted(random_state.zone("deck").cards) == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="outside"):
        cut(state, "deck", 5)
    with pytest.raises(ValueError, match="requires an rng"):
        cut(state, "deck")


def test_move_where_face_and_projections(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    moved, events = move(state, "deck", "hand[0]", 2)
    assert moved.zone("deck").cards == (0, 1)
    assert moved.zone("hand[0]").cards == (2, 3)
    assert moved.face_up == frozenset()
    assert events[0].public["cards"] == []
    assert events[0].private[0]["cards"] == [2, 3]
    assert 1 not in events[0].private
    assert state.zone("hand[0]").cards == ()
    shown, shown_events = move(state, "deck", "hand[0]", 2, face="up")
    assert shown.face_up == frozenset({2, 3})
    assert shown_events[0].public["cards"] == [2, 3]
    bottom, _ = move(state, "deck", "discard", 1, where="bottom", face="up")
    assert bottom.zone("discard").cards == (0,)
    assert bottom.zone("deck").cards == (1, 2, 3)
    at_index, _ = move(state, "deck", "hand[1]", 1, where="index", index=1)
    assert at_index.zone("hand[1]").cards == (1,)
    at_card, _ = move(state, "deck", "hand[1]", 1, where="card", card=2)
    assert at_card.zone("hand[1]").cards == (2,)
    covered, _ = move(shown, "hand[0]", "discard", 2, face="down")
    assert covered.face_up == frozenset()


def test_move_validations(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    with pytest.raises(ValueError, match="distinct"):
        move(state, "deck", "deck", 1)
    with pytest.raises(ValueError, match="cannot take"):
        move(state, "deck", "hand[0]", 5)
    with pytest.raises(ValueError, match="face"):
        move(state, "deck", "hand[0]", 1, face="sideways")
    with pytest.raises(ValueError, match="index"):
        move(state, "deck", "hand[0]", 1, where="index")
    with pytest.raises(ValueError, match="where"):
        move(state, "deck", "hand[0]", 1, where="middle")
    capped = state.set_zone(Zone(id="hand[0]", owner=0, visibility="none", capacity=0))
    with pytest.raises(ValueError, match="capacity"):
        move(capped, "deck", "hand[0]", 1)
    with pytest.raises(KeyError):
        move(state, "missing", "hand[0]", 1)


def test_move_aliases_share_the_move_event(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    for alias in (deal, draw, burn, discard, play):
        after, events = alias(state, "deck", "tableau", 1)
        assert events[0].op == "move"
        assert after.zone("deck").count == 5
        assert after.zone("tableau").count == 1
    assert deal(state, "deck", "tableau", 1)[0].face_up == frozenset()
    assert burn(state, "deck", "tableau", 1)[0].face_up == frozenset()
    assert discard(state, "deck", "tableau", 1)[0].face_up == frozenset({5})
    assert play(state, "deck", "tableau", 1)[0].face_up == frozenset({5})


def test_reveal_zone_and_card(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    zone_state, zone_events = reveal(state, "hand[1]", to=[0])
    assert zone_state.zone("hand[1]").visibility == {0: "all", 1: "all"}
    assert zone_events[0].payload["scope"] == "zone"
    assert state.zone("hand[1]").visibility == {1: "all", 0: "count"}
    public_state, public_events = reveal(state, 0, to=[0, 1])
    assert public_state.face_up == frozenset({0})
    assert public_events[0].public["cards"] == [0]
    assert public_events[0].private == {}
    private_state, private_events = reveal(state, 1, to=[0])
    assert private_state.face_up == frozenset()
    assert private_state.private_reveals == {0: frozenset({1})}
    assert private_events[0].private[0]["cards"] == [1]
    assert private_events[0].public["cards"] == []
    with pytest.raises(ValueError, match="is not a card"):
        reveal(state, 9, to=[0])
    with pytest.raises(ValueError, match="at least one player"):
        reveal(state, 0, to=[])
    with pytest.raises(ValueError, match="player index"):
        reveal(state, 0, to=[-1])
    with pytest.raises(KeyError):
        reveal(state, "missing", to=[0])


@pytest.mark.parametrize("target", [0, "deck"])
def test_reveal_rejects_an_unknown_seat_before_granting_visibility(
    table_state, deck6: DeckSpec, target: int | str
) -> None:
    state = table_state(deck6)
    with pytest.raises(ValueError, match="player 2 is not a seat"):
        reveal(state, target, to=[0, 1, 2])


def test_peek_is_private(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    peek_state, events = peek(state, 4, player=0)
    assert peek_state.private_reveals == {0: frozenset({4})}
    assert events[0].private[0]["cards"] == [4]
    assert events[0].public["cards"] == []
    with pytest.raises(ValueError, match="not a seat"):
        peek(state, 4, player=2)
    with pytest.raises(ValueError, match="is not a card"):
        peek(state, 9, player=0)


def test_return_and_reshuffle(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    dumped, _ = move(state, "deck", "discard", 3, face="up")
    peeked, _ = peek(dumped, 4, player=0)
    returned, events = return_and_reshuffle(peeked, "discard", "deck", np.random.default_rng(3))
    assert returned.zone("discard").cards == ()
    assert returned.zone("deck").count == 6
    assert sorted(returned.zone("deck").cards) == list(range(6))
    assert not returned.face_up
    assert all(not cards for cards in returned.private_reveals.values())
    assert events[0].payload["method"] == "uniform"
    assert events[0].public["cards"] == []
    assert events[0].private == {}
    for player in (0, 1):
        assert visible_instances(returned, "deck", player) == ()
    assert EventLog.begin(peeked).append(events).replay(deck6) == returned
    again, _ = return_and_reshuffle(peeked, "discard", "deck", np.random.default_rng(3))
    assert again.zone("deck").cards == returned.zone("deck").cards
    with pytest.raises(ValueError, match="distinct"):
        return_and_reshuffle(state, "deck", "deck", np.random.default_rng(1))


def test_arrange(table_state, deck6: DeckSpec) -> None:
    state = table_state(deck6)
    dumped, _ = move(state, "deck", "discard", 3, face="up")
    ascending, events = arrange(dumped, "discard", "id")
    assert ascending.zone("discard").cards == (3, 4, 5)
    assert events[0].op == "arrange"
    assert arrange(dumped, "discard", "-id")[0].zone("discard").cards == (5, 4, 3)
    with pytest.raises(ValueError, match="arrange key"):
        arrange(dumped, "discard", "suit")


def test_counter_add(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    after, events = counter_add(state, "pot", 5)
    assert after.counters.get("pot") == 5
    assert state.counters.get("pot") == 0
    assert events[0].payload["amount"] == 5
    with pytest.raises(ValueError, match="counter name"):
        counter_add(state, "", 1)
    with pytest.raises(ValueError, match="delta"):
        counter_add(state, "pot", 1.5)  # type: ignore[arg-type]


def test_chance_is_logged_and_follows_the_distribution(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    after, events = chance(state, [0.25, 0.75], np.random.default_rng(3))
    assert after == state
    assert events[0].payload["chosen"] in (0, 1)
    assert events[0].payload["probabilities"] == [0.25, 0.75]
    rng = np.random.default_rng(5)
    probabilities = [0.1, 0.2, 0.3, 0.4]
    samples = 20_000
    counts = np.zeros(4, dtype=np.int64)
    for _ in range(samples):
        counts[chance(state, probabilities, rng)[1][0].payload["chosen"]] += 1
    expected = samples * np.array(probabilities)
    statistic = float(((counts - expected) ** 2 / expected).sum())
    assert statistic < _critical(3)
    with pytest.raises(ValueError, match="must not be empty"):
        chance(state, [], np.random.default_rng(0))
    with pytest.raises(ValueError, match="non-negative"):
        chance(state, [0.5, -0.5], np.random.default_rng(0))
    with pytest.raises(ValueError, match="positive value"):
        chance(state, [0.0, 0.0], np.random.default_rng(0))
    with pytest.raises(ValueError, match="finite"):
        chance(state, [float("nan"), 1.0], np.random.default_rng(0))


def test_ops_never_mutate_the_input_state(table_state, deck4: DeckSpec) -> None:
    state = table_state(deck4)
    before = {zone_id: zone.cards for zone_id, zone in state.zones.items()}
    rng = np.random.default_rng(0)
    for call in (
        lambda: shuffle(state, "deck", "uniform", rng),
        lambda: cut(state, "deck", 1),
        lambda: move(state, "deck", "discard", 1, face="up"),
        lambda: deal_lazy(state, "deck", "tableau", 1, rng=rng),
        lambda: peek(state, 2, player=0),
        lambda: reveal(state, 2, to=[0, 1]),
        lambda: counter_add(state, "pot", 1),
        lambda: chance(state, [0.5, 0.5], rng),
        lambda: arrange(state, "deck", "-id"),
    ):
        call()
        assert {zone_id: zone.cards for zone_id, zone in state.zones.items()} == before
        assert state.face_up == frozenset()
        assert state.counters.values == {}
        assert state.private_reveals == {}


_OPS = st.sampled_from(["shuffle", "cut", "move", "lazy", "reveal", "counter", "return"])


def _conservation_table(deck: DeckSpec) -> State:
    zones = {
        "deck": Zone(id="deck", cards=tuple(range(deck.n_instances)), visibility="none"),
        "tableau": Zone(id="tableau", visibility="top"),
        "discard": Zone(id="discard", visibility="all"),
    }
    return State(deck=deck, zones=zones, n_players=2)


@settings(max_examples=40, deadline=None)
@given(st.lists(_OPS, min_size=1, max_size=12), st.integers(min_value=0, max_value=10_000))
def test_random_op_sequences_conserve_cards(ops_sequence: list[str], seed: int) -> None:
    deck = load_deck("explicit(A,A,B,B,C,C)")
    state = _conservation_table(deck)
    rng = np.random.default_rng(seed)
    initial = list(range(deck.n_instances))
    for op in ops_sequence:
        prior = state
        prior_cards = {zone_id: zone.cards for zone_id, zone in prior.zones.items()}
        if op == "shuffle":
            state, _ = shuffle(state, "deck", "riffle_gsr:2", rng)
        elif op == "cut":
            state, _ = cut(state, "deck", rng=rng)
        elif op == "move":
            if state.zone("deck").count:
                state, _ = move(state, "deck", "discard", 1, face="up")
        elif op == "lazy":
            if state.zone("deck").count:
                state, _ = deal_lazy(state, "deck", "tableau", 1, rng=rng)
        elif op == "reveal":
            if state.zone("deck").cards:
                state, _ = reveal(state, state.zone("deck").cards[0], to=[0, 1])
        elif op == "counter":
            state, _ = counter_add(state, "pot", 1)
        elif state.zone("discard").count:
            state, _ = return_and_reshuffle(state, "discard", "deck", rng)
        assert {zone_id: zone.cards for zone_id, zone in prior.zones.items()} == prior_cards
        assert sorted(state.placed_instances()) == initial
        assert len(set(state.placed_instances())) == len(initial)
        assert state.card_owner(initial[0]) is not None
