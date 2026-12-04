"""Team scoring, clue knowledge, and seat-specific replay for Hanabi."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import SeedTree
from gnn_cards.core.visibility import visible_instances
from gnn_cards.core.zones import Counters, State
from gnn_cards.engine.hooks import IllegalActionError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import LoadedGame, load_game
from gnn_cards.games.decode import card_attributes


def _position(
    game: LoadedGame, positions: dict[str, list[tuple[str, str]]], **counters: int
) -> State:
    available = list(map(int, game.spec.instances()))
    layout: dict[str, list[int]] = {}
    for zone, faces in positions.items():
        layout[zone] = []
        for color, rank in faces:
            instance = next(
                card for card in available
                if card_attributes(game.spec, card) == {"color": color, "rank": rank}
            )
            available.remove(instance)
            layout[zone].append(instance)
    return State(
        game.spec,
        {zone.id: zone.with_cards(layout.get(zone.id, ())) for zone in game.zones},
        Counters({"hints": 8, "lives": 3, "final_turns": -1, **counters}),
        n_players=game.n_players,
    )


@pytest.mark.parametrize("players,hand_size", [(2, 5), (3, 5), (4, 4), (5, 4)])
def test_hanabi_seat_counts_private_setup_and_episode_replay(players: int, hand_size: int) -> None:
    game = load_game("hanabi", players=players)
    engine = Orchestrator(game, [FirstLegalAgent() for _ in range(players)], SeedTree(408))
    initial = engine.initial_state()
    opened, events = game.hooks.setup(initial, np.random.default_rng(41), 0)
    log = EventLog.begin(initial).append(events)
    assert log.replay(initial.deck) == opened
    assert not opened.unplaced_instances()
    for seat in range(players):
        hand = f"hand[{seat}]"
        obs = game.hooks.observation(opened, seat)
        assert obs.private["hand"] == [{"hidden": True}] * hand_size
        assert set(obs.visible["partner_hands"]) == set(range(players)) - {seat}
        assert all(len(cards) == hand_size for cards in obs.visible["partner_hands"].values())
        assert visible_instances(opened, hand, seat) == ()
        assert all(
            not row.get("cards") for row in log.for_player(seat) if row.get("zone") == hand
        )
        projected_cards = {
            card for row in log.for_player(seat) for card in row.get("cards", [])
        }
        assert projected_cards.isdisjoint(opened.zone(hand).cards)
        assert projected_cards.isdisjoint(opened.zone("deck").cards)
    result, final, _ = engine.run_episode(3)
    assert engine.replay(result) == final
    assert len(set(result.payoffs.values())) == 1
    assert not final.unplaced_instances()


def test_hanabi_clue_reveals_all_matches_and_excludes_the_other_slots() -> None:
    game = load_game("hanabi")
    state = _position(game, {
        "hand[0]": [("green", "1")],
        "hand[1]": [("red", "1"), ("yellow", "2"), ("red", "2")],
        "deck": [("blue", "1"), ("blue", "2")],
    })
    rng = np.random.default_rng(7)
    assert "discard:0" not in game.hooks.legal_actions(state, 0).actions
    with pytest.raises(IllegalActionError):
        game.hooks.apply(state, 0, "hint:1:color:blue", rng)
    after, events = game.hooks.apply(state, 0, "hint:1:color:red", rng)
    assert events[-1].public["slots"] == [0, 2]
    assert EventLog.begin(state).append(events).replay(game.spec) == after
    obs = game.hooks.observation(after, 1)
    assert obs.visible["hints"] == 7
    assert obs.private["hand"] == [{"hidden": True}] * 3
    assert [row["colors"] for row in obs.private["clues"]] == [
        ["red"], ["yellow", "green", "blue", "white"], ["red"],
    ]
    assert all(len(row["ranks"]) == 5 for row in obs.private["clues"])
    assert "discard:0" in game.hooks.legal_actions(after, 1).actions
    shifted, _ = game.hooks.apply(after, 1, "discard:0", rng)
    shifted_clues = game.hooks.observation(shifted, 1).private["clues"]
    assert shifted_clues[:2] == obs.private["clues"][1:]
    assert shifted_clues[-1]["colors"] == ["red", "yellow", "green", "blue", "white"]


def test_hanabi_last_draw_grants_one_final_turn_to_every_seat() -> None:
    game = load_game("hanabi")
    state = _position(game, {
        "hand[0]": [("red", "1"), ("red", "2")],
        "hand[1]": [("green", "1")],
        "deck": [("blue", "1")],
    })
    rng = np.random.default_rng(7)
    state, _ = game.hooks.apply(state, 0, "play:0", rng)
    assert game.hooks.observation(state, 1).visible["final_turns"] == 2
    state, _ = game.hooks.apply(state, 1, "hint:0:rank:2", rng)
    assert game.hooks.observation(state, 0).visible["final_turns"] == 1
    state, _ = game.hooks.apply(state, 0, "play:1", rng)
    assert game.hooks.is_terminal(state)
    assert game.hooks.payoffs(state) == {0: 2.0, 1: 2.0}


def test_hanabi_losing_final_life_settles_with_zero_team_payoff() -> None:
    game = load_game("hanabi")
    state = _position(game, {
        "hand[0]": [("red", "2")],
        "hand[1]": [("green", "1")],
        "deck": [("blue", "1")],
        "firework[yellow]": [("yellow", "1")],
    }, lives=1)
    after, events = game.hooks.apply(state, 0, "play:0", np.random.default_rng(7))
    assert after.zone("discard").count == 1
    assert after.zone("deck").count == 1
    assert game.hooks.observation(after, 1).visible["score"] == 1
    assert game.hooks.payoffs(after) == {0: 0.0, 1: 0.0}
    assert EventLog.begin(state).append(events).replay(game.spec) == after


def test_hanabi_completing_a_firework_restores_one_clue() -> None:
    game = load_game("hanabi")
    state = _position(game, {
        "hand[0]": [("red", "5")],
        "hand[1]": [("green", "1")],
        "deck": [("blue", "1"), ("blue", "2")],
        "firework[red]": [("red", str(rank)) for rank in range(1, 5)],
    }, hints=7)
    after, _ = game.hooks.apply(state, 0, "play:0", np.random.default_rng(7))
    obs = game.hooks.observation(after, 1)
    assert obs.visible["hints"] == 8
    assert obs.visible["fireworks"]["red"] == 5
