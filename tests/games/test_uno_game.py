"""Single-round UNO rules and information-set regressions."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import SeedTree
from gnn_cards.core.visibility import visible_instances
from gnn_cards.core.zones import Counters, State
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import LoadedGame, load_game
from gnn_cards.games.decode import card_attributes
from gnn_cards.games.uno.hooks import UnoHooks


def _position(
    game: LoadedGame, positions: dict[str, list[tuple[str, str]]], **counters: int
) -> State:
    available = list(map(int, game.spec.instances()))
    layout: dict[str, list[int]] = {}
    for zone, faces in positions.items():
        layout[zone] = []
        for color, value in faces:
            instance = next(
                card for card in available
                if card_attributes(game.spec, card) == {"color": color, "value": value}
            )
            available.remove(instance)
            layout[zone].append(instance)
    return State(
        game.spec,
        {zone.id: zone.with_cards(layout.get(zone.id, ())) for zone in game.zones},
        Counters({"direction": 1, "color": 0, "winner": -1, **counters}),
        n_players=game.n_players,
    )


@pytest.mark.parametrize("players", [2, 3, 4])
def test_uno_seeded_episode_finishes_with_conservation_and_replay(players: int) -> None:
    game = load_game("uno", players=players)
    engine = Orchestrator(game, [FirstLegalAgent() for _ in range(players)], SeedTree(408))
    initial = engine.initial_state()
    opened, _ = game.hooks.setup(initial, np.random.default_rng(41), 0)
    for seat in range(players):
        obs = game.hooks.observation(opened, seat)
        assert obs.visible["hand_counts"] == dict.fromkeys(range(players), 7)
        assert obs.visible["discard_top"]["value"].isdecimal()
        assert len(obs.private["hand"]) == 7
        assert visible_instances(opened, "deck", seat) == ()
        for other in range(players):
            if other != seat:
                assert visible_instances(opened, f"hand[{other}]", seat) == ()
    result, final, _ = engine.run_episode(3)
    assert game.hooks.is_terminal(final)
    assert engine.replay(result) == final
    assert sum(result.payoffs.values()) == pytest.approx(0.0)
    assert not final.unplaced_instances()


def test_uno_wild_draw_four_checks_color_but_not_value_matches() -> None:
    game = load_game("uno")
    blocked = _position(game, {
        "discard": [("red", "5")],
        "hand[0]": [("wild", "wild4"), ("red", "3")],
        "hand[1]": [("yellow", "8")],
    })
    assert game.hooks.legal_actions(blocked, 0).actions == ("play:1",)
    state = _position(game, {
        "discard": [("red", "5")],
        "hand[0]": [("wild", "wild4"), ("yellow", "5")],
        "hand[1]": [("yellow", "8")],
        "deck": [("yellow", str(rank)) for rank in range(1, 5)],
    })
    legal = game.hooks.legal_actions(state, 0).actions
    assert "play:1" in legal and "play:0:blue" in legal and "play:0" not in legal
    after, events = game.hooks.apply(state, 0, "play:0:blue", np.random.default_rng(7))
    assert game.hooks.actor(after) == 0
    obs = game.hooks.observation(after, 0)
    assert obs.visible["active_color"] == "blue"
    assert obs.visible["hand_counts"] == {0: 1, 1: 5}
    assert events[-1].public["penalty_cards"] == 4
    logged = EventLog.begin(state).append(events)
    private_draws = {
        card for event in logged.for_player(0) for card in event.get("cards", ())
    }
    assert private_draws.isdisjoint(after.zone("hand[1]").cards)
    assert logged.replay(game.spec) == after


@pytest.mark.parametrize("color,legal", [("blue", ("pass",)), ("red", ("play:1", "pass"))])
def test_uno_draw_followup_preserves_other_players_information(
    color: str, legal: tuple[str, ...]
) -> None:
    game = load_game("uno")
    state = _position(game, {
        "discard": [("red", "5")],
        "hand[0]": [("red", "1")],
        "hand[1]": [("green", "5")],
        "deck": [(color, "2")],
    })
    rng = np.random.default_rng(7)
    after, events = game.hooks.apply(state, 0, "draw", rng)
    assert game.hooks.phase(after) == "after_draw"
    assert game.hooks.legal_actions(after, 0).actions == legal
    assert game.hooks.observation(after, 0).private["drawn_slot"] == 1
    opponent = game.hooks.observation(after, 1)
    assert opponent.private["drawn_slot"] is None and opponent.visible["action_labels"] == {}
    log = EventLog.begin(state).append(events)
    drawn = after.zone("hand[0]").cards[-1]
    assert all(drawn not in row.get("cards", ()) for row in log.for_player(1))
    after, _ = game.hooks.apply(after, 0, "pass", rng)
    assert game.hooks.actor(after) == 1
    assert game.hooks.phase(after) == "play"


@pytest.mark.parametrize("players,actor", [(2, 0), (3, 2)])
def test_uno_reverse_updates_direction_and_respects_two_seat_skip(
    players: int, actor: int
) -> None:
    game = load_game("uno", players=players)
    state = _position(game, {
        "discard": [("red", "5")],
        "hand[0]": [("red", "reverse"), ("yellow", "1")],
        "hand[1]": [("green", "4")],
    })
    after, _ = game.hooks.apply(state, 0, "play:0", np.random.default_rng(7))
    assert game.hooks.actor(after) == actor
    assert game.hooks.observation(after, 0).visible["direction"] == -1


def test_uno_recycle_keeps_top_and_hides_new_stock_order() -> None:
    game = load_game("uno")
    state = _position(game, {
        "discard": [("yellow", "1"), ("blue", "2"), ("red", "5")],
        "hand[0]": [("green", "1")],
        "hand[1]": [("green", "2")],
    })
    top = state.zone("discard").top
    after, events = game.hooks.apply(state, 0, "draw", np.random.default_rng(7))
    assert after.zone("discard").cards == (top,)
    assert after.zone("deck").count == 1
    assert not visible_instances(after, "deck", 0)
    assert not visible_instances(after, "deck", 1)
    log = EventLog.begin(state).append(events)
    assert all(
        set(row.get("cards", ())) <= {top} for row in log.for_player(1)
    )
    assert log.replay(game.spec) == after


def test_uno_final_draw_two_applies_penalty_before_round_settlement() -> None:
    game = load_game("uno", players=3)
    state = _position(game, {
        "discard": [("red", "5")],
        "hand[0]": [("red", "draw2")],
        "hand[1]": [("green", "1")],
        "hand[2]": [("blue", "1")],
        "deck": [("red", "0"), ("yellow", "0")],
    })
    after, events = game.hooks.apply(state, 0, "play:0", np.random.default_rng(7))
    assert after.zone("hand[1]").count == 3
    assert events[-1].public["penalty_cards"] == 2
    assert game.hooks.observation(after, 1).visible["winner"] == 0
    assert game.hooks.payoffs(after) == {0: 1.0, 1: -0.5, 2: -0.5}


def test_uno_settles_stalemate_and_turn_limit_with_draws() -> None:
    game = load_game("uno")
    state = _position(game, {
        "discard": [("red", "5")],
        "hand[0]": [("green", "1")],
        "hand[1]": [("green", "2")],
    })
    rng = np.random.default_rng(7)
    after, _ = game.hooks.apply(state, 0, "pass", rng)
    assert not game.hooks.is_terminal(after)
    after, _ = game.hooks.apply(after, 1, "pass", rng)
    assert game.hooks.payoffs(after) == {0: 0.0, 1: 0.0}
    limited = UnoHooks(turn_limit=1)
    after, _ = limited.apply(state, 0, "pass", rng)
    assert limited.payoffs(after) == {0: 0.0, 1: 0.0}
