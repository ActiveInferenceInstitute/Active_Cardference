"""Team scoring, clue knowledge, and seat-specific replay for Hanabi."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gnn_cards.agents.rules.decision import RuleInformedAgent
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.aif import build_game_gnn_agent
from gnn_cards.api import Action, GameInfo, LegalActions, Observation
from gnn_cards.core import ops
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import CRNRegistry, SeedTree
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


def _hidden_swap_initial(
    game: LoadedGame,
    registry: CRNRegistry,
    replacement: tuple[str, str] | None = None,
    *,
    slot: int = 0,
) -> State:
    # Seat 1 has exactly one red card, in slot 0. The rest of the deck stays in stock.
    partner = [("green", "1"), ("yellow", "1"), ("blue", "1"), ("white", "1"), ("green", "2")]
    owner = [("red", "1"), ("yellow", "2"), ("blue", "3"), ("green", "4"), ("white", "5")]
    dealt = [face for pair in zip(partner, owner, strict=True) for face in pair]
    layout = _position(game, {"deck": list(reversed(dealt))})
    stock = list(map(int, layout.unplaced_instances()))
    stack = [*stock, *layout.zone("deck").cards]
    if replacement is not None:
        color, rank = replacement
        index = next(
            i for i, card in enumerate(stock)
            if card_attributes(game.spec, card) == {"color": color, "rank": rank}
        )
        # The stack deals from the end, with seat 1 receiving every second card.
        target = -2 * (slot + 1)
        stack[index], stack[target] = stack[target], stack[index]

    # Choose a pre-shuffle order that produces this stack in episode 0.
    initial = State(game.spec, {zone.id: zone for zone in game.zones}, n_players=game.n_players)
    shuffled, _ = ops.shuffle(initial, "deck", rng=registry.deck(0))
    relabel = dict(zip(shuffled.zone("deck").cards, stack, strict=True))
    deck = initial.zone("deck")
    initial = initial.set_zone(deck.with_cards(tuple(relabel[card] for card in deck.cards)))
    assert not initial.unplaced_instances()
    return initial


class _OpeningAgent(FirstLegalAgent):
    def __init__(self, opening: Action) -> None:
        super().__init__()
        self.opening = opening
        self.first_decision: tuple[Observation, LegalActions] | None = None

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        if self.first_decision is None:
            self.first_decision = obs, legal
            return self.opening
        return "play:0"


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


def test_hanabi_clue_compatible_hidden_swap_preserves_policy_inputs() -> None:
    game = load_game("hanabi", players=2)
    rng = SeedTree(7)
    seeds = SeedTree(408)
    registry = CRNRegistry(seeds)
    observations = []
    legal_sets = []
    visible_hands = []
    visible_deals = []
    for replacement in (None, ("red", "2")):
        initial = _hidden_swap_initial(game, registry, replacement)
        deal = replace(game, zones=tuple(initial.zones.values()))
        giver = _OpeningAgent("hint:1:color:red")
        receiver = _OpeningAgent("play:0")
        Orchestrator(deal, [giver, receiver], seeds, max_steps=50).run_episode(0)

        assert receiver.first_decision is not None
        obs, legal = receiver.first_decision
        assert obs.player == 1
        assert obs.history[-1]["action"] == "hint:1:color:red"
        assert obs.history[-1]["slots"] == [0]
        observations.append(obs)
        legal_sets.append(legal)

        assert giver.first_decision is not None
        giver_obs, _ = giver.first_decision
        visible_hands.append(giver_obs.visible["partner_hands"][1])
        visible_deals.append({
            card for event in giver_obs.history for card in event.get("cards", [])
        })

    assert observations[0] == observations[1]
    assert legal_sets[0].actions == legal_sets[1].actions
    assert legal_sets[0].enabled_actions() == legal_sets[1].enabled_actions()
    assert visible_hands[0][0] == {"color": "red", "rank": "1"}
    assert visible_hands[1][0] == {"color": "red", "rank": "2"}
    assert visible_hands[0][1:] == visible_hands[1][1:]
    assert [card_attributes(game.spec, card) for card in visible_deals[0] - visible_deals[1]] == [
        visible_hands[0][0],
    ]
    assert [card_attributes(game.spec, card) for card in visible_deals[1] - visible_deals[0]] == [
        visible_hands[1][0],
    ]

    info = GameInfo(game.name, game.n_players, game.deck)
    gnn = build_game_gnn_agent(game.name, seat=1, players=game.n_players)
    stochastic = RuleInformedAgent(temperature=1.0)
    decisions = []
    draws = []
    for obs, legal in zip(observations, legal_sets, strict=True):
        gnn.reset(1, info, rng.generator("gnn"))
        gnn.act(obs, legal)
        decisions.append(gnn.history[-1])
        stochastic.reset(1, info, rng.generator("rule-stochastic"))
        draws.append([stochastic.act(obs, legal) for _ in range(32)])
    assert decisions[0].action == decisions[1].action
    assert decisions[0].legal == decisions[1].legal
    np.testing.assert_array_equal(decisions[0].q_pi, decisions[1].q_pi)
    assert draws[0] == draws[1]
    assert len(set(draws[0])) > 1


@pytest.mark.parametrize(
    "replacement,slot,recomputed_slots",
    [(("blue", "2"), 0, None), (("red", "2"), 1, [0, 1])],
    ids=["removes-only-match", "adds-match"],
)
def test_hanabi_hidden_swap_contradicting_prior_hint_cannot_replay_it(
    replacement: tuple[str, str], slot: int, recomputed_slots: list[int] | None,
) -> None:
    game = load_game("hanabi", players=2)
    registry = CRNRegistry(SeedTree(408))
    initial = _hidden_swap_initial(game, registry)
    swapped = _hidden_swap_initial(game, registry, replacement, slot=slot)
    opened, _ = game.hooks.setup(initial, registry.deck(0), 0)
    incompatible, _ = game.hooks.setup(swapped, registry.deck(0), 0)
    rng = registry.stream(0, "chance")

    _, events = game.hooks.apply(opened, 0, "hint:1:color:red", rng)
    prior_hint = events[-1].public
    assert prior_hint["slots"] == [0]
    action = prior_hint["action"]
    if recomputed_slots is None:
        with pytest.raises(IllegalActionError, match="hint:1:color:red"):
            game.hooks.apply(incompatible, 0, action, rng)
    else:
        # A legal command still cannot explain the original evidence.
        assert action in game.hooks.legal_actions(incompatible, 0).enabled_actions()
        _, events = game.hooks.apply(incompatible, 0, action, rng)
        assert events[-1].public == {**prior_hint, "slots": recomputed_slots}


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
