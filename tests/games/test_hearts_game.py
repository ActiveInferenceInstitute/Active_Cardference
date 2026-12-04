"""Four-seat passing, trick legality, scoring, and replay through the loader."""

from __future__ import annotations

import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.eval.card_ids import french52_cards
from gnn_cards.games import load_game
from gnn_cards.games.hearts import hooks, rules


def test_first_trick_heart_leads_and_highest_led_suit() -> None:
    deck = load_game("hearts").spec
    club, high_club, queen, heart, diamond = french52_cards(
        ("2", "c"), ("A", "c"), ("Q", "s"), ("K", "h"), ("2", "d")
    )
    assert rules.playable(
        deck, (club, queen, diamond), (), first_trick=True, hearts_broken=False
    ) == (club,)
    assert rules.playable(
        deck, (high_club, queen, diamond), (club,), first_trick=True, hearts_broken=False
    ) == (high_club,)
    assert rules.playable(
        deck, (queen, heart, diamond), (club,), first_trick=True, hearts_broken=False
    ) == (diamond,)
    assert rules.playable(
        deck, (queen, heart), (club,), first_trick=True, hearts_broken=False
    ) == (queen, heart)
    assert rules.playable(
        deck, (queen, heart), (), first_trick=False, hearts_broken=False
    ) == (queen,)
    assert rules.playable(
        deck, (heart,), (), first_trick=False, hearts_broken=False
    ) == (heart,)
    assert rules.playable(
        deck, (heart, diamond), (), first_trick=False, hearts_broken=True
    ) == (heart, diamond)
    assert rules.winning_offset(deck, (club, queen, high_club, heart)) == 2
    assert rules.hand_points((0, 26, 0, 0)) == (26, 0, 26, 26)


@pytest.mark.parametrize(("deal", "offset"), [(0, 1), (1, -1), (2, 2)])
def test_passes_are_private_until_delivered_simultaneously(deal: int, offset: int) -> None:
    game = load_game("hearts")
    table = Orchestrator(game, [FirstLegalAgent() for _ in hooks.SEATS], SeedTree(17))
    initial = table.initial_state()
    state, setup = game.hooks.setup(initial, table.registry.deck(deal), deal)
    log = EventLog.begin(initial).append(setup)
    dealt = [state.zone(zone).cards for zone in hooks.HANDS]
    passed = [hand[:rules.PASS_SIZE] for hand in dealt]
    rng = table.registry.stream(deal, "chance")
    for seat in hooks.SEATS:
        for card in passed[seat]:
            assert game.hooks.actor(state) == seat
            state, events = game.hooks.apply(state, seat, card, rng)
            log = log.append(events)
        if seat != hooks.SEATS[-1]:
            assert game.hooks.phase(state) == "pass"
            for viewer in hooks.SEATS:
                if viewer == seat:
                    continue
                history = log.for_player(viewer)
                visible_ids = {card for event in history for card in event.get("cards", ())}
                assert visible_ids.isdisjoint(passed[seat])
                assert game.hooks.observation(state, viewer).visible["trick"] == []
    assert game.hooks.phase(state) == "play"
    for seat in hooks.SEATS:
        source = (seat - offset) % len(hooks.SEATS)
        kept = dealt[seat][rules.PASS_SIZE:]
        assert state.zone(hooks.HANDS[seat]).cards == (*kept, *passed[source])
        assert state.zone(hooks.PASSES[seat]).count == 0
        visible_ids = {
            card for event in log.for_player(seat) for card in event.get("cards", ())
        }
        assert set(passed[source]) <= visible_ids
    actor = game.hooks.actor(state)
    assert actor is not None
    assert game.hooks.legal_actions(state, actor).actions == french52_cards(("2", "c"))
    assert EventLog.from_json(log.to_json()).replay(state.deck) == state


@pytest.mark.parametrize("deal", [0, 3])
def test_complete_hand_conserves_cards_and_records_each_trick(deal: int) -> None:
    game = load_game("hearts")
    table = Orchestrator(game, [FirstLegalAgent() for _ in hooks.SEATS], SeedTree(17))
    outcome, final, log = table.run_episode(deal)
    assert game.hooks.phase(final) == "settle"
    assert set(final.placed_instances()) == set(map(int, game.spec.instances()))
    assert EventLog.from_json(log.to_json()).replay(final.deck) == final
    assert outcome.payoffs == {
        seat: -float(points)
        for seat, points in enumerate(game.hooks.observation(final, 0).visible["points"])
    }
    plays = [event.public for event in log.events if event.op == "hearts_play"]
    assert len(plays) == game.spec.n_instances
    assert plays[0]["card"] == {"rank": "2", "suit": "c"}
    resolved = [play for play in plays if "winner" in play]
    assert len(resolved) == rules.HAND_SIZE
    assert sum(trick["points"] for trick in resolved) == rules.MOON_POINTS
    assert all(plays[index + 1]["seat"] == plays[index]["winner"]
               for index in range(3, len(plays) - 1, len(hooks.SEATS)))
    assert any(event.op == "hearts_pass_complete" for event in log.events) == (deal == 0)
