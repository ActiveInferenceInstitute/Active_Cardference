"""Klondike stock order, visibility, placement, and settlement via GameHooks."""

from __future__ import annotations

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import SeedTree
from gnn_cards.core.visibility import visible_instances
from gnn_cards.core.zones import State
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.eval.card_ids import french52_cards
from gnn_cards.games import load_game
from gnn_cards.games.klondike import hooks


def _placed(initial: State, placements: dict[str, tuple[int, ...]]) -> State:
    used = {card for cards in placements.values() for card in cards}
    stock = tuple(card for card in initial.zone(hooks.STOCK).cards if card not in used)
    cards_by_zone = {hooks.STOCK: stock, **placements}
    return initial.update_zones({
        zone: initial.zone(zone).with_cards(cards) for zone, cards in cards_by_zone.items()
    })


def test_standard_deal_hides_stock_covered_cards_and_lower_waste() -> None:
    game = load_game("klondike")
    table = Orchestrator(game, [FirstLegalAgent()], SeedTree(9))
    initial = table.initial_state()
    state, setup = game.hooks.setup(initial, table.registry.deck(0), 0)
    opening = game.hooks.observation(state, 0)
    assert game.n_players == 1
    assert opening.private["hand"] == []
    assert opening.visible["stock_count"] == 24
    assert opening.visible["waste"] == []
    assert [column["face_down_count"] for column in opening.visible["tableau"]] == list(range(7))
    assert all(len(column["face_up"]) == 1 for column in opening.visible["tableau"])
    hidden = set(state.zone(hooks.STOCK).cards)
    hidden.update(card for name in hooks.COVERED.values() for card in state.zone(name).cards)
    log = EventLog.begin(initial).append(setup)
    visible = {card for event in log.for_player(0) for card in event.get("cards", ())}
    assert len(visible) == len(hooks.TABLEAU)
    assert visible.isdisjoint(hidden)

    stock = state.zone(hooks.STOCK).cards
    rng = table.registry.stream(0, "chance")
    for _ in stock:
        state, events = game.hooks.apply(state, 0, "draw", rng)
        log = log.append(events)
    assert visible_instances(state, hooks.WASTE, 0) == stock[:1]
    assert "draw" not in game.hooks.legal_actions(state, 0).actions
    state, events = game.hooks.apply(state, 0, "redeal", rng)
    log = log.append(events)
    assert state.zone(hooks.STOCK).cards == stock
    assert visible_instances(state, hooks.STOCK, 0) == ()
    assert game.hooks.observation(state, 0).visible["redeals_remaining"] == 1
    assert EventLog.from_json(log.to_json()).replay(state.deck) == state


def test_unseen_card_swap_preserves_observation_and_legal_mask() -> None:
    game = load_game("klondike")
    table = Orchestrator(game, [FirstLegalAgent()], SeedTree(9))
    state, _ = game.hooks.setup(table.initial_state(), table.registry.deck(0), 0)
    stock = state.zone(hooks.STOCK)
    covered = state.zone(hooks.COVERED[hooks.TABLEAU[1]])
    assert stock.top is not None and covered.top is not None
    swapped = state.update_zones({
        stock.id: stock.with_cards((*stock.cards[:-1], covered.top)),
        covered.id: covered.with_cards((stock.top,)),
    })
    assert game.hooks.observation(state, 0) == game.hooks.observation(swapped, 0)
    legal = game.hooks.legal_actions(state, 0)
    assert legal.actions == game.hooks.legal_actions(swapped, 0).actions


def test_tableau_suffix_alternates_color_and_flips_exposed_covered_card() -> None:
    game = load_game("klondike")
    table = Orchestrator(game, [FirstLegalAgent()], SeedTree(9))
    source, target, wrong_color = hooks.TABLEAU[:3]
    seven, six, eight, covered, red_eight = french52_cards(
        ("7", "h"), ("6", "s"), ("8", "c"), ("J", "c"), ("8", "d")
    )
    before = _placed(table.initial_state(), {
        source: (seven, six), target: (eight,), wrong_color: (red_eight,),
        hooks.COVERED[source]: (covered,),
    })
    action = f"move:{source}:2:{target}"
    legal = game.hooks.legal_actions(before, 0).actions
    assert action in legal
    assert f"move:{source}:2:{wrong_color}" not in legal
    assert f"move:{source}:2:{hooks.TABLEAU[3]}" not in legal
    assert f"move:{source}:1:{target}" not in legal
    assert action in game.hooks.observation(before, 0).visible["action_labels"]
    after, events = game.hooks.apply(before, 0, action, table.registry.stream(0, "chance"))
    assert before.zone(hooks.COVERED[source]).cards == (covered,)
    assert after.zone(hooks.COVERED[source]).count == 0
    assert after.zone(source).cards == (covered,)
    assert after.zone(target).cards == (eight, seven, six)
    assert EventLog.begin(before).append(events).replay(after.deck) == after


def test_foundations_use_ace_low_and_last_card_wins_at_the_move_limit() -> None:
    game = load_game("klondike")
    table = Orchestrator(game, [FirstLegalAgent()], SeedTree(9))
    domain = game.spec.attributes["rank"]
    ranks = ("A", *map(str, domain[:-1]))
    foundations = {
        zone: french52_cards(*((rank, suit) for rank in ranks))
        for suit, zone in hooks.FOUNDATIONS.items()
    }
    last = foundations[hooks.FOUNDATIONS["s"]][-1:]
    foundations[hooks.FOUNDATIONS["s"]] = foundations[hooks.FOUNDATIONS["s"]][:-1]
    state = _placed(table.initial_state(), {**foundations, hooks.WASTE: last})
    bounded = hooks.KlondikeHooks(max_redeals=0, move_limit=1)
    actions = bounded.legal_actions(state, 0).actions
    assert "move:waste:1:foundation_s" in actions
    assert "move:foundation_c:1:tableau_1" in actions
    assert "move:waste:1:foundation_c" not in actions
    state, _ = bounded.apply(
        state, 0, "move:waste:1:foundation_s", table.registry.stream(0, "chance")
    )
    assert bounded.is_terminal(state)
    assert bounded.observation(state, 0).visible["status"] == "won"
    assert bounded.payoffs(state) == {0: 1.0}


def test_stall_move_limit_and_full_episode_replay() -> None:
    game = load_game("klondike")
    table = Orchestrator(game, [FirstLegalAgent()], SeedTree(9))
    initial = table.initial_state()
    remaining, = french52_cards(("7", "h"))
    stock = tuple(card for card in initial.zone(hooks.STOCK).cards if card != remaining)
    state = _placed(initial, {hooks.WASTE: stock})
    no_redeals = hooks.KlondikeHooks(max_redeals=0, move_limit=10)
    rng = table.registry.stream(0, "chance")
    stalled, _ = no_redeals.apply(state, 0, "draw", rng)
    assert no_redeals.observation(stalled, 0).visible["status"] == "stalled"
    assert no_redeals.payoffs(stalled) == {0: 0.0}

    one_move = hooks.KlondikeHooks(max_redeals=2, move_limit=1)
    state, _ = one_move.setup(initial, table.registry.deck(0), 0)
    capped, _ = one_move.apply(state, 0, "draw", rng)
    assert one_move.observation(capped, 0).visible["status"] == "move_limit"
    assert one_move.payoffs(capped) == {0: 0.0}

    result, final, log = table.run_episode(0)
    assert game.hooks.is_terminal(final)
    assert result.payoffs[0] in (0.0, 1.0)
    assert final.counters.get(hooks.MOVES) <= game.params["move_limit"]
    assert set(final.placed_instances()) == set(map(int, game.spec.instances()))
    assert EventLog.from_json(log.to_json()).replay(final.deck) == final
