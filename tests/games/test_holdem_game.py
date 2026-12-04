"""Replay, information parity and fixed-limit rules through the Hold'em hooks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core.log import EventLog
from gnn_cards.core.rng import SeedTree, fisher_yates
from gnn_cards.core.zones import Counters
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.eval.card_ids import french52_cards
from gnn_cards.eval.evaluators import seven_card_key
from gnn_cards.games import load_game
from gnn_cards.games.holdem import hooks, rules


class ScriptedAgent(FirstLegalAgent):
    def __init__(self, actions: Sequence[Action]) -> None:
        super().__init__()
        self.script = iter(actions)
        self.decisions: list[tuple[Observation, LegalActions]] = []

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        self.decisions.append((obs, legal))
        return next(self.script)


def test_holdem_plays_every_street_and_replays_the_same_physical_deal() -> None:
    first = ScriptedAgent(["call", "bet", "raise", "check"])
    second = ScriptedAgent(["check", "check", "call", "bet", "call", "check"])
    game = load_game("holdem")
    table = Orchestrator(game, [first, second], SeedTree(7))
    result, final, log = table.run_episode(0)
    assert table.replay(result) == final
    assert len(final.placed_instances()) == game.spec.n_instances

    deck = tuple(map(int, game.spec.instances()))
    order = tuple(reversed(fisher_yates(deck, table.registry.deck(0))))
    assert final.zone("hand[0]").cards == (order[1], order[3])
    assert final.zone("hand[1]").cards == (order[0], order[2])
    assert final.zone("burn").cards == (order[4], order[8], order[10])
    assert final.zone("board").cards == (*order[5:8], order[9], order[11])

    opening, opening_legal = first.decisions[0]
    option, option_legal = second.decisions[0]
    assert opening.visible["contributions"] == (1, 2)
    assert opening.visible["to_call"] == 1
    assert opening_legal.actions == ("call", "raise", "fold")
    assert option.visible["contributions"] == (2, 2)
    assert option_legal.actions == ("check", "raise")
    assert [obs.visible["phase"] for obs, _ in first.decisions] == [
        "preflop", "flop", "turn", "river"
    ]
    assert [len(obs.visible["board"]) for obs, _ in first.decisions] == [0, 3, 4, 5]

    betting = [event.public for event in log.events if event.op == "betting"]
    assert [(event["seat"], event["action"], event["amount"]) for event in betting] == [
        (0, "call", 1), (1, "check", 0),
        (1, "check", 0), (0, "bet", 2), (1, "call", 2),
        (1, "bet", 4), (0, "raise", 8), (1, "call", 4),
        (1, "check", 0), (0, "check", 0),
    ]
    board = final.zone("board").cards
    key_a = seven_card_key((*final.zone("hand[0]").cards, *board))
    key_b = seven_card_key((*final.zone("hand[1]").cards, *board))
    net = 12.0 * ((key_a > key_b) - (key_a < key_b))
    assert result.payoffs == {0: net, 1: -net}

    for seat, agent in enumerate((first, second)):
        hidden_hand = set(final.zone(f"hand[{1 - seat}]").cards)
        burn = set(final.zone("burn").cards)
        for obs, _ in agent.decisions:
            assert obs.visible["shown_hands"] == {0: [], 1: []}
            seen = {card for event in obs.history for card in event.get("cards", ())}
            assert seen.isdisjoint(hidden_hand | burn)
        seen_final = {card for event in log.for_player(seat) for card in event.get("cards", ())}
        assert hidden_hand <= seen_final
        assert burn.isdisjoint(seen_final)
        shown = game.hooks.observation(final, seat)
        assert shown.visible["settled"]
        assert all(len(hand) == 2 for hand in shown.visible["shown_hands"].values())


def test_preflop_fold_loses_only_the_folders_blind_and_keeps_cards_private() -> None:
    game = load_game("holdem")
    first, second = ScriptedAgent(["fold"]), ScriptedAgent([])
    table = Orchestrator(game, [first, second], SeedTree(7))
    result, final, log = table.run_episode(0)
    assert result.payoffs == {0: -1.0, 1: 1.0}
    assert table.replay(result) == final
    assert final.zone("board").cards == final.zone("burn").cards == ()
    assert not any(event.op == "reveal" for event in log.events)
    assert game.hooks.observation(final, 0).visible["shown_hands"] == {0: [], 1: []}


def test_configured_button_and_raise_cap_are_used_by_the_loader(tmp_path: Path) -> None:
    path = tmp_path / "holdem" / "game.yaml"
    path.parent.mkdir()
    declared = Path(load_game("holdem").source).read_text(encoding="utf-8")
    declared = declared.replace("button: 0", "button: 1").replace("max_raises: 3", "max_raises: 1")
    path.write_text(declared, encoding="utf-8")
    game = load_game("holdem", games_root=tmp_path)
    first, second = ScriptedAgent(["fold"]), ScriptedAgent(["raise"])
    table = Orchestrator(game, [first, second], SeedTree(7))
    result = table.play_episode(0)
    assert second.decisions[0][0].visible["contributions"] == (2, 1)
    assert first.decisions[0][1].actions == ("call", "fold")
    assert result.payoffs == {0: -2.0, 1: 2.0}


def test_zero_raise_cap_preserves_the_big_blind_check_and_postflop_opening_bet() -> None:
    preflop = rules.BettingRound(actor=0, paid=(1, 2))
    assert preflop.legal_actions(0) == ("call", "fold")
    option = preflop.play("call", bet_size=2, max_raises=0, preflop=True)
    assert option.actor == 1
    assert option.legal_actions(0) == ("check",)
    assert option.play("check", bet_size=2, max_raises=0, preflop=True).actor is None
    assert rules.BettingRound(actor=1).legal_actions(0) == ("check", "bet")


def test_board_only_showdown_splits_the_pot_and_replays() -> None:
    game = load_game("holdem")
    table = Orchestrator(game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(7))
    initial = table.initial_state()
    board = french52_cards(("T", "s"), ("J", "s"), ("Q", "s"), ("K", "s"), ("A", "s"))
    first = french52_cards(("2", "c"), ("2", "d"))
    second = french52_cards(("3", "c"), ("3", "d"))
    stock = initial.zone("deck")
    placed = {*board, *first, *second}
    zones = {
        "deck": stock.with_cards([card for card in stock.cards if card not in placed]),
        "board": initial.zone("board").with_cards(board),
        "hand[0]": initial.zone("hand[0]").with_cards(first),
        "hand[1]": initial.zone("hand[1]").with_cards(second),
    }
    counters = Counters({hooks.STREET: int(hooks.Street.RIVER), "paid[0]": 6, "paid[1]": 6})
    state = initial.update_zones(zones).with_counters(counters)
    final, events = game.hooks.auto_step(state, table.registry.stream(0, "chance"))
    assert game.hooks.payoffs(final) == {0: 0.0, 1: 0.0}
    assert EventLog.begin(state).append(events).replay(table.deck) == final
