"""Five-card draw rules and seat-specific observations through the engine."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, LegalActions, Observation
from gnn_cards.core.rng import SeedTree
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.eval.card_ids import french52_cards
from gnn_cards.eval.evaluators import five_card_key
from gnn_cards.games import load_game
from gnn_cards.games.draw5.rules import net_payoffs, showdown_winner


class ScriptedAgent(FirstLegalAgent):
    def __init__(self, actions: Sequence[Action]) -> None:
        super().__init__()
        self.script = iter(actions)
        self.decisions: list[tuple[Observation, LegalActions]] = []

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        self.decisions.append((obs, legal))
        return next(self.script)


def test_betting_draw_and_showdown_replay() -> None:
    first = ScriptedAgent(["bet", "call", 5, "check", "call"])
    second = ScriptedAgent(["raise", 0, "bet"])
    game = load_game("draw5")
    engine = Orchestrator(game, [first, second], SeedTree(7))
    result, final, log = engine.run_episode(0)
    assert engine.replay(result) == final
    assert len(final.placed_instances()) == final.deck.n_instances

    (open_obs, _), (_, after_raise), (before_draw, draw), (after_draw, _), _ = first.decisions
    assert open_obs.visible["contributions"] == (1, 1)
    assert after_raise.actions == ("call", "fold")
    assert draw.actions == tuple(range(32))
    original = before_draw.private["hand"]
    assert after_draw.private["hand"][:3] == [original[index] for index in (1, 3, 4)]
    assert final.zone("muck").count == 2
    assert after_draw.visible["draw_counts"] == {0: 2, 1: 0}
    assert after_draw.visible["shown_hands"] == {0: [], 1: []}

    opponent_draw, _ = second.decisions[1]
    (drawn,) = [event for event in opponent_draw.history if event["op"] == "draw"]
    assert drawn["draw_count"] == 2
    assert "discard_positions" not in drawn
    assert any(
        event.get("discard_positions") == [0, 2] for event in after_draw.history
    )
    opponent_canaries = set(final.zone("hand[0]").cards) | set(final.zone("muck").cards)
    assert all(
        opponent_canaries.isdisjoint(event.get("cards", ())) for event in opponent_draw.history
    )
    revealed = {card for event in log.for_player(1) for card in event.get("cards", ())}
    assert set(final.zone("hand[0]").cards) <= revealed
    assert set(final.zone("muck").cards).isdisjoint(revealed)

    keys = [five_card_key(final.zone(f"hand[{seat}]").cards) for seat in (0, 1)]
    seat_zero = 9.0 * ((keys[0] > keys[1]) - (keys[0] < keys[1]))
    assert result.payoffs == {0: seat_zero, 1: -seat_zero}
    assert game.hooks.observation(final, 1).visible["shown_hands"][0] == after_draw.private["hand"]


def test_folding_hides_both_hands_and_pays_only_the_opponents_chips() -> None:
    first = ScriptedAgent(["check", "fold"])
    second = ScriptedAgent(["bet"])
    game = load_game("draw5")
    engine = Orchestrator(game, [first, second], SeedTree(7))
    result, final, log = engine.run_episode(0)
    assert result.payoffs == {0: -1.0, 1: 1.0}
    assert engine.replay(result) == final
    assert not any(event.op == "reveal" for event in log.events)
    assert game.hooks.observation(final, 0).visible["shown_hands"] == {0: [], 1: []}


@pytest.mark.parametrize("mask", [0, 31])
def test_draw_extremes_preserve_both_five_card_hands(mask: int) -> None:
    first = ScriptedAgent(["check", mask, "check"])
    second = ScriptedAgent(["check", mask, "check"])
    engine = Orchestrator(load_game("draw5"), [first, second], SeedTree(7))
    _, final, _ = engine.run_episode(0)
    assert final.zone("hand[0]").count == final.zone("hand[1]").count == 5
    assert final.zone("muck").count == 2 * mask.bit_count()
    assert len(final.placed_instances()) == final.deck.n_instances


def test_equal_poker_keys_split_the_pot() -> None:
    first = french52_cards(("A", "c"), ("K", "d"), ("Q", "h"), ("J", "s"), ("T", "c"))
    second = french52_cards(("A", "d"), ("K", "h"), ("Q", "s"), ("J", "c"), ("T", "d"))
    winner = showdown_winner((first, second))
    assert winner is None
    assert net_payoffs((5, 5), winner) == {0: 0.0, 1: 0.0}
