"""Tests for the rule agents: basic strategy, Hi-Lo counting, and baccarat."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.registry import build
from gnn_cards.agents.rules.baccarat import BACCARAT_SIDES, BaccaratAgent
from gnn_cards.agents.rules.blackjack_basic import (
    BlackjackBasicStrategyAgent,
    BlackjackView,
    basic_strategy_action,
    read_blackjack_view,
)
from gnn_cards.agents.rules.blackjack_counting import (
    HiLoCountingAgent,
    default_bet_ramp,
    hi_lo_value,
    index_play,
)
from gnn_cards.api import GameInfo, LegalActions, Observation, PublicOrPrivateEvent
from gnn_cards.core.rng import SeedTree

GAME = GameInfo(name="blackjack", n_players=1, deck="french52")

ALL_ACTIONS = LegalActions(actions=("hit", "stand", "double", "split", "surrender"))
BASIC_ACTIONS = LegalActions(actions=("hit", "stand", "double", "split"))


def _blackjack_observation(
    total: int,
    soft: bool,
    dealer: int,
    pair: int | None = None,
) -> Observation:
    private: dict[str, object] = {
        "player_total": total,
        "soft": soft,
        "dealer_upcard": dealer,
    }
    if pair is not None:
        private["pair_rank"] = pair
    return Observation(player=0, visible={}, private=private)


def _reset(agent: object, seed: int = 11) -> None:
    agent.reset(0, GAME, SeedTree(root_seed=seed).generator("blackjack"))  # type: ignore[attr-defined]


def test_declared_chart_cells() -> None:
    """Cells stated in the module docstring and the hard/soft/pair tables."""
    assert basic_strategy_action(16, False, 10) == "surrender"
    assert basic_strategy_action(16, False, 9) == "surrender"
    assert basic_strategy_action(16, False, 11) == "surrender"
    assert basic_strategy_action(15, False, 10) == "surrender"
    # Hard 15 hits against 7-9 and against an ace (S17); only the ten surrenders.
    assert basic_strategy_action(15, False, 7) == "hit"
    assert basic_strategy_action(15, False, 8) == "hit"
    assert basic_strategy_action(15, False, 9) == "hit"
    assert basic_strategy_action(15, False, 11) == "hit"
    # Hard 17 stands; the surrender set is exactly the late-surrender set.
    assert basic_strategy_action(17, False, 11) == "stand"
    # Doubling range for hard totals.
    assert basic_strategy_action(9, False, 3) == "double"
    assert basic_strategy_action(9, False, 2) == "hit"
    assert basic_strategy_action(10, False, 9) == "double"
    assert basic_strategy_action(10, False, 10) == "hit"
    assert basic_strategy_action(11, False, 10) == "double"
    assert basic_strategy_action(11, False, 11) == "hit"
    # Standing range for stiffs.
    assert basic_strategy_action(12, False, 4) == "stand"
    assert basic_strategy_action(12, False, 3) == "hit"
    assert basic_strategy_action(16, False, 6) == "stand"
    # Soft hands.
    assert basic_strategy_action(18, True, 2) == "stand"
    assert basic_strategy_action(18, True, 6) == "double"
    assert basic_strategy_action(18, True, 9) == "hit"
    assert basic_strategy_action(17, True, 3) == "double"
    assert basic_strategy_action(19, True, 6) == "stand"
    # Pairs.
    assert basic_strategy_action(8, False, 5, pair_rank=8) == "split"
    assert basic_strategy_action(4, False, 4, pair_rank=2) == "split"
    assert basic_strategy_action(8, False, 10, pair_rank=4) == "hit"
    assert basic_strategy_action(20, False, 6, pair_rank=10) == "stand"
    assert basic_strategy_action(12, False, 3, pair_rank=11) == "split"


def test_view_reader_and_validation() -> None:
    view = read_blackjack_view(_blackjack_observation(18, True, "A"))
    assert view == BlackjackView(player_total=18, soft=True, dealer_upcard=11)
    with pytest.raises(ValueError, match="missing keys"):
        read_blackjack_view(Observation(player=0, visible={"player_total": 18}))
    with pytest.raises(ValueError):
        read_blackjack_view(
            Observation(player=0, visible={"player_total": 18, "soft": "yes", "dealer_upcard": 5})
        )
    with pytest.raises(ValueError):
        BlackjackView(player_total=22, soft=False, dealer_upcard=5)


def test_basic_agent_uses_the_chart_and_falls_back_when_illegal() -> None:
    agent = BlackjackBasicStrategyAgent()
    _reset(agent)
    assert agent.act(_blackjack_observation(16, False, 10), ALL_ACTIONS) == "surrender"
    # Doubling is unavailable: the chart's ``D`` falls back to hit.
    assert agent.act(_blackjack_observation(11, False, 6), LegalActions(("hit", "stand"))) == "hit"
    assert agent.act(_blackjack_observation(17, False, 11), BASIC_ACTIONS) == "stand"
    # A pair is split when the split action is offered.
    assert agent.act(_blackjack_observation(8, False, 10, pair=8), BASIC_ACTIONS) == "split"
    # Without pair information an even total is not split implicitly.
    assert agent.act(_blackjack_observation(10, False, 6), BASIC_ACTIONS) == "double"


def test_rule_agents_respect_masked_actions() -> None:
    legal = LegalActions(("double", "stand", "hit"), np.array([False, False, True]))
    for blackjack in (BlackjackBasicStrategyAgent(), HiLoCountingAgent()):
        _reset(blackjack)
        assert blackjack.act(_blackjack_observation(11, False, 6), legal) == "hit"
    wager = LegalActions(("banker", "player"), np.array([False, True]))
    assert BaccaratAgent("banker").act(Observation(player=0, visible={}), wager) == "player"


def test_chart_is_deterministic_across_repeated_calls() -> None:
    agent = build("blackjack-basic")
    _reset(agent)
    observation = _blackjack_observation(16, False, 8)
    assert {agent.act(observation, BASIC_ACTIONS) for _ in range(20)} == {"hit"}


def test_hi_lo_values_and_index_plays() -> None:
    assert [hi_lo_value(rank) for rank in (2, 6, 7, 9, 10, 11)] == [1, 1, 0, 0, -1, -1]
    with pytest.raises(ValueError):
        hi_lo_value(1)
    assert index_play(16, False, 10, true_count=0.0) == "stand"
    assert index_play(16, False, 10, true_count=-1.0) is None
    assert index_play(15, False, 10, true_count=4.0) == "stand"
    assert index_play(15, False, 10, true_count=3.9) is None
    assert index_play(12, False, 3, true_count=2.0) == "stand"
    assert index_play(18, True, 2, true_count=1.0) == "double"
    assert index_play(10, False, 6, true_count=9.0, pair_rank=10) is None


def test_bet_ramp_is_monotone() -> None:
    units = [default_bet_ramp(count) for count in (-2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 9.0)]
    assert units == sorted(units)
    assert units[0] == 1 and units[-1] == 8


def test_hi_lo_accumulates_ranks_and_applies_index_plays() -> None:
    agent = HiLoCountingAgent(decks_remaining=6.0)
    _reset(agent)
    assert agent.running_count == 0
    for rank in (10, 6, 2, 11, 7):
        agent.observe(PublicOrPrivateEvent(event={"kind": "reveal", "rank": rank}))
    assert agent.running_count == -1 + 1 + 1 - 1 + 0
    assert agent.running_count == 0
    agent.observe(PublicOrPrivateEvent(event={"kind": "reveal", "ranks": [10, 10, 10, 10]}))
    assert agent.running_count == -4
    assert agent.bet_units(-4.0 / 6.0) == 1
    # An index play overrides the chart when the count clears its threshold.
    observation = _blackjack_observation(16, False, 10)
    observation = Observation(
        player=0,
        visible={},
        private={**observation.private, "hi_lo_running_count": 6, "decks_remaining": 1.0},
    )
    assert agent.act(observation, BASIC_ACTIONS) == "stand"
    # Without the count override the chart stands on 16 vs 10 anyway; 15 vs 10
    # is the cell the index play changes.
    fifteen = Observation(
        player=0,
        visible={},
        private={
            "player_total": 15,
            "soft": False,
            "dealer_upcard": 10,
            "hi_lo_running_count": 8,
            "decks_remaining": 1.0,
        },
    )
    assert agent.act(fifteen, BASIC_ACTIONS) == "stand"
    low = Observation(player=0, visible={}, private={**fifteen.private, "hi_lo_running_count": 0})
    assert agent.act(low, ALL_ACTIONS) == "surrender"


def test_hilo_reset_clears_the_count() -> None:
    agent = HiLoCountingAgent()
    agent.observe(PublicOrPrivateEvent(event={"rank": 10}))
    assert agent.running_count == -1
    _reset(agent)
    assert agent.running_count == 0
    assert agent.bet_units(1.5) == 2


def test_baccarat_baselines() -> None:
    for side in BACCARAT_SIDES:
        agent = BaccaratAgent(side)
        _reset(agent)
        legal = LegalActions(actions=("player", "banker", "tie"))
        assert agent.act(Observation(player=0, visible={}), legal) == side
    with pytest.raises(ValueError):
        BaccaratAgent("dealer")
    assert isinstance(build("baccarat-tie"), BaccaratAgent)
    assert build("baccarat-tie").side == "tie"
