"""Kuhn: the betting tree, the engine path, the AIF surface, and the loader.

The rule core's tree is small enough to check exhaustively: every decision node's
action table, every successor, and the payoff of every terminal node. The engine
is then driven along each line by hand and compared against the rule core on the
same cards, and a real episode is played with the trivial agents.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, ComputeBudget, LegalActions, Observation
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import load_game
from gnn_cards.games.kuhn import (
    NODE,
    action_map,
    actions,
    actor,
    history,
    observation_encoder,
    outcome_index,
    play_out,
    rank_keys,
    terminal_payoffs,
)
from gnn_cards.games.kuhn import hooks as kuhn_hooks
from gnn_cards.games.kuhn.rules import CARD_LABELS, DECISIONS, HISTORIES, NEXT_NODE

SEED = 4242
# kuhn3 is explicit(J, Q, K) with one copy each, so the instance id is the type id.
J, Q, K = 0, 1, 2


class ScriptedAgent:
    """An agent that follows one rule-core policy from its observation."""

    compute_budget = ComputeBudget(wall_ms=None)

    def __init__(self, policy: Callable[[int, tuple[str, ...]], str]) -> None:
        self.policy = policy

    def reset(self, seat: int, game_info: object, rng: object) -> None:
        self.seat = seat

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        node = int(obs.visible["node"])
        action = self.policy(node, tuple(obs.visible["history"]))
        assert action in legal.actions, (action, legal.actions)
        return action

    def end_episode(self, payoff: float) -> None:
        self.payoff = payoff

LINES = {
    ("pass", "pass"): (3, "showdown"),
    ("bet", "fold"): (5, "seat 0 takes the ante"),
    ("bet", "call"): (6, "showdown for antes and bets"),
    ("pass", "bet", "fold"): (7, "seat 1 takes the ante"),
    ("pass", "bet", "call"): (8, "showdown for antes and bets"),
}


def _hooks() -> kuhn_hooks.KuhnHooks:
    return kuhn_hooks.KuhnHooks()


def _state_with_hands(cards: tuple[int, int]) -> State:
    """Build a Kuhn state with two known hands and the third card undealt."""
    game = load_game("kuhn")
    zones = {zone.id: zone for zone in game.zones}
    rest = tuple(int(card) for card in game.spec.instances() if int(card) not in cards)
    return State(
        deck=game.spec,
        zones={
            "deck": zones["deck"].with_cards(rest),
            "hand[0]": zones["hand[0]"].with_cards((cards[0],)),
            "hand[1]": zones["hand[1]"].with_cards((cards[1],)),
        },
        n_players=2,
    )


def _apply(state: State, actions_played: tuple[str, ...]) -> State:
    hooks = _hooks()
    for action in actions_played:
        seat = hooks.actor(state)
        assert seat is not None
        state, _ = hooks.apply(state, seat, action, CRNRegistry(SeedTree(SEED)).stream(0, "chance"))
    return state


def test_the_tree_is_complete_and_consistent() -> None:
    assert len(HISTORIES) == len(set(HISTORIES)) == 9
    assert set(DECISIONS) | {3, 5, 6, 7, 8} == set(range(len(HISTORIES)))
    for node, (seat, names) in DECISIONS.items():
        assert actor(node) == seat
        assert actions(node) == names
        assert seat in (0, 1)
        assert names
        for name in names:
            assert (node, name) in NEXT_NODE
    for node in (3, 5, 6, 7, 8):
        assert actor(node) is None
        assert actions(node) == ()
        assert history(node) in LINES
    for (node, name), following in NEXT_NODE.items():
        assert name in actions(node)
        assert following in range(len(HISTORIES))
        assert history(following) == (*history(node), name)
    assert CARD_LABELS == ("J", "Q", "K")


def test_showdown_and_fold_payoffs() -> None:
    assert terminal_payoffs(5, (0, 2)) == (1.0, -1.0)
    assert terminal_payoffs(7, (2, 0)) == (-1.0, 1.0)
    assert terminal_payoffs(3, (0, 1)) == (-1.0, 1.0)
    assert terminal_payoffs(6, (2, 0)) == (2.0, -2.0)
    assert terminal_payoffs(8, (0, 2)) == (-2.0, 2.0)
    with pytest.raises(ValueError, match="not terminal"):
        terminal_payoffs(0, (0, 1))
    with pytest.raises(ValueError, match="cannot tie"):
        terminal_payoffs(3, (1, 1))


def test_outcome_index_matches_the_documented_order() -> None:
    assert outcome_index(-2.0) == 1
    assert outcome_index(-1.0) == 2
    assert outcome_index(1.0) == 3
    assert outcome_index(2.0) == 4
    with pytest.raises(ValueError, match="not one of"):
        outcome_index(3.0)


@pytest.mark.parametrize("line", list(LINES))
def test_the_engine_plays_every_line_with_the_expected_payoff(line: tuple[str, ...]) -> None:
    node, _ = LINES[line]
    # J for seat 0 against K for seat 1: seat 0 loses every showdown.
    state = _apply(_state_with_hands((J, K)), line)
    hooks = _hooks()
    assert state.counters.get(NODE) == node
    assert history(node) == line
    assert hooks.is_terminal(state)
    payoffs = hooks.payoffs(state)
    if line in (("bet", "fold"),):
        assert payoffs == {0: 1.0, 1: -1.0}
    elif line in (("bet", "call"), ("pass", "bet", "call")):
        assert payoffs == {0: -2.0, 1: 2.0}
    else:
        assert payoffs == {0: -1.0, 1: 1.0}


def test_the_engine_and_the_rule_core_agree_on_every_deal() -> None:
    game = load_game("kuhn")
    registry = CRNRegistry(SeedTree(SEED))

    def aggressive(node: int, bet_history: tuple[str, ...]) -> str:
        del bet_history
        return "bet" if "bet" in actions(node) else "call"

    def passive(node: int, bet_history: tuple[str, ...]) -> str:
        del bet_history
        return "pass" if "pass" in actions(node) else "call"

    for deal_id in range(3):
        shuffled = list(
            fisher_yates([int(card) for card in game.spec.instances()], registry.deck(deal_id))
        )
        # setup deals from the top of the stack, which is its last element
        cards = (shuffled[2], shuffled[1])
        line = play_out(cards, aggressive, passive, rank_keys(game.spec))
        orchestrator = Orchestrator(
            game,
            [ScriptedAgent(aggressive), ScriptedAgent(passive)],
            SeedTree(SEED),
            stream_events=False,
        )
        result, state, _ = orchestrator.run_episode(deal_id)
        assert state.counters.get(NODE) == line.node, (deal_id, cards, line)
        assert dict(result.payoffs) == {
            0: line.seat_zero_payoff,
            1: -line.seat_zero_payoff,
        }
        assert result.metadata["decisions"] == len(line.history)


def test_legal_actions_are_the_canonical_table_per_node() -> None:
    hooks = _hooks()
    opening = _state_with_hands((J, K))
    assert hooks.legal_actions(opening, 0).actions == ("pass", "bet")
    with pytest.raises(HookContractError, match="not seat 1's"):
        hooks.legal_actions(opening, 1)
    facing_bet = _apply(opening, ("bet",))
    assert hooks.legal_actions(facing_bet, 1).actions == ("fold", "call")
    terminal = _apply(opening, ("bet", "fold"))
    with pytest.raises(HookContractError, match="terminal"):
        hooks.legal_actions(terminal, 0)


def test_action_map_decodes_positionally_at_the_current_decision() -> None:
    hooks = _hooks()
    opening = _state_with_hands((J, K))
    hooks.legal_actions(opening, 0)
    assert action_map((0, 0, 0)) == "pass"
    assert action_map((0, 0, 1)) == "bet"
    facing_bet = _apply(opening, ("bet",))
    hooks.legal_actions(facing_bet, 1)
    assert action_map((0, 0, 0)) == "fold"
    assert action_map((0, 0, 1)) == "call"
    with pytest.raises(HookContractError, match="outside the decision"):
        action_map((0, 0, 2))
    decoder = hooks.action_map_for(facing_bet)
    assert decoder((1, 1)) == "call"


def test_action_map_without_a_decision_context_is_an_error() -> None:
    kuhn_hooks._DECISION.set(None)
    with pytest.raises(HookContractError, match="no decision context"):
        action_map((0, 0, 1))


def test_observation_encoder_returns_one_index_per_modality() -> None:
    hooks = _hooks()
    opening = _state_with_hands((K, J))
    observation = hooks.observation(opening, 0)
    assert observation.private["card"] == {"rank": "K"}
    assert observation.private["model_observation_index"] == 2
    assert observation.private["model_observation_indices"] == [2, 0, 0]
    assert observation.visible["history"] == []
    assert observation.visible["actor"] == 0
    assert observation_encoder(observation, None) == [2, 0, 0]
    settled = _apply(opening, ("pass", "pass"))
    finished = hooks.observation(settled, 0)
    assert finished.private["model_observation_indices"] == [2, 0, outcome_index(1.0)]
    assert finished.visible["settled"] is True


def test_an_episode_plays_with_trivial_agents_and_replays() -> None:
    game = load_game("kuhn")
    orchestrator = Orchestrator(
        game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(SEED), stream_events=False
    )
    result, state, _ = orchestrator.run_episode(0)
    assert sorted(result.payoffs) == [0, 1]
    assert abs(sum(result.payoffs.values())) < 1e-12
    assert set(result.payoffs.values()) <= {-2.0, -1.0, 1.0, 2.0}
    assert state.counters.get(NODE) in {3, 5, 6, 7, 8}
    assert result.metadata["steps"] == result.metadata["decisions"]


def test_the_loader_resolves_kuhn() -> None:
    game = load_game("kuhn")
    assert game.name == "kuhn"
    assert game.n_players == 2
    assert game.deck == "kuhn3"
    assert [zone.id for zone in game.zones] == ["deck", "hand[0]", "hand[1]"]
    assert [phase.name for phase in game.phases] == ["deal", "play", "settle"]
    assert game.spec.n_instances == 3
    assert game.rules["ante"] == 1
