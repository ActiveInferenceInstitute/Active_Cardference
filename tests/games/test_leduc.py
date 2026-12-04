"""Leduc: the betting tree, the engine path, the AIF surface, and the loader.

The rule core's tree is small enough to check exhaustively: every decision node's
bookkeeping and action table against the validation oracle's own rules, every
successor, and the payoff of every terminal node. The engine is then driven along
several lines by the same policy objects the rule core plays and compared against
it on the same deals, and a real episode is played with the trivial agents.
"""

from __future__ import annotations

from collections import Counter

import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, ComputeBudget, LegalActions, Observation
from gnn_cards.core.deck import load_deck
from gnn_cards.core.rng import CRNRegistry, SeedTree, fisher_yates
from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.engine.replay import replay_result, state_digest
from gnn_cards.games import load_game
from gnn_cards.games.leduc import hooks as leduc_hooks
from gnn_cards.games.leduc.hooks import (
    MODALITY_DIMS,
    MODEL_ACTION_LABELS,
    NODE,
    UNSEEN_BOARD,
    action_map,
    model_observation_index,
    observation_encoder,
)
from gnn_cards.games.leduc.rules import (
    BET,
    CALL,
    CHECK,
    FOLD,
    LEDUC_RULES,
    MAX_RAISES,
    NODE_INDEX,
    NODES,
    ORACLE_SYMBOL,
    RAISE,
    SUCCESSORS,
    TERMINAL,
    Policy,
    actions,
    actions_for,
    actor,
    bet_size,
    contributions,
    history,
    is_terminal,
    play_out,
    rank_keys,
    round_of,
    successor,
    symbols,
    terminal_payoffs,
)
from gnn_cards.validation import reference_solvers as reference

SEED = 4242
# leduc6 declares three ranks with two copies each and instances are copy-major:
# 0 J, 1 Q, 2 K, 3 J, 4 Q, 5 K, so type_of(instance) is instance % 3.
J0, J1, Q0, Q1, K0, K1 = 0, 3, 1, 4, 2, 5


class ScriptedAgent:
    """An agent that plays one rule-core policy from its observation."""

    compute_budget = ComputeBudget(wall_ms=None)

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def reset(self, seat: int, game_info: object, rng: object) -> None:
        self.seat = seat

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        node = int(obs.visible["node"])
        action = self.policy(node, history(node))
        assert action in legal.actions, (action, legal.actions)
        return action

    def end_episode(self, payoff: float) -> None:
        self.payoff = payoff


def _hooks() -> leduc_hooks.LeducHooks:
    return leduc_hooks.LeducHooks()


def _state(cards: tuple[int, int] = (K0, J0), board: int = Q0) -> State:
    """Build a Leduc state with two known hands, a known board, and the rest undealt."""
    game = load_game("leduc")
    zones = {zone.id: zone for zone in game.zones}
    used = {cards[0], cards[1], board}
    rest = tuple(card for card in range(game.spec.n_instances) if card not in used)
    return State(
        deck=game.spec,
        zones={
            "deck": zones["deck"].with_cards(rest),
            "hand[0]": zones["hand[0]"].with_cards((cards[0],)),
            "hand[1]": zones["hand[1]"].with_cards((cards[1],)),
            "board": zones["board"].with_cards((board,)),
        },
        n_players=2,
    )


def _apply(state: State, played: tuple[str, ...]) -> State:
    hooks = _hooks()
    for action in played:
        seat = hooks.actor(state)
        assert seat is not None
        state, _ = hooks.apply(state, seat, action, CRNRegistry(SeedTree(SEED)).stream(0, "chance"))
    return state


def test_the_tree_is_complete_and_consistent() -> None:
    assert len(SUCCESSORS) == len(NODES) - 1 == 84
    reached: dict[int, int] = {0: -1}
    for node in NODES:
        if node.kind != "decision":
            assert node.actions == ()
            assert node.seat is None
            assert is_terminal(node.id)
            continue
        assert node.seat == len(node.history) % 2
        assert node.actions == actions_for(to_call=node.to_call, raises=node.raises)
        assert node.to_call == max(node.contributions) - node.contributions[node.seat]
        assert 0 <= node.raises <= MAX_RAISES
        for name in node.actions:
            following = successor(node.id, name)
            assert following not in reached, f"node {following} is reachable twice"
            reached[following] = node.id
    assert set(reached) == set(range(len(NODES)))
    assert len(NODE_INDEX) == len(NODES)
    assert all(NODE_INDEX[(node.round, node.path, node.history)] == node.id for node in NODES)
    assert Counter(node.kind for node in NODES) == {"decision": 36, "fold": 24, "showdown": 25}
    assert len(TERMINAL) == 49
    assert Counter(node.round for node in NODES) == {1: 10, 2: 75}
    assert Counter(node.kind for node in NODES if node.round == 1) == {
        "decision": 6,
        "fold": 4,
    }
    assert len({node.path for node in NODES if node.round == 2}) == 5
    assert len([node for node in NODES if node.round == 2 and node.kind == "decision"]) == 30
    assert all(node.round == 1 or node.path for node in NODES)
    assert all(node.round == 2 or not node.path for node in NODES)


def test_every_transition_keeps_round_path_history_and_chips_straight() -> None:
    for node in NODES:
        assert node.seat is None or node.kind == "decision"
        for name in node.actions:
            following = NODES[successor(node.id, name)]
            assert following.kind == "decision" or is_terminal(following.id)
            assert node.seat is not None
            chips = list(node.contributions)
            if name in (FOLD, CHECK):
                expected_chips = node.contributions
            elif name == "call":
                chips[node.seat] = max(chips)
                expected_chips = tuple(chips)
            else:
                chips[node.seat] = max(chips) + bet_size(node.round)
                expected_chips = tuple(chips)
            assert following.contributions == expected_chips
            if following.round == node.round:
                assert following.path == node.path
                assert following.history == (*node.history, name)
            else:
                assert (node.round, following.round) == (1, 2)
                assert following.path == (*node.history, name)
                assert following.history == ()
                assert following.raises == 0
    # A round ends on a fold, on a call, or on a check that follows a check.
    for node in NODES:
        for name in node.actions:
            following = NODES[successor(node.id, name)]
            ended = following.round != node.round or following.kind != "decision"
            second_check = name == CHECK and node.history[-1:] == (CHECK,)
            assert ended == (name in (FOLD, "call") or second_check)


def test_the_action_tables_and_histories_match_the_oracle() -> None:
    for node in NODES:
        if node.kind != "decision":
            continue
        raises, to_call = reference._leduc_history_state(symbols(node.history), node.round)
        assert (node.raises, node.to_call) == (raises, to_call), node
        assert tuple(ORACLE_SYMBOL[name] for name in node.actions) == reference._leduc_actions(
            raises, to_call
        ), node
    decisions = [node for node in NODES if node.kind == "decision"]
    assert sorted({symbols(node.history) for node in decisions if node.round == 1}) == list(
        reference._LEDUC_DECISION_HISTORIES
    )
    assert sorted({symbols(node.history) for node in decisions if node.round == 2}) == list(
        reference._LEDUC_DECISION_HISTORIES
    )
    assert sorted({symbols(node.path) for node in NODES if node.round == 2}) == list(
        reference._LEDUC_ROUND_TWO_HISTORIES
    )
    assert len([node for node in decisions if node.round == 2]) == len(
        reference._LEDUC_ROUND_TWO_HISTORIES
    ) * len(reference._LEDUC_DECISION_HISTORIES)


def test_fold_payoffs_follow_the_contributions() -> None:
    ranks = rank_keys(load_deck("leduc6"))
    # Seat 1 folds facing seat 0's opening bet: seat 1 loses its ante, seat 0 wins 1.
    facing = successor(NODE_INDEX[(1, (), ())], "bet")
    assert actor(facing) == 1
    folded = successor(facing, FOLD)
    assert contributions(folded) == (3, 1)
    assert terminal_payoffs(folded, (K0, J0), Q0, ranks) == (1.0, -1.0)
    # Seat 0 folds facing seat 1's bet after its own check: seat 0 loses its ante.
    facing = successor(successor(NODE_INDEX[(1, (), ())], CHECK), "bet")
    assert actor(facing) == 0
    folded = successor(facing, FOLD)
    assert contributions(folded) == (1, 3)
    assert terminal_payoffs(folded, (K0, J0), Q0, ranks) == (-1.0, 1.0)
    # A round-2 fold settles the round-1 chips too: bet, call, bet, fold.
    second = successor(successor(NODE_INDEX[(1, (), ())], "bet"), "call")
    assert round_of(second) == 2 and contributions(second) == (3, 3)
    facing = successor(second, "bet")
    assert contributions(facing) == (7, 3)
    folded = successor(facing, FOLD)
    assert contributions(folded) == (7, 3)
    assert terminal_payoffs(folded, (K0, J0), Q0, ranks) == (3.0, -3.0)
    with pytest.raises(ValueError, match="not terminal"):
        terminal_payoffs(0, (K0, J0), Q0, ranks)
    with pytest.raises(ValueError, match="one card to each seat"):
        terminal_payoffs(folded, (K0,), Q0, ranks)


def test_showdown_payoffs_pair_first_and_rank_second() -> None:
    ranks = rank_keys(load_deck("leduc6"))
    assert ranks == {J0: 0, J1: 0, Q0: 1, Q1: 1, K0: 2, K1: 2}
    # Check, check in both rounds is a showdown for the antes.
    second = successor(successor(NODE_INDEX[(1, (), ())], CHECK), CHECK)
    assert round_of(second) == 2
    showdown = successor(successor(second, CHECK), CHECK)
    assert showdown in TERMINAL
    assert contributions(showdown) == (1, 1)
    # A pair beats a high card: seat 1 holds K but seat 0 paired the Q board.
    assert terminal_payoffs(showdown, (Q0, K0), Q1, ranks) == (1.0, -1.0)
    # With no pair, rank decides: seat 1's K beats seat 0's J.
    assert terminal_payoffs(showdown, (J0, K0), Q1, ranks) == (-1.0, 1.0)
    # Equal ranks push, board or no board.
    assert terminal_payoffs(showdown, (J0, J1), Q1, ranks) == (0.0, 0.0)
    # A round-1 bet and call makes the same showdown worth 3 each.
    second = successor(successor(NODE_INDEX[(1, (), ())], "bet"), "call")
    showdown = successor(successor(second, CHECK), CHECK)
    assert contributions(showdown) == (3, 3)
    assert terminal_payoffs(showdown, (J0, J1), Q1, ranks) == (0.0, 0.0)
    assert terminal_payoffs(showdown, (Q0, K0), Q1, ranks) == (3.0, -3.0)
    # A round-2 bet and call is worth 7 each.
    showdown = successor(successor(second, "bet"), "call")
    assert contributions(showdown) == (7, 7)
    assert terminal_payoffs(showdown, (Q0, K0), Q1, ranks) == (7.0, -7.0)


def _aggressive(node: int, _history: tuple[str, ...]) -> str:
    for preferred in (RAISE, "bet", "call"):
        if preferred in actions(node):
            return preferred
    raise AssertionError(f"no aggressive action at node {node}")


def _passive(node: int, _history: tuple[str, ...]) -> str:
    return CHECK if CHECK in actions(node) else "call"


def _folds_in_round_two(node: int, _history: tuple[str, ...]) -> str:
    if FOLD in actions(node) and round_of(node) == 2:
        return FOLD
    return CHECK if CHECK in actions(node) else "call"


def _folds(node: int, _history: tuple[str, ...]) -> str:
    if FOLD in actions(node):
        return FOLD
    return CHECK if CHECK in actions(node) else "call"


PROFILE_PAIRS: tuple[tuple[Policy, Policy], ...] = (
    (_aggressive, _passive),
    (_passive, _aggressive),
    (_aggressive, _folds),
    (_folds, _aggressive),
    (_aggressive, _folds_in_round_two),
    (_folds_in_round_two, _aggressive),
    (_passive, _folds_in_round_two),
    (_folds_in_round_two, _passive),
)


def test_the_policy_pairs_reach_every_kind_of_ending() -> None:
    ranks = rank_keys(load_deck("leduc6"))
    seen = set()
    for zero, one in PROFILE_PAIRS:
        line = play_out((J0, K0), Q1, zero, one, ranks)
        terminal = NODES[line.node]
        seen.add(f"{terminal.kind}-round-{terminal.round}")
    assert {"fold-round-1", "fold-round-2", "showdown-round-2"} <= seen


@pytest.mark.parametrize("policies", PROFILE_PAIRS)
def test_the_engine_and_the_rule_core_agree_on_every_deal(
    policies: tuple[Policy, Policy],
) -> None:
    game = load_game("leduc")
    ranks = rank_keys(game.spec)
    registry = CRNRegistry(SeedTree(SEED))
    endings: set[str] = set()
    for deal_id in range(8):
        shuffled = list(
            fisher_yates([int(card) for card in game.spec.instances()], registry.deck(deal_id))
        )
        # setup deals from the top of the stack, which is its last element
        cards, board = (shuffled[5], shuffled[4]), shuffled[3]
        line = play_out(cards, board, policies[0], policies[1], ranks)
        orchestrator = Orchestrator(
            game,
            [ScriptedAgent(policies[0]), ScriptedAgent(policies[1])],
            SeedTree(SEED),
            stream_events=False,
        )
        result, state, _ = orchestrator.run_episode(deal_id)
        terminal = NODES[line.node]
        assert state.counters.get(NODE) == line.node, (deal_id, cards, line)
        assert dict(result.payoffs) == {0: line.seat_zero_payoff, 1: -line.seat_zero_payoff}
        assert result.metadata["decisions"] == len(line.history)
        assert (board in state.face_up) is (terminal.round == 2), (deal_id, terminal)
        assert state.counters.get(NODE) in TERMINAL
        endings.add(f"{terminal.kind}-round-{terminal.round}")
    assert len(endings) == 1, f"a deterministic policy pair takes one line, got {endings}"


def test_legal_actions_are_the_canonical_table_per_node() -> None:
    hooks = _hooks()
    opening = _state()
    assert hooks.legal_actions(opening, 0).actions == ("check", "bet")
    with pytest.raises(HookContractError, match="not seat 1's"):
        hooks.legal_actions(opening, 1)
    facing = _apply(opening, ("bet",))
    assert hooks.legal_actions(facing, 1).actions == ("fold", "call", "raise")
    capped = _apply(opening, ("bet", "raise"))
    assert hooks.legal_actions(capped, 0).actions == ("fold", "call")
    terminal = _apply(opening, ("bet", "fold"))
    with pytest.raises(HookContractError, match="terminal"):
        hooks.legal_actions(terminal, 0)


def test_the_board_is_revealed_when_the_first_round_ends() -> None:
    hooks = _hooks()
    opening = _state(board=Q0)
    rng = CRNRegistry(SeedTree(SEED)).stream(0, "chance")
    before = hooks.observation(opening, 0)
    assert before.visible["board"] is None
    assert before.visible["board_index"] == UNSEEN_BOARD
    assert before.visible["round"] == 1
    state, events = hooks.apply(opening, 0, "check", rng)
    assert Q0 not in state.face_up
    assert not [event for event in events if event.op == "reveal"]
    state, events = hooks.apply(state, 1, "check", rng)
    assert Q0 in state.face_up
    assert [event for event in events if event.op == "reveal"]
    after = hooks.observation(state, 0)
    assert after.visible["board"] == {"rank": "Q"}
    # The declared board mapping is none=0, J=1, Q=2, K=3, so a revealed Q is 2.
    assert after.visible["board_index"] == 2
    assert after.visible["round"] == 2
    assert after.visible["history"] == ["check", "check"]
    assert after.visible["node"] == NODE_INDEX[(2, (CHECK, CHECK), ())]


def _state_at(node_id: int) -> State:
    """Return a valid Leduc state whose node counter is ``node_id``."""
    base = _state()
    return base.with_counters(base.counters.add(NODE, node_id))


def test_action_map_translates_the_model_axis_by_meaning_at_every_decision() -> None:
    """Every decision node offers a table and every legal action is reachable.

    The model's control axis is ``(fold, call, raise)``; the engine's tables are
    ``(check, bet)`` with nothing to call and ``(fold, call, raise)`` facing a
    bet. The translation is by meaning, never by position: index 1 is check at
    the first table and call at the second, index 2 is bet at the first and
    raise at the second. An action the table does not offer is returned under
    its engine name for the caller to mask, so a policy row can be translated at
    every node without a positional accident.
    """
    hooks = _hooks()
    decisions = [node for node in NODES if node.kind == "decision"]
    assert len(decisions) == 36
    seen_tables: set[tuple[str, ...]] = set()
    for node in decisions:
        state = _state_at(node.id)
        table = hooks.legal_actions(state, node.seat).actions
        assert table == actions_for(to_call=node.to_call, raises=node.raises)
        seen_tables.add(table)
        expected = {
            "fold": FOLD,
            "call": CHECK if CHECK in table else CALL,
            "raise": BET if BET in table else RAISE,
        }
        for index, label in enumerate(MODEL_ACTION_LABELS):
            assert action_map((index,)) == expected[label], (node.id, table, label)
        decoder = hooks.action_map_for(state)
        for index in range(len(MODEL_ACTION_LABELS)):
            assert decoder((index,)) == action_map((index,))
        translated = {action_map((index,)) for index in range(len(MODEL_ACTION_LABELS))}
        assert set(table) <= translated, (node.id, table, translated)
    assert seen_tables == {("check", "bet"), ("fold", "call", "raise"), ("fold", "call")}


def test_action_map_without_a_decision_context_is_an_error() -> None:
    leduc_hooks._DECISION.set(None)
    with pytest.raises(HookContractError, match="no decision context"):
        action_map((0, 0, 1))


def test_observation_and_encoder_carry_the_model_indices() -> None:
    hooks = _hooks()
    opening = _state(cards=(K0, J0), board=Q0)
    first = hooks.observation(opening, 0)
    assert first.private["card"] == {"rank": "K"}
    assert first.private["card_index"] == 2
    assert first.private["pairs_board"] is False
    # [own card, opponent action, board, outcome]: the opening has no opponent
    # action yet, the board is face down (0) and the hand is ongoing (0).
    assert first.private["model_observation_indices"] == [2, 0, UNSEEN_BOARD, 0]
    assert first.private["model_observation_index"] == model_observation_index(
        2, 0, UNSEEN_BOARD, 0
    )
    assert observation_encoder(first, None) == [2, 0, UNSEEN_BOARD, 0]
    # Seat 1's J does not pair the board either; the board is only visible later.
    assert hooks.observation(opening, 1).visible["board"] is None
    second = _apply(opening, ("check", "check"))
    for seat in (0, 1):
        obs = hooks.observation(second, seat)
        # A revealed Q maps to 2 in the document's board order (none, J, Q, K).
        assert obs.visible["board_index"] == 2
        assert obs.private["model_observation_indices"] == [
            obs.private["card_index"],
            0,
            2,
            0,
        ]
        assert obs.private["model_observation_index"] == model_observation_index(
            int(obs.private["card_index"]), 0, 2, 0
        )
    paired = _apply(_state(cards=(J0, Q0), board=Q1), ("check", "check"))
    assert hooks.observation(paired, 1).private["pairs_board"] is True
    with pytest.raises(HookContractError, match="model_observation_indices"):
        observation_encoder(Observation(player=0, visible={}), None)


def test_the_encoder_refuses_a_wrong_length_or_out_of_range_observation() -> None:
    """A truncating renderer would silently misread a short list; refuse instead."""
    opening = _state(cards=(K0, J0), board=Q0)
    valid = _hooks().observation(opening, 0)
    with pytest.raises(HookContractError, match="one index per declared modality"):
        observation_encoder(
            Observation(
                player=0,
                visible={},
                private={"model_observation_indices": [2, 0, 0]},
            ),
            None,
        )
    with pytest.raises(HookContractError, match="modality 3"):
        observation_encoder(
            Observation(
                player=0,
                visible={},
                private={"model_observation_indices": [2, 0, 0, 17]},
            ),
            None,
        )
    assert observation_encoder(valid, None) == [2, 0, UNSEEN_BOARD, 0]


def test_the_declared_modalities_match_the_aif_derivation() -> None:
    """The game's encoder axis and the AIF lane's declared axis cannot drift."""
    from gnn_cards.aif.derive_leduc import LEDUC_DIMS

    assert LEDUC_DIMS.modality_dims == MODALITY_DIMS


def test_an_episode_plays_with_trivial_agents_and_replays() -> None:
    game = load_game("leduc")
    orchestrator = Orchestrator(
        game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(SEED), stream_events=False
    )
    result, state, _ = orchestrator.run_episode(0)
    assert sorted(result.payoffs) == [0, 1]
    assert abs(sum(result.payoffs.values())) < 1e-12
    assert set(result.payoffs.values()) <= {-7.0, -3.0, -1.0, 0.0, 1.0, 3.0, 7.0}
    assert state.counters.get(NODE) in TERMINAL
    assert result.metadata["steps"] == result.metadata["decisions"] == 4
    assert state.face_up, "check, check in both rounds must reveal the board"
    assert state_digest(replay_result(result, game.spec)) == state_digest(state)
    again, state_again, _ = Orchestrator(
        game, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(SEED), stream_events=False
    ).run_episode(0)
    assert again.payoffs == result.payoffs
    assert state_digest(state_again) == state_digest(state)


def test_the_loader_resolves_leduc() -> None:
    game = load_game("leduc")
    assert game.name == "leduc"
    assert game.n_players == 2
    assert game.deck == "leduc6"
    assert [zone.id for zone in game.zones] == ["deck", "hand[0]", "hand[1]", "board"]
    assert [phase.name for phase in game.phases] == ["deal", "play", "settle"]
    assert game.spec.n_instances == 6
    assert game.rules["ante"] == LEDUC_RULES["ante"] == 1
    assert game.rules["bet_round_1"] == 2
    assert game.rules["bet_round_2"] == 4
    assert game.rules["max_raises"] == MAX_RAISES
    assert game.spec.card_attributes(K1) == {"rank": "K"}
