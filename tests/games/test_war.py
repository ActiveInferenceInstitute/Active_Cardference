"""War: the rule core, the engine hooks, and the loader contract.

The important test here is the last one: the engine-driven path and the
independent rule simulator must agree exactly, deal for deal, because the
simulator is what the golden record's numbers come from. Everything else pins
the pieces that agreement rests on (rank order, deal slots, collection order,
phase records, and the loader's early failures).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from gnn_cards.api import ComputeBudget
from gnn_cards.core.rng import CRNRegistry, SeedTree
from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.engine.replay import state_digest
from gnn_cards.games import GameLoadError, UnknownGameError, load_game
from gnn_cards.games.war import (
    EMPTY_PILE_INDEX,
    WarHooks,
    action_map,
    card_faces,
    deal_piles,
    observation_encoder,
    play_out,
    rank_keys,
)

SEED = 1234
CAPPED_DEAL = 23
CAP = 500


class NoDecisionAgent:
    """An agent for a game that must never ask one to act."""

    name = "no-decision"
    compute_budget = ComputeBudget(wall_ms=None)

    def reset(self, seat: int, game_info: object, rng: object) -> None:
        self.seat = seat

    def act(self, obs: object, legal: object) -> None:
        raise AssertionError("war has no decisions, so act() must never be called")

    def end_episode(self, payoff: float) -> None:
        self.payoff = payoff


def _state_with_piles(piles: tuple[tuple[int, ...], tuple[int, ...]]) -> State:
    """Build a War state by hand: the two piles plus the rest in the shoe."""
    game = load_game("war")
    zones = {zone.id: zone for zone in game.zones}
    used = set(piles[0]) | set(piles[1])
    rest = tuple(int(card) for card in game.spec.instances() if int(card) not in used)
    return State(
        deck=game.spec,
        zones={
            "shoe": zones["shoe"].with_cards(rest),
            "p0": zones["p0"].with_cards(piles[0]),
            "p1": zones["p1"].with_cards(piles[1]),
            "table": zones["table"],
        },
        n_players=2,
    )


def test_rank_keys_follow_the_declared_domain() -> None:
    deck = load_game("war").spec
    keys = rank_keys(deck)
    domain = deck.attributes["rank"]
    assert [keys[int(instance)] for instance in deck.instances()] == [
        index for index in range(len(domain)) for _ in range(len(deck.attributes["suit"]))
    ]
    assert keys[0] == 0  # 2c
    assert keys[51] == len(domain) - 1  # As
    assert keys[50] == keys[51] == 12  # Ah has the same rank key as As


def test_card_faces_are_symbolic() -> None:
    deck = load_game("war").spec
    assert card_faces(deck, [0, 51]) == [
        {"rank": "2", "suit": "c"},
        {"rank": "A", "suit": "s"},
    ]


def test_engine_plays_a_battle_and_collects_in_play_order() -> None:
    hooks = WarHooks()
    state = _state_with_piles(((51,), (0,)))  # As beats 2c
    state, events = hooks.auto_step(state, CRNRegistry(SeedTree(SEED)).stream(0, "chance"))
    assert state.counters.get("battles") == 1
    assert state.zone("table").cards == ()
    # the winner's own card first, then the card it took: play order, appended
    assert state.zone("p0").cards == (51, 0)
    assert state.zone("p1").cards == ()
    assert hooks.is_terminal(state)
    assert dict(hooks.payoffs(state)) == {0: 1.0, 1: -1.0}
    assert hooks.phase(state) == "settle"
    assert [event.op for event in events][:2] == ["move", "move"]


def test_the_final_allowed_battle_wins_before_the_cap_applies() -> None:
    hooks = WarHooks(max_battles=1)
    piles = ((51,), (0,))
    expected = play_out(piles, rank_keys(load_game("war").spec), max_battles=1)
    state = _state_with_piles(piles)
    state, _ = hooks.auto_step(state, CRNRegistry(SeedTree(SEED)).stream(0, "chance"))
    assert expected.winner == 0
    assert hooks.is_terminal(state)
    assert dict(hooks.payoffs(state)) == {0: 1.0, 1: -1.0}


def test_a_seat_that_cannot_war_loses_immediately() -> None:
    hooks = WarHooks()
    # 51 (As) vs 50 (Ah) ties; seat 1 has one card left, so it cannot war.
    piles = ((51, 5, 6, 7, 8), (50, 9))
    expected = play_out(piles, rank_keys(load_game("war").spec))
    state = _state_with_piles(piles)
    state, _ = hooks.auto_step(state, CRNRegistry(SeedTree(SEED)).stream(0, "chance"))
    assert (expected.battles, expected.wars) == (1, 1)
    assert hooks.is_terminal(state)
    assert state.counters.get("outcome") == 1  # seat 0 resolved the game
    assert state.counters.get("battles") == expected.battles
    assert state.counters.get("wars") == expected.wars
    assert dict(hooks.payoffs(state)) == {0: 1.0, 1: -1.0}


def test_war_asks_no_seat_to_act() -> None:
    hooks = WarHooks()
    state = _state_with_piles(((51,), (0,)))
    assert hooks.actor(state) is None
    with pytest.raises(HookContractError, match="no decisions"):
        hooks.legal_actions(state, 0)
    with pytest.raises(HookContractError, match="no decisions"):
        hooks.apply(state, 0, "flip", CRNRegistry(SeedTree(SEED)).stream(0, "chance"))
    with pytest.raises(HookContractError, match="map to nothing"):
        action_map((0,))


def test_observation_encoder_reads_the_private_index() -> None:
    hooks = WarHooks()
    state = _state_with_piles(((51, 5), (0, 6)))
    observation = hooks.observation(state, 0)
    assert observation.private["model_observation_index"] == rank_keys(load_game("war").spec)[51]
    assert observation.private["opponent_count"] == 2
    assert observation_encoder(observation, None) == 12
    empty = hooks.observation(_state_with_piles(((), (0,))), 0)
    assert empty.private["model_observation_index"] == EMPTY_PILE_INDEX
    assert empty.private["pile"] == []


@pytest.mark.parametrize("deal_id", list(range(10)))
def test_the_rule_core_and_the_engine_agree(deal_id: int) -> None:
    game = load_game("war")
    registry = CRNRegistry(SeedTree(SEED))
    outcome = play_out(deal_piles(game.spec, registry.deck(deal_id)), rank_keys(game.spec))
    assert not outcome.stopped
    orchestrator = Orchestrator(
        game, [NoDecisionAgent(), NoDecisionAgent()], SeedTree(SEED), stream_events=False
    )
    result = orchestrator.play_episode(deal_id)
    assert result.metadata["steps"] == outcome.battles
    assert result.metadata["decisions"] == 0
    if outcome.winner is None:
        assert dict(result.payoffs) == {0: 0.0, 1: 0.0}
    else:
        assert dict(result.payoffs) == {
            outcome.winner: 1.0,
            1 - outcome.winner: -1.0,
        }
    replayed = orchestrator.replay(result)
    assert state_digest(replayed) == result.metadata["state_digest"]


def test_the_core_proves_a_cycle_where_the_engine_caps_it() -> None:
    game = load_game("war")
    registry = CRNRegistry(SeedTree(SEED))
    outcome = play_out(deal_piles(game.spec, registry.deck(CAPPED_DEAL)), rank_keys(game.spec))
    assert outcome.reason == "cycle"
    assert outcome.cycle_length is not None and outcome.cycle_length > 0
    orchestrator = Orchestrator(
        game,
        [NoDecisionAgent(), NoDecisionAgent()],
        SeedTree(SEED),
        hooks=WarHooks(max_battles=CAP),
        stream_events=False,
    )
    result = orchestrator.play_episode(CAPPED_DEAL)
    assert result.metadata["steps"] == CAP
    assert dict(result.payoffs) == {0: 0.0, 1: 0.0}


def test_the_loader_resolves_war() -> None:
    game = load_game("war")
    assert game.name == "war"
    assert game.n_players == 2
    assert game.deck == "french52"
    assert [zone.id for zone in game.zones] == ["shoe", "p0", "p1", "table"]
    assert [phase.name for phase in game.phases] == ["deal", "battle", "settle"]
    assert isinstance(game.hooks, WarHooks)
    assert game.params["max_battles"] == 20_000
    assert game.digest == hashlib.sha256(Path(game.source).read_bytes()).hexdigest()
    assert game.to_dict()["hooks"] == "WarHooks"
    assert game.spec.name == "french52"


def test_the_loader_rejects_a_declaration_that_disagrees(tmp_path: Path) -> None:
    directory = tmp_path / "war"
    directory.mkdir()
    (directory / "game.yaml").write_text("game: kuhn\ndeck: french52\nplayers: 2\n")
    with pytest.raises(GameLoadError, match="registry key"):
        load_game("war", games_root=tmp_path)

    (directory / "game.yaml").write_text("game: war\ndeck: french52\nplayers: 2\n  phases: x\n")
    with pytest.raises(GameLoadError, match="nested blocks"):
        load_game("war", games_root=tmp_path)

    (directory / "game.yaml").write_text("game: war\ndeck: french52\nplayers: 2\nphases: deal\n")
    with pytest.raises(GameLoadError, match="declares phases"):
        load_game("war", games_root=tmp_path)

    with pytest.raises(UnknownGameError, match="unknown game"):
        load_game("not-a-game")
