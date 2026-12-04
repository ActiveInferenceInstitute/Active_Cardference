"""Engine-layer tests against a minimal synthetic game.

The game here is deliberately tiny: two seats, one card each from ``kuhn3``,
one check/bet decision per seat, and a showdown. It exercises the engine
contract without depending on any game module: setup, actors, legal actions,
apply, observation projection, settlement, phase tracking, replay, streaming,
and batch totals.

Determinism is the point. The same ``SeedTree`` root must reproduce the same
deck order, event log digest, final state digest, and payoffs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.core import ops
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.log import Event
from gnn_cards.core.rng import SeedTree
from gnn_cards.core.visibility import visible_instances, visible_view
from gnn_cards.core.zones import State, Zone
from gnn_cards.engine.hooks import EngineError, HookContractError
from gnn_cards.engine.legal import IllegalActionError, is_legal
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.engine.phases import Phase, PhaseMachine
from gnn_cards.engine.replay import replay_result, state_digest
from gnn_cards.engine.scoring import is_zero_sum

STAGE = "stage"
STAKE = "stake"
AGGRESSOR = "aggressor"
FOLDED_BY = "folded_by"


class HighCardHooks:
    """Two-seat one-card high-card game with a single fold branch."""

    name = "highcard"
    n_players = 2

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        state, events = ops.shuffle(state, "deck", "uniform", rng)
        state, to_seat0 = ops.move(state, "deck", "hand[0]", 1, face="down")
        state, to_seat1 = ops.move(state, "deck", "hand[1]", 1, face="down")
        return state, [*events, *to_seat0, *to_seat1]

    def is_terminal(self, state: State) -> bool:
        return state.counters.get(STAGE, 0) >= 3

    def actor(self, state: State) -> int | None:
        stage = state.counters.get(STAGE, 0)
        if stage == 0:
            return 0
        if stage == 1:
            return 1
        if stage == 2:
            return 0
        return None

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        stage = state.counters.get(STAGE, 0)
        aggressor = state.counters.get(AGGRESSOR, 0)
        if stage == 0:
            return LegalActions(actions=("check", "bet"))
        if stage == 1 and aggressor:
            return LegalActions(actions=("call", "fold"))
        if stage == 1:
            return LegalActions(actions=("check", "bet"))
        if stage == 2:
            return LegalActions(actions=("call", "fold"))
        raise HookContractError(f"no decision at stage {stage}")

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        stage = state.counters.get(STAGE, 0)
        aggressor = state.counters.get(AGGRESSOR, 0)
        events: list[Event] = []
        if stage == 0 and action == "check":
            state, moved = ops.counter_add(state, STAGE, 1)
            events.extend(moved)
        elif stage == 0 and action == "bet":
            for name, delta in ((STAGE, 1), (STAKE, 2), (AGGRESSOR, 1)):
                state, moved = ops.counter_add(state, name, delta)
                events.extend(moved)
        elif stage == 1 and action == "check" and not aggressor:
            for name, delta in ((STAGE, 2), (STAKE, 1)):
                state, moved = ops.counter_add(state, name, delta)
                events.extend(moved)
        elif stage == 1 and action == "bet" and not aggressor:
            for name, delta in ((STAGE, 1), (STAKE, 2), (AGGRESSOR, 2)):
                state, moved = ops.counter_add(state, name, delta)
                events.extend(moved)
        elif stage == 1 and action == "call" and aggressor:
            state, moved = ops.counter_add(state, STAGE, 2)
            events.extend(moved)
        elif stage == 1 and action == "fold" and aggressor:
            for name, delta in ((STAGE, 2), (FOLDED_BY, seat + 1), (STAKE, -1)):
                state, moved = ops.counter_add(state, name, delta)
                events.extend(moved)
        elif stage == 2 and action == "call":
            state, moved = ops.counter_add(state, STAGE, 1)
            events.extend(moved)
        elif stage == 2 and action == "fold":
            for name, delta in ((STAGE, 1), (FOLDED_BY, seat + 1), (STAKE, -1)):
                state, moved = ops.counter_add(state, name, delta)
                events.extend(moved)
        else:
            raise HookContractError(f"stage {stage} does not accept {action!r}")
        return state, events

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        return state, []

    def payoffs(self, state: State) -> Mapping[int, float]:
        stage = state.counters.get(STAGE, 0)
        if stage < 3:
            raise HookContractError(f"episode is not settled at stage {stage}")
        stake = float(state.counters.get(STAKE, 1))
        folded_by = state.counters.get(FOLDED_BY, 0)
        if folded_by:
            folder = folded_by - 1
            winner = 1 - folder
        else:
            first = state.zone("hand[0]").cards[0]
            second = state.zone("hand[1]").cards[0]
            first_type = state.deck.type_of(first)
            second_type = state.deck.type_of(second)
            winner = 0 if first_type > second_type else 1
        payoffs = {0: 0.0, 1: 0.0}
        payoffs[winner] = stake
        payoffs[1 - winner] = -stake
        return payoffs

    def observation(self, state: State, player: int) -> Observation:
        return Observation(
            player=player,
            visible=visible_view(state, player),
            private={"hand": list(visible_instances(state, f"hand[{player}]", player))},
        )

    def phase(self, state: State) -> str | None:
        return "showdown" if self.is_terminal(state) else "act"


class RecordingAgent:
    """Deterministic agent that records the projections it receives."""

    compute_budget = ComputeBudget(wall_ms=None)

    def __init__(self, chooser: str = "first") -> None:
        self.chooser = chooser
        self.seat = 0
        self.events: list[PublicOrPrivateEvent] = []
        self.observations: list[Observation] = []
        self.payoff: float | None = None
        self.reset_count = 0

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        self.seat = seat
        self.events = []
        self.observations = []
        self.payoff = None
        self.reset_count += 1

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        self.observations.append(obs)
        if self.chooser == "first":
            return legal.actions[0]
        if self.chooser == "last":
            return legal.actions[-1]
        if self.chooser == "illegal":
            return "raise"
        raise AssertionError(f"unknown chooser {self.chooser!r}")

    def observe(self, event: PublicOrPrivateEvent) -> None:
        self.events.append(event)

    def end_episode(self, payoff: float) -> None:
        self.payoff = float(payoff)


@dataclass(frozen=True)
class HighCardGame:
    """Minimal game spec object shaped like ``gnn_cards.games.load_game`` output."""

    name: str = "highcard"
    n_players: int = 2
    deck: str = "kuhn3"
    params: Mapping[str, Any] = field(default_factory=lambda: {"max_steps": 32})
    rules: Mapping[str, Any] = field(default_factory=lambda: {"stake": 1})
    zones: tuple[Zone, ...] = ()
    phases: tuple[Phase, ...] = ()
    hooks: Any = field(default_factory=HighCardHooks)


def build_game() -> HighCardGame:
    deck: DeckSpec = load_deck("kuhn3")
    zones = (
        Zone(id="deck", ordering="stack", visibility="none", cards=tuple(range(deck.n_instances))),
        Zone(id="hand[0]", owner=0, ordering="stack", visibility="owner"),
        Zone(id="hand[1]", owner=1, ordering="stack", visibility="owner"),
        Zone(id="discard", ordering="stack", visibility="all"),
    )
    phases = (Phase(name="act", actor="seat"), Phase(name="showdown"))
    return HighCardGame(zones=zones, phases=phases)


def _engine(
    choosers: tuple[str, str], seed: int = 1234
) -> tuple[Orchestrator, list[RecordingAgent]]:
    agents = [RecordingAgent(chooser) for chooser in choosers]
    engine = Orchestrator(build_game(), agents, SeedTree(root_seed=seed))
    return engine, agents


def test_episode_is_deterministic_and_replayable() -> None:
    first, agents_a = _engine(("first", "first"), seed=1234)
    second, agents_b = _engine(("first", "first"), seed=1234)
    result_a = first.play_episode(0)
    result_b = second.play_episode(0)

    assert result_a.payoffs == result_b.payoffs
    assert result_a.metadata["log_digest"] == result_b.metadata["log_digest"]
    assert result_a.metadata["state_digest"] == result_b.metadata["state_digest"]
    assert result_a.metadata["n_events"] == len(result_a.events) > 0

    final = replay_result(result_a, first.deck)
    assert state_digest(final) == result_a.metadata["state_digest"]
    assert is_zero_sum(dict(result_a.payoffs))

    for agent in [*agents_a, *agents_b]:
        assert agent.reset_count == 1
        assert agent.payoff is not None


def test_agents_without_an_observer_can_play_with_streaming_enabled() -> None:
    class MinimalAgent:
        compute_budget = ComputeBudget(wall_ms=None)

        def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
            _ = (seat, game_info, rng)

        def act(self, obs: Observation, legal: LegalActions) -> str:
            _ = obs
            return legal.enabled_actions()[0]

        def end_episode(self, payoff: float) -> None:
            _ = payoff

    agents = [MinimalAgent(), MinimalAgent()]
    engine = Orchestrator(build_game(), agents, SeedTree(root_seed=99))
    result = engine.play_episode(0)
    expected, _ = _engine(("first", "first"), seed=99)
    assert result.metadata["log_digest"] == expected.play_episode(0).metadata["log_digest"]


def test_illegal_action_is_rejected() -> None:
    engine, _ = _engine(("illegal", "first"))
    with pytest.raises(IllegalActionError):
        engine.play_episode(0)


def test_private_observations_reach_only_the_entitled_seat() -> None:
    engine, agents = _engine(("first", "first"), seed=99)
    result = engine.play_episode(0)
    final = replay_result(result, engine.deck)
    hand0 = final.zone("hand[0]").cards[0]
    hand1 = final.zone("hand[1]").cards[0]

    seat0_private = [event for event in agents[0].events if event.player == 0]
    seat1_private = [event for event in agents[1].events if event.player == 1]

    assert seat0_private and seat1_private
    assert hand0 in seat0_private[0].event["cards"]
    assert hand1 not in seat0_private[0].event["cards"]
    assert hand1 in seat1_private[0].event["cards"]
    assert hand0 not in seat1_private[0].event["cards"]
    assert all(event.player in (None, 0) for event in agents[0].events)
    assert all(event.player in (None, 1) for event in agents[1].events)


def test_decision_history_is_the_projected_log_prefix_without_streaming() -> None:
    agents = [RecordingAgent(), RecordingAgent()]
    engine = Orchestrator(build_game(), agents, SeedTree(root_seed=99), stream_events=False)
    _, final, log = engine.run_episode(0)
    for seat, agent in enumerate(agents):
        (obs,) = agent.observations
        assert obs.history
        assert obs.history == log.for_player(seat)[: len(obs.history)]
        seen = {card for event in obs.history for card in event["cards"]}
        assert seen == set(final.zone(f"hand[{seat}]").cards)
        assert not agent.events


def test_mutating_a_streamed_event_cannot_change_other_recipients_or_replay() -> None:
    class MutatingAgent(RecordingAgent):
        def observe(self, event: PublicOrPrivateEvent) -> None:
            event.event["cards"].append(-1)

    observer = RecordingAgent()
    engine = Orchestrator(
        build_game(), [MutatingAgent(), observer], SeedTree(root_seed=99)
    )
    clean, _ = _engine(("first", "first"), seed=99)
    result = engine.play_episode(0)
    assert result.metadata["log_digest"] == clean.play_episode(0).metadata["log_digest"]
    assert all(-1 not in event.event["cards"] for event in observer.events)


def test_fold_path_settles_to_the_other_seat() -> None:
    engine, _ = _engine(("last", "last"), seed=7)
    result = engine.play_episode(0)
    final = replay_result(result, engine.deck)
    assert final.counters.get(FOLDED_BY, 0) == 2
    assert result.payoffs[0] == 1.0
    assert result.payoffs[1] == -1.0


def test_batch_accumulates_payoff_totals() -> None:
    engine, _ = _engine(("first", "first"), seed=5)
    batch = engine.play_batch([0, 1, 2])
    assert len(batch.episodes) == 3
    assert batch.metadata["n_episodes"] == 3
    totals = batch.metadata["payoff_totals"]
    for seat in (0, 1):
        expected = sum(float(episode.payoffs[seat]) for episode in batch.episodes)
        assert totals[seat] == pytest.approx(expected)
    assert "batch_digest" in batch.metadata


def test_replay_requires_recorded_log() -> None:
    agents = [RecordingAgent("first"), RecordingAgent("first")]
    engine = Orchestrator(build_game(), agents, SeedTree(root_seed=1), record_log=False)
    result = engine.play_episode(0)
    assert "log" not in result.metadata
    with pytest.raises(EngineError):
        replay_result(result, engine.deck)


def test_streaming_can_be_disabled() -> None:
    agents = [RecordingAgent("first"), RecordingAgent("first")]
    engine = Orchestrator(build_game(), agents, SeedTree(root_seed=2), stream_events=False)
    engine.play_episode(0)
    assert agents[0].events == []
    assert agents[1].events == []


def test_default_decision_history_can_be_disabled() -> None:
    agents = [RecordingAgent(), RecordingAgent()]
    engine = Orchestrator(build_game(), agents, SeedTree(root_seed=2), perfect_recall=False)
    engine.play_episode(0)
    assert all(agent.observations[0].history == () for agent in agents)
    assert all(agent.events for agent in agents)


def test_phase_machine_navigation() -> None:
    machine = PhaseMachine.from_records([{"name": "a"}, {"name": "b"}, {"name": "c"}])
    assert machine.current().name == "a"
    assert machine.advance().name == "b"
    assert machine.goto("c").name == "c"
    assert machine.is_last()
    with pytest.raises(StopIteration):
        machine.advance()
    with pytest.raises(KeyError):
        machine.phase("missing")
    with pytest.raises(ValueError):
        PhaseMachine.from_records([{"name": "a"}, {"name": "a"}])


def test_legal_mask_is_respected() -> None:
    legal = LegalActions(actions=("check", "bet"), mask=np.array([True, False]))
    assert is_legal("check", legal)
    assert not is_legal("bet", legal)
