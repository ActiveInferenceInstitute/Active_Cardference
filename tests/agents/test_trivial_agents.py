"""Tests for the trivial baseline agents."""

from __future__ import annotations

import numpy as np
import pytest

from gnn_cards.agents.registry import available, build
from gnn_cards.agents.trivial import FirstLegalAgent, FixedActionAgent, LastLegalAgent, RandomAgent
from gnn_cards.api import (
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.core.rng import SeedTree

GAME = GameInfo(name="fixture", n_players=2, deck="french52")


def _observation() -> Observation:
    return Observation(player=0, visible={"fixture": True})


def _legal(*actions: str) -> LegalActions:
    return LegalActions(actions=tuple(actions))


def test_first_and_last_legal_pick_the_ends_of_the_set() -> None:
    first = FirstLegalAgent()
    last = LastLegalAgent()
    rng = SeedTree(root_seed=1).generator("fixture")
    for agent in (first, last):
        agent.reset(0, GAME, rng)
    legal = _legal("hit", "stand", "double")
    assert first.act(_observation(), legal) == "hit"
    assert last.act(_observation(), legal) == "double"
    assert [first.act(_observation(), legal) for _ in range(5)] == ["hit"] * 5
    assert [last.act(_observation(), legal) for _ in range(5)] == ["double"] * 5


def test_single_action_sets_are_returned_unchanged() -> None:
    legal = _legal("stand")
    assert FirstLegalAgent().act(_observation(), legal) == "stand"
    assert LastLegalAgent().act(_observation(), legal) == "stand"


def test_baselines_respect_the_legal_mask() -> None:
    legal = LegalActions(("hit", "stand", "double"), np.array([False, True, False]))
    agents = (FirstLegalAgent(), LastLegalAgent(), FixedActionAgent("hit"), RandomAgent())
    for agent in agents:
        agent.reset(0, GAME, SeedTree(root_seed=3).generator("fixture"))
        assert agent.act(_observation(), legal) == "stand"


def test_lifecycle_hooks_and_declared_budget() -> None:
    for agent in (FirstLegalAgent(), LastLegalAgent(), FixedActionAgent("call")):
        agent.reset(1, GAME, SeedTree(root_seed=2).generator("fixture"))
        agent.observe(PublicOrPrivateEvent(event={"kind": "noop"}))
        agent.end_episode(-1.0)
        assert isinstance(agent.compute_budget, ComputeBudget)
        assert agent.compute_budget.wall_ms is not None
        assert agent.compute_budget.wall_ms > 0.0


def test_fixed_action_prefers_its_action_and_falls_back() -> None:
    agent = FixedActionAgent("call")
    assert agent.act(_observation(), _legal("call", "fold")) == "call"
    assert agent.act(_observation(), _legal("fold", "raise")) == "fold"
    last = FixedActionAgent("call", fallback="last")
    assert last.act(_observation(), _legal("fold", "raise")) == "raise"
    with pytest.raises(ValueError):
        FixedActionAgent("call", fallback="middle")


def test_registry_exposes_the_declared_baselines() -> None:
    names = set(available())
    assert {
        "random",
        "first-legal",
        "last-legal",
        "always-call",
        "always-fold",
        "aif-pragmatic",
        "aif-full",
        "blackjack-basic",
        "blackjack-hilo",
        "baccarat-banker",
        "baccarat-player",
        "baccarat-tie",
    } <= names
    assert isinstance(build("always-call"), FixedActionAgent)
    assert isinstance(build("first-legal"), FirstLegalAgent)
    assert isinstance(build("last-legal"), LastLegalAgent)
    with pytest.raises(KeyError, match="unknown agent"):
        build("no-such-agent")


def test_random_agent_returns_a_legal_action() -> None:
    agent = build("random")
    agent.reset(0, GAME, SeedTree(root_seed=3).generator("fixture"))
    legal = _legal("call", "fold", "raise")
    seen = {agent.act(_observation(), legal) for _ in range(200)}
    assert seen <= set(legal.actions)
    assert len(seen) > 1


def test_random_agent_batch_matches_scalar_choices() -> None:
    batch = ObsBatch(
        observations=(_observation(), _observation()),
        legal=(
            LegalActions(("call", "fold", "raise"), np.array([True, False, True])),
            _legal("check", "bet", "fold"),
        ),
    )
    mask = np.array([[False, True, True], [True, True, False]])
    scalar = RandomAgent()
    batched = RandomAgent()
    for agent in (scalar, batched):
        agent.reset(0, GAME, SeedTree(root_seed=3).generator("fixture"))
    expected = []
    for observation, legal, row in zip(batch.observations, batch.legal, mask, strict=True):
        allowed = row if legal.mask is None else row & legal.mask
        action = scalar.act(observation, LegalActions(legal.actions, allowed))
        expected.append(legal.actions.index(action))
    actual = batched.batch_act(batch, mask)
    assert actual.dtype == np.int64
    assert actual.tolist() == expected
    assert batched.batch_act(ObsBatch((), ()), np.empty((0, 0), dtype=bool)).size == 0


def test_random_agent_batch_rejects_bad_masks_before_deciding() -> None:
    batch = ObsBatch((_observation(),), (_legal("call", "fold", "raise"),))
    agent = RandomAgent()
    with pytest.raises(RuntimeError, match="batch_act"):
        agent.batch_act(batch, np.ones((1, 3), dtype=bool))
    agent.reset(0, GAME, SeedTree(root_seed=3).generator("fixture"))
    with pytest.raises(ValueError, match="batch, actions"):
        agent.batch_act(batch, np.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="at least one legal action"):
        agent.batch_act(batch, np.zeros((1, 3), dtype=bool))
    with pytest.raises(ValueError, match="align"):
        agent.batch_act(batch, np.ones((1, 4), dtype=bool))
