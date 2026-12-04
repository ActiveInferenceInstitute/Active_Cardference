"""A synthetic episode driver for validating harness mechanics.

This module contains **no game logic**. It exists so the benchmarking protocol —
common random numbers, duplicate dealing, seat rotation, per-seat decision
streams, budget measurement, paired statistics, and receipts — can be exercised
and checked against a known truth before any engine-backed comparison is run.

The game is deliberately trivial and fully characterised:

* the deck stream draws a hidden ``target`` bit for the deal;
* each seat receives a private signal that equals the target with probability
  ``edges[agent]`` and is otherwise flipped, drawn from that seat's agent stream;
* each agent chooses one of two legal labels, and scores ``+1`` for a hit and
  ``-1`` for a miss.

For an agent with hit probability ``p`` the per-deal payoff therefore has mean
``2p - 1`` and variance ``4p(1-p)``; in ``zero_sum`` mode every payoff is
centred by the per-deal mean across agents, which leaves every pairwise
difference unchanged and makes the payoffs sum to zero exactly.

Only :class:`SignalAgent` (and any agent that respects the two legal labels) can
play it. Agents that return a label outside the legal set raise, because that is
a harness violation rather than a low score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gnn_cards.api import (
    Action,
    Agent,
    ComputeBudget,
    GameInfo,
    LegalActions,
    ObsBatch,
    Observation,
    PublicOrPrivateEvent,
)
from gnn_cards.bench.crn import DealStreams
from gnn_cards.bench.duplicate import Seating

__all__ = [
    "SIGNAL_KEY",
    "TARGET_KEY",
    "SignalAgent",
    "SyntheticDriver",
    "ideal_mean_payoff",
]

SIGNAL_KEY = "synthetic_signal"
TARGET_KEY = "synthetic_target"
LABELS: tuple[str, str] = ("score-0", "score-1")


def _label_choice(action: Action, legal: LegalActions) -> int:
    """Return the index of ``action`` in ``legal``, or raise.

    Both integer and string labels are accepted; anything outside the legal set
    is a harness violation.
    """
    for index, candidate in enumerate(legal.actions):
        if action == candidate:
            return index
    raise ValueError(f"agent returned illegal action {action!r}; legal actions are {legal.actions}")


def ideal_mean_payoff(edges: Sequence[float], index: int, *, zero_sum: bool = False) -> float:
    """Return the exact expected payoff of agent ``index`` under the driver.

    In independent mode this is ``2p - 1``. ``zero_sum`` mode subtracts the
    per-deal mean across agents, so it is ``(2p_i - 1) - mean_j(2p_j - 1)``.
    """
    if not 0.0 <= index < len(edges):
        raise IndexError("index out of range for edges")
    raw = [2.0 * float(edge) - 1.0 for edge in edges]
    if zero_sum:
        return raw[index] - float(np.mean(raw))
    return raw[index]


@dataclass(frozen=True, slots=True)
class SignalAgent:
    """An agent that reports the private signal it was dealt.

    Its hit probability is therefore the edge the driver used when generating
    the signal, which is what makes synthetic results checkable against
    :func:`ideal_mean_payoff`.
    """

    compute_budget: ComputeBudget = field(
        default_factory=lambda: ComputeBudget(wall_ms=1.0, notes="synthetic signal agent")
    )
    name: str = "signal"

    def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
        return None

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        signal = obs.private.get(SIGNAL_KEY)
        if signal is None:
            raise ValueError(f"synthetic observation is missing {SIGNAL_KEY!r}")
        if len(legal.actions) != 2:
            raise ValueError("the synthetic game asks for exactly two legal labels")
        return legal.actions[int(signal)]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        return None

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        """The synthetic signal agent has no batched decision path."""
        raise NotImplementedError("SignalAgent has no batch_act; call act per observation")

    def end_episode(self, payoff: float) -> None:
        return None


class SyntheticDriver:
    """The two-label prediction game described in the module docstring."""

    def __init__(
        self,
        n_players: int,
        *,
        edges: Sequence[float] | None = None,
        mode: str = "independent",
        name: str = "synthetic-predict",
    ) -> None:
        if n_players < 2:
            raise ValueError("the synthetic game needs at least two players")
        if mode not in {"independent", "zero_sum"}:
            raise ValueError("mode must be 'independent' or 'zero_sum'")
        if edges is None:
            edges = [1.0] * n_players
        if len(edges) != n_players:
            raise ValueError("edges must have one value per player")
        if any(not 0.0 <= float(edge) <= 1.0 for edge in edges):
            raise ValueError("edges must lie in [0, 1]")
        self.n_players = int(n_players)
        self.edges = tuple(float(edge) for edge in edges)
        self.mode = mode
        self.zero_sum = mode == "zero_sum"
        self.game_info = GameInfo(
            name=name,
            n_players=self.n_players,
            deck="virtual",
            params={"mode": mode, "edges": list(self.edges), "labels": list(LABELS)},
            rules={"payoff_hit": 1.0, "payoff_miss": -1.0},
        )

    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        """Play one synthetic episode and return a payoff for every seat."""
        if len(agents) != self.n_players:
            raise ValueError("one agent is required per seat")
        target = int(streams.deck().integers(0, 2))
        legal = LegalActions(actions=LABELS)
        choices: list[int] = []
        payoffs: list[float] = []
        for seat in range(self.n_players):
            agent_index = seating.agents[seat]
            edge = self.edges[agent_index]
            draw = float(streams.agent(seat).random())
            signal = target if draw < edge else 1 - target
            observation = Observation(
                player=seat,
                visible={"game": self.game_info.name, "deal_id": deal_id, "labels": list(LABELS)},
                private={SIGNAL_KEY: int(signal)},
            )
            choice = _label_choice(agents[seat].act(observation, legal), legal)
            choices.append(choice)
            payoffs.append(1.0 if choice == target else -1.0)
        if self.zero_sum:
            centre = float(np.mean(payoffs))
            payoffs = [value - centre for value in payoffs]
        reveal = {
            "kind": "reveal",
            "deal_id": deal_id,
            "target": target,
            "choices": [LABELS[choice] for choice in choices],
        }
        for seat in range(self.n_players):
            agents[seat].observe(PublicOrPrivateEvent(event=reveal, player=None))
        return {seat: payoffs[seat] for seat in range(self.n_players)}

    def describe(self) -> dict[str, Any]:
        """Return the driver parameters, for receipts and reports."""
        return {
            "name": self.game_info.name,
            "n_players": self.n_players,
            "edges": list(self.edges),
            "mode": self.mode,
            "ideal_mean_payoff": [
                ideal_mean_payoff(self.edges, index, zero_sum=self.zero_sum)
                for index in range(self.n_players)
            ],
        }
