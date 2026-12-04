"""Hi-Lo card-counting blackjack agent (handoff §8.2, expert rule family).

This agent extends the basic-strategy table with a Hi-Lo running count, a true
count normalised by remaining decks, a bet ramp, and a documented subset of
Illustrious-18 index plays. It is a rule agent; the counting model is data in
this module so tests can cite specific deviations.

Hi-Lo values: 2-6 = +1, 7-9 = 0, ten-value cards and aces = -1. True count is
the running count divided by remaining decks. The bet ramp is expressed in
units and is reported in receipts; the engine decides whether a betting action
exists.

Observation contract
--------------------
In addition to the basic-strategy keys, the agent reads optional keys in
``obs.private`` or ``obs.visible``:

* ``hi_lo_running_count``: int running count supplied by the engine;
* ``known_card_values``: tuple of values for the cards this seat has seen
  in the current shoe, used to compute the count if no explicit count is supplied;
* ``decks_remaining``: float remaining decks in the shoe.

When the engine supplies neither a count nor known values, the agent maintains
its own running count from ``observe`` events whose payload contains ``rank``
or ``ranks``.
That fallback is a contract, not a guess: an event without a rank leaves the
count unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from gnn_cards.agents.rules.blackjack_basic import (
    BlackjackBasicStrategyAgent,
    read_blackjack_view,
)
from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)

__all__ = ["HiLoCountingAgent", "hi_lo_value", "index_play"]

_HI_LO_VALUES: dict[int, int] = {2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 0, 8: 0, 9: 0, 10: -1, 11: -1}


def hi_lo_value(rank: int) -> int:
    """Return the Hi-Lo count value for a rank (2..11, 11 = ace)."""
    if rank not in _HI_LO_VALUES:
        raise ValueError(f"rank must be 2..11, got {rank}")
    return _HI_LO_VALUES[rank]


def _rank_from_payload(payload: Any) -> list[int]:
    ranks: list[int] = []
    if isinstance(payload, Mapping):
        raw = payload.get("rank")
        if isinstance(raw, int) and not isinstance(raw, bool):
            ranks.append(raw)
        raw_many = payload.get("ranks")
        if isinstance(raw_many, (list, tuple)):
            ranks.extend(int(item) for item in raw_many)
    return [rank for rank in ranks if 2 <= rank <= 11]


def index_play(
    total: int,
    soft: bool,
    dealer: int,
    true_count: float,
    pair_rank: int | None = None,
) -> str | None:
    """Return an index-play override code, or ``None`` to use the chart.

    The subset below is documented rather than exhaustive; deviations not
    listed fall through to the basic-strategy chart. Cells were selected from
    the commonly published Illustrious-18 set for six-deck S17 DAS LS.
    """
    if pair_rank is not None:
        return None
    key = (total, dealer)
    if soft:
        if key == (18, 2) and true_count >= 1.0:
            return "double"
        if key in {(19, 5), (19, 6)} and true_count >= 1.0:
            return "double"
        return None
    if key == (16, 10) and true_count >= 0.0:
        return "stand"
    if key == (15, 10) and true_count >= 4.0:
        return "stand"
    if key == (12, 2) and true_count >= 3.0:
        return "stand"
    if key == (12, 3) and true_count >= 2.0:
        return "stand"
    if key == (11, 11) and true_count >= 1.0:
        return "double"
    if key == (10, 10) and true_count >= 4.0:
        return "double"
    if key == (9, 2) and true_count >= 1.0:
        return "double"
    if key == (9, 7) and true_count >= 3.0:
        return "double"
    return None


def default_bet_ramp(true_count: float) -> int:
    """Return a unit bet for a true count (1, 2, 4, 6, 8 units)."""
    if true_count < 1.0:
        return 1
    if true_count < 2.0:
        return 2
    if true_count < 3.0:
        return 4
    if true_count < 4.0:
        return 6
    return 8


class HiLoCountingAgent(BlackjackBasicStrategyAgent):
    """Basic strategy plus Hi-Lo count, true count, bet ramp, and index plays."""

    compute_budget = ComputeBudget(
        wall_ms=2.0, notes="table lookup plus Hi-Lo count; six-deck S17 DAS LS"
    )

    def __init__(
        self,
        *,
        decks_remaining: float = 6.0,
        bet_ramp: Any = default_bet_ramp,
        use_index_plays: bool = True,
        name: str | None = None,
    ) -> None:
        if decks_remaining <= 0.0:
            raise ValueError("decks_remaining must be positive")
        super().__init__(name=name or "blackjack-hilo")
        self.initial_decks = float(decks_remaining)
        self._bet_ramp = bet_ramp
        self.use_index_plays = bool(use_index_plays)
        self._running_count = 0
        self._decks_remaining = float(decks_remaining)

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        """Reset the count to zero and the shoe to its initial size."""
        _ = (seat, game_info, rng)
        self._running_count = 0
        self._decks_remaining = self.initial_decks

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """Update the running count from event payloads carrying card ranks."""
        for rank in _rank_from_payload(event.event):
            self._running_count += hi_lo_value(rank)

    def _true_count(self, obs: Observation) -> float:
        running: int = self._running_count
        decks: float = self._decks_remaining
        known = obs.private.get("known_card_values", obs.visible.get("known_card_values"))
        if isinstance(known, tuple) and all(
            isinstance(value, int) and not isinstance(value, bool) and 2 <= value <= 11
            for value in known
        ):
            running = sum(hi_lo_value(value) for value in known)
        for source in (obs.private, obs.visible):
            raw_count = source.get("hi_lo_running_count")
            if isinstance(raw_count, int) and not isinstance(raw_count, bool):
                running = raw_count
            raw_decks = source.get("decks_remaining")
            if isinstance(raw_decks, (int, float)) and not isinstance(raw_decks, bool):
                decks = float(raw_decks)
        if decks <= 0.0:
            return float(running)
        return running / decks

    def bet_units(self, true_count: float) -> int:
        """Return the bet ramp's unit bet for ``true_count``."""
        return int(self._bet_ramp(true_count))

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Apply an index play when available, otherwise the basic chart."""
        view = read_blackjack_view(obs)
        true_count = self._true_count(obs)
        preferred: str | None = None
        if self.use_index_plays:
            preferred = index_play(
                view.player_total,
                view.soft,
                view.dealer_upcard,
                true_count,
                view.pair_rank,
            )
        if preferred is None:
            preferred = super()._preferred_code(view)
        return self._select_action(preferred, legal)

    @property
    def running_count(self) -> int:
        """The current Hi-Lo running count."""
        return self._running_count
