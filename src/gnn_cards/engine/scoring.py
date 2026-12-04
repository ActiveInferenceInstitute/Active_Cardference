"""L3 payoff settlement.

Handoff §7.2. Games supply the settlement hook; the orchestrator accumulates the
returned per-seat payoffs into the episode result. This module validates the
hook's answer so a game cannot silently report a partial or non-finite result.
"""

from __future__ import annotations

import hashlib
import math

from gnn_cards.core.zones import State
from gnn_cards.engine.hooks import GameHooks, HookContractError

Payoffs = dict[int, float]


def settle(state: State, hooks: GameHooks) -> Payoffs:
    """Return the validated final payoff for every seat in ``state``."""
    raw = hooks.payoffs(state)
    n_players = hooks.n_players
    payoffs: Payoffs = {}
    for seat in range(n_players):
        if seat not in raw:
            raise HookContractError(f"{hooks.name}: payoffs is missing seat {seat}")
        value = float(raw[seat])
        if not math.isfinite(value):
            raise HookContractError(
                f"{hooks.name}: payoff for seat {seat} is not finite: {value!r}"
            )
        payoffs[seat] = value
    extra = sorted(set(raw) - set(range(n_players)))
    if extra:
        raise HookContractError(f"{hooks.name}: payoffs has unknown seats {extra}")
    return payoffs


def total(payoffs: Payoffs) -> float:
    """Return the sum of the payoffs."""
    return math.fsum(payoffs.values())


def is_zero_sum(payoffs: Payoffs, *, tolerance: float = 1e-9) -> bool:
    """Return whether the payoffs sum to zero within ``tolerance``."""
    return abs(total(payoffs)) <= tolerance


def payoff_vector(payoffs: Payoffs, n_players: int) -> tuple[float, ...]:
    """Return payoffs as a seat-indexed tuple."""
    return tuple(payoffs[seat] for seat in range(n_players))


def payoff_digest(payoffs: Payoffs) -> str:
    """Return a stable digest of the payoff vector, for receipts."""
    text = "|".join(f"{seat}:{payoffs[seat]:.10f}" for seat in sorted(payoffs))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
