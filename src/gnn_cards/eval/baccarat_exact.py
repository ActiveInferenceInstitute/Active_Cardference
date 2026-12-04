"""Exact Baccarat edges for the 8-deck shoe.

Baccarat outcomes depend only on card *values* modulo ten, so an exact
enumeration over the ten value classes with falling-factorial probabilities is
sufficient.  No Monte Carlo is involved: the returned edges are exact rational
values evaluated in double precision.

The shoe is described by ten value-class counts.  For an eight-deck shoe:
value ``0`` (ten, jack, queen, king) has ``4 ranks * 4 suits * 8 decks = 128``
cards; each value ``1..9`` (ace, two, ..., nine) has ``4 suits * 8 decks = 32``
cards.  The total is 416.

Standard Punto Banco third-card rules are implemented.  See handoff §11.5 for the
acceptance target: banker ≈ 1.06%, player ≈ 1.24%, tie ≈ 14.4%, matched to four
decimals by enumeration.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

N_VALUES: Final[int] = 10
"""Card value classes 0..9."""

DEFAULT_DECKS: Final[int] = 8


def shoe_value_counts(decks: int = DEFAULT_DECKS) -> tuple[int, ...]:
    """Return the ten value-class counts for a ``decks``-deck shoe.

    Args:
        decks: Number of standard 52-card decks in the shoe.

    Returns:
        Counts for values ``0..9``: value 0 covers ten/jack/queen/king.
    """
    if decks <= 0:
        raise ValueError("decks must be positive")
    per_deck_zero = 4 * 4  # ten, jack, queen, king across four suits
    per_deck_other = 4  # each other value across four suits
    return (per_deck_zero * decks,) + (per_deck_other * decks,) * 9


def _banker_draws(banker_total: int, player_third: int) -> bool:
    """Return whether the banker draws under standard Punto Banco rules.

    ``banker_total`` is the banker's two-card total modulo ten and
    ``player_third`` is the player's third-card value.
    """
    if banker_total <= 2:
        return True
    if banker_total == 3:
        return player_third != 8
    if banker_total == 4:
        return 2 <= player_third <= 7
    if banker_total == 5:
        return 4 <= player_third <= 7
    if banker_total == 6:
        return player_third in (6, 7)
    return False


def _resolve(
    player_total: int, banker_total: int, weight: float, wins: list[float]
) -> None:
    """Accumulate ``weight`` into the player/banker/tie bucket."""
    if player_total > banker_total:
        wins[0] += weight
    elif banker_total > player_total:
        wins[1] += weight
    else:
        wins[2] += weight


def outcome_probabilities(decks: int = DEFAULT_DECKS) -> dict[str, float]:
    """Return exact ``player``, ``banker``, and ``tie`` probabilities.

    The enumeration visits every ordered value sequence of the deal, weighting
    each by the product of the remaining-count ratios.  The three probabilities
    sum to one up to floating-point rounding.
    """
    counts = list(shoe_value_counts(decks))
    total = sum(counts)
    wins = [0.0, 0.0, 0.0]  # player, banker, tie

    # Base four cards: player1, banker1, player2, banker2 (the deal order).
    for p1 in range(N_VALUES):
        if counts[p1] == 0:
            continue
        counts[p1] -= 1
        w1 = (counts[p1] + 1) / total
        t1 = total - 1
        for b1 in range(N_VALUES):
            if counts[b1] == 0:
                continue
            counts[b1] -= 1
            w2 = (counts[b1] + 1) / t1
            t2 = t1 - 1
            for p2 in range(N_VALUES):
                if counts[p2] == 0:
                    continue
                counts[p2] -= 1
                w3 = (counts[p2] + 1) / t2
                t3 = t2 - 1
                for b2 in range(N_VALUES):
                    if counts[b2] == 0:
                        continue
                    counts[b2] -= 1
                    w4 = (counts[b2] + 1) / t3
                    weight = w1 * w2 * w3 * w4
                    t4 = t3 - 1
                    player_total = (p1 + p2) % N_VALUES
                    banker_total = (b1 + b2) % N_VALUES
                    if player_total >= 8 or banker_total >= 8:
                        _resolve(player_total, banker_total, weight, wins)
                    elif player_total <= 5:
                        for p3 in range(N_VALUES):
                            if counts[p3] == 0:
                                continue
                            counts[p3] -= 1
                            w5 = (counts[p3] + 1) / t4
                            t5 = t4 - 1
                            player_final = (player_total + p3) % N_VALUES
                            if _banker_draws(banker_total, p3):
                                for b3 in range(N_VALUES):
                                    if counts[b3] == 0:
                                        continue
                                    counts[b3] -= 1
                                    w6 = (counts[b3] + 1) / t5
                                    banker_final = (banker_total + b3) % N_VALUES
                                    _resolve(
                                        player_final,
                                        banker_final,
                                        weight * w5 * w6,
                                        wins,
                                    )
                                    counts[b3] += 1
                            else:
                                _resolve(
                                    player_final, banker_total, weight * w5, wins
                                )
                            counts[p3] += 1
                    else:
                        # Player stands on 6 or 7; banker draws only on 0..5.
                        if banker_total <= 5:
                            for b3 in range(N_VALUES):
                                if counts[b3] == 0:
                                    continue
                                counts[b3] -= 1
                                w5 = (counts[b3] + 1) / t4
                                banker_final = (banker_total + b3) % N_VALUES
                                _resolve(
                                    player_total, banker_final, weight * w5, wins
                                )
                                counts[b3] += 1
                        else:
                            _resolve(player_total, banker_total, weight, wins)
                    counts[b2] += 1
                counts[p2] += 1
            counts[b1] += 1
        counts[p1] += 1

    return {"player": wins[0], "banker": wins[1], "tie": wins[2]}


def edges(rules: Mapping[str, object] | None = None) -> Mapping[str, float]:
    """Return banker, player, and tie *house edges* for the specified rules.

    Args:
        rules: Optional mapping with ``decks`` (default 8),
            ``banker_commission`` (default 0.05), and ``tie_payout`` (default
            8.0).  A house edge is ``-EV`` per unit staked; a positive value is
            the house's advantage.

    Returns:
        Mapping with keys ``banker``, ``player``, and ``tie``.
    """
    settings: Mapping[str, object] = {} if rules is None else rules
    decks = int(settings.get("decks", DEFAULT_DECKS))  # type: ignore[call-overload]
    commission = float(settings.get("banker_commission", 0.05))  # type: ignore[arg-type]
    tie_payout = float(settings.get("tie_payout", 8.0))  # type: ignore[arg-type]
    probs = outcome_probabilities(decks)
    player_ev = probs["player"] - probs["banker"]
    banker_ev = (1.0 - commission) * probs["banker"] - probs["player"]
    tie_ev = (tie_payout + 1.0) * probs["tie"] - 1.0
    return {"banker": -banker_ev, "player": -player_ev, "tie": -tie_ev}


__all__ = [
    "DEFAULT_DECKS",
    "N_VALUES",
    "edges",
    "outcome_probabilities",
    "shoe_value_counts",
]
