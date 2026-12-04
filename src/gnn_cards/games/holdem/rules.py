"""Pure betting and settlement rules for heads-up fixed-limit Hold'em."""

from __future__ import annotations

from dataclasses import dataclass

from gnn_cards.api import Action
from gnn_cards.eval.evaluators import seven_card_key


@dataclass(frozen=True, slots=True)
class LimitRules:
    """Fixed button, blinds, late-street wager size and per-street raise cap."""

    button: int = 0
    small_blind: int = 1
    big_blind: int = 2
    big_bet: int = 4
    max_raises: int = 3

    def __post_init__(self) -> None:
        for name in ("button", "small_blind", "big_blind", "big_bet", "max_raises"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"holdem {name} must be an integer")
        if self.button not in (0, 1):
            raise ValueError("holdem button must be seat 0 or 1")
        if not 0 < self.small_blind < self.big_blind <= self.big_bet:
            raise ValueError("holdem requires 0 < small_blind < big_blind <= big_bet")
        if self.max_raises < 0:
            raise ValueError("holdem max_raises must be non-negative")

    @property
    def big_blind_seat(self) -> int:
        return 1 - self.button


@dataclass(frozen=True, slots=True)
class BettingRound:
    """The outstanding decisions and contributions for one street."""

    actor: int | None
    paid: tuple[int, int] = (0, 0)
    raises: int = 0
    actions: int = 0

    def to_call(self, seat: int) -> int:
        return max(0, self.paid[1 - seat] - self.paid[seat])

    def legal_actions(self, max_raises: int) -> tuple[str, ...]:
        if self.actor is None:
            return ()
        can_raise = self.raises < max_raises
        if self.to_call(self.actor):
            return ("call", "raise", "fold") if can_raise else ("call", "fold")
        if self.paid == (0, 0):
            return ("check", "bet")
        return ("check", "raise") if can_raise else ("check",)

    def play(
        self, action: Action, *, bet_size: int, max_raises: int, preflop: bool
    ) -> BettingRound:
        """Apply one action, including the big blind's option after an opening call."""
        seat = self.actor
        if seat is None or action not in self.legal_actions(max_raises):
            raise ValueError(f"illegal Hold'em action {action!r}")
        closed = (
            action == "fold"
            or (action == "check" and self.actions > 0)
            or (action == "call" and (not preflop or self.actions > 0))
        )
        wager = self.to_call(seat) if action in ("call", "raise") else 0
        if action in ("bet", "raise"):
            wager += bet_size
        paid = list(self.paid)
        paid[seat] += wager
        return BettingRound(
            actor=None if closed else 1 - seat,
            paid=(paid[0], paid[1]),
            raises=self.raises + int(action == "raise"),
            actions=self.actions + 1,
        )


def showdown_winner(
    first: tuple[int, ...], second: tuple[int, ...], board: tuple[int, ...]
) -> int | None:
    """Score each seat's best five-card hand, with the board available to both."""
    first_key = seven_card_key((*first, *board))
    second_key = seven_card_key((*second, *board))
    if first_key == second_key:
        return None
    return 0 if first_key > second_key else 1


def net_payoffs(contributions: tuple[int, int], winner: int | None) -> dict[int, float]:
    """Award the pot, split ties, and subtract each seat's own contribution."""
    pot = sum(contributions)
    return {
        seat: (pot / 2 if winner is None else float(pot if winner == seat else 0)) - paid
        for seat, paid in enumerate(contributions)
    }
