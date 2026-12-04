"""Blackjack's rule core: card values, the dealer's play, and settlement.

The six-deck rule set the basic-strategy chart is written for, and nothing else:

- six decks (``repeat(french52, 6)``) and the dealer stands on all 17;
- blackjack pays 3:2 and pushes against a dealer blackjack;
- the dealer peeks for blackjack on an ace or ten-value upcard, so a round can
  end before any decision and late surrender is only offered without a dealer
  blackjack;
- double on any first two cards, double after split allowed;
- split two cards of equal value up to four hands; a split ace receives one card
  and takes no further action, and a hand is never re-split past the cap;
- late surrender gives up half the stake, on the first decision only.

Card values come from the shared deck views
(:func:`gnn_cards.decks.views.blackjack_value`), so no rank table lives here, and
a shoe keeps the same card types as one deck, which is why hands are valued by
card-*type* counts.

This module is the fast path that the engine path in ``hooks.py`` is compared
against. Both deal in the same order (one card to every seat, then the dealer's
upcard; again, then the dealer's hole card), both draw as decisions require, and
both can be driven by the same policy objects. Payoffs are floats and every one
of them is a multiple of half a unit, so the arithmetic is exact.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from gnn_cards.core.deck import DeckSpec
from gnn_cards.decks import views

__all__ = [
    "ACTION_ORDER",
    "BLACKJACK_PAYS",
    "BLACKJACK_RULES",
    "BLACKJACK_VALUE",
    "DECKS",
    "DOUBLE",
    "HIT",
    "MAX_HANDS",
    "SPLIT",
    "STAND",
    "SURRENDER",
    "SURRENDER_LOSS",
    "BlackjackRound",
    "Hand",
    "Policy",
    "SeatResult",
    "SettledHand",
    "dealer_hits",
    "dealer_must_peek",
    "dealer_upcard",
    "dealer_value",
    "hand_is_soft",
    "hand_total",
    "is_ace",
    "is_bust",
    "is_natural",
    "play_out",
    "player_options",
    "settle_hand",
]

DECKS: Final[int] = 6
MAX_HANDS: Final[int] = 4
BLACKJACK_VALUE: Final[int] = 21
BLACKJACK_PAYS: Final[float] = 1.5
SURRENDER_LOSS: Final[float] = 0.5

HIT: Final[str] = "hit"
STAND: Final[str] = "stand"
DOUBLE: Final[str] = "double"
SPLIT: Final[str] = "split"
SURRENDER: Final[str] = "surrender"

#: The canonical action order. A decision point offers a subset of it, always in
#: this order, so an action index never means a different action.
ACTION_ORDER: Final[tuple[str, ...]] = (HIT, STAND, DOUBLE, SPLIT, SURRENDER)

BLACKJACK_RULES: dict[str, Any] = {
    "n_players": 2,
    "deck": f"repeat(french52, {DECKS})",
    "dealer": "stands on all 17",
    "blackjack_pays": BLACKJACK_PAYS,
    "peek": "ace or ten-value upcard",
    "double": "any first two cards, after split allowed",
    "split": f"equal value, up to {MAX_HANDS} hands, aces take one card",
    "surrender": "late, first decision only",
    "dealer_draws": "only while a hand is live",
}

#: A seat's policy: ``(seat, hand index, hand, dealer upcard value, options)``.
Policy = Callable[[int, int, "Hand", int, tuple[str, ...]], str]

_VIEWS: dict[tuple[str, int, int], views.BlackjackValues] = {}


def _values(deck: DeckSpec) -> views.BlackjackValues:
    """Return the deck's blackjack view, cached by deck identity."""
    key = (deck.name, deck.n_types, deck.n_instances)
    cached = _VIEWS.get(key)
    if cached is None:
        cached = views.blackjack_value(deck)
        _VIEWS[key] = cached
    return cached


def _counts(deck: DeckSpec, cards: Sequence[int]) -> npt.NDArray[np.int64]:
    """Return counts by card type for a hand of card instances."""
    return views.card_counts(deck, [deck.type_of(int(card)) for card in cards])


def hand_total(deck: DeckSpec, cards: Sequence[int]) -> int:
    """Return the best total of a hand of card instances."""
    return _values(deck).total(_counts(deck, cards))


def hand_is_soft(deck: DeckSpec, cards: Sequence[int]) -> bool:
    """Return whether an ace counts 11 in the hand's best total."""
    value = _values(deck)
    counts = _counts(deck, cards)
    hard = int((counts * value.hard).sum())
    aces = int(counts[value.aces].sum())
    return aces > 0 and hard + 10 <= BLACKJACK_VALUE


def is_ace(deck: DeckSpec, card: int) -> bool:
    """Return whether a card is an ace, by the deck's declared labels."""
    return bool(_values(deck).aces[deck.type_of(int(card))])


def is_bust(deck: DeckSpec, cards: Sequence[int]) -> bool:
    """Return whether the hand is over 21."""
    return hand_total(deck, cards) > BLACKJACK_VALUE


def is_natural(deck: DeckSpec, cards: Sequence[int], *, from_split: bool = False) -> bool:
    """Return whether the hand is a two-card 21 that is not a split hand."""
    return not from_split and len(cards) == 2 and hand_total(deck, cards) == BLACKJACK_VALUE


def dealer_value(deck: DeckSpec, card: int) -> int:
    """Return a dealer card's value as it is shown: an ace is 11."""
    return int(_values(deck).soft[deck.type_of(int(card))])


def dealer_upcard(deck: DeckSpec, cards: Sequence[int]) -> int:
    """Return the value of the dealer's first card."""
    if not cards:
        raise ValueError("the dealer must hold at least its upcard")
    return dealer_value(deck, cards[0])


def dealer_hits(total: int) -> bool:
    """Return whether the dealer draws: it stands on all 17."""
    return total < 17


def dealer_must_peek(upcard: int) -> bool:
    """Return whether the dealer peeks for blackjack: an ace or a ten-value card."""
    if not 2 <= upcard <= 11:
        raise ValueError(f"an upcard value is 2..11, got {upcard!r}")
    return upcard >= 10


@dataclass(frozen=True, slots=True)
class Hand:
    """One player hand: its cards and the flags that change what it may do.

    ``stake`` is the original bet, doubled to two units when the hand doubles.
    ``from_split`` makes a two-card 21 an ordinary 21 rather than a blackjack, and
    ``split_aces`` marks a hand that receives one card and then stops.
    """

    cards: tuple[int, ...] = ()
    doubled: bool = False
    from_split: bool = False
    split_aces: bool = False
    surrendered: bool = False

    @property
    def stake(self) -> int:
        """Return the units this hand has at risk."""
        return 2 if self.doubled else 1

    def with_card(self, card: int) -> Hand:
        """Return the hand with one more card."""
        return replace(self, cards=(*self.cards, int(card)))

    def doubled_down(self, card: int) -> Hand:
        """Return the hand doubled with one more card."""
        return replace(self, cards=(*self.cards, int(card)), doubled=True)


@dataclass(frozen=True, slots=True)
class SettledHand:
    """One hand after settlement."""

    cards: tuple[int, ...]
    total: int
    stake: int
    outcome: str
    payoff: float


@dataclass(frozen=True, slots=True)
class SeatResult:
    """One seat's hands and their total payoff."""

    seat: int
    hands: tuple[SettledHand, ...]
    payoff: float


@dataclass(frozen=True, slots=True)
class BlackjackRound:
    """One round: every seat's result, the dealer's hand, and what it took.

    ``decisions`` is one tuple of ``(hand index, action)`` pairs per seat, in the
    order the decisions were taken, which is what the engine path must match.
    """

    seats: tuple[SeatResult, ...]
    dealer: tuple[int, ...]
    dealer_total: int
    dealer_natural: bool
    decisions: tuple[tuple[tuple[int, str], ...], ...]
    draws_used: int


def player_options(
    deck: DeckSpec,
    hand: Hand,
    *,
    n_hands: int,
    can_surrender: bool,
    dealer_natural: bool = False,
    allow_double: bool = True,
    allow_split: bool = True,
    allow_surrender: bool = True,
) -> tuple[str, ...]:
    """Return the canonical action subset this hand may take.

    Empty means the hand has nothing to decide: it is settled, or the dealer's
    peeked blackjack already ended the round. A natural, a busted hand and a split
    ace offer ``stand`` alone, so a policy always has an option to return.
    """
    if dealer_natural or hand.surrendered:
        return ()
    if hand.doubled:
        return ()
    if is_bust(deck, hand.cards) or is_natural(deck, hand.cards, from_split=hand.from_split):
        return (STAND,)
    if hand.split_aces:
        return (STAND,)
    names = [HIT, STAND]
    if allow_double and len(hand.cards) == 2:
        names.append(DOUBLE)
    if (
        allow_split
        and len(hand.cards) == 2
        and n_hands < MAX_HANDS
        and _is_pair(deck, hand.cards)
    ):
        names.append(SPLIT)
    if allow_surrender and can_surrender and len(hand.cards) == 2 and not hand.from_split:
        names.append(SURRENDER)
    return tuple(names)


def _is_pair(deck: DeckSpec, cards: Sequence[int]) -> bool:
    """Return whether two cards split: equal shown value, so a ten and a jack do."""
    value = _values(deck)
    return int(value.soft[deck.type_of(int(cards[0]))]) == int(
        value.soft[deck.type_of(int(cards[1]))]
    )


def settle_hand(
    deck: DeckSpec, hand: Hand, *, dealer_total: int, dealer_natural: bool
) -> SettledHand:
    """Return one hand's outcome and payoff against the dealer's final hand."""
    total = hand_total(deck, hand.cards)
    stake = hand.stake
    natural = is_natural(deck, hand.cards, from_split=hand.from_split)
    if hand.surrendered:
        outcome, payoff = "surrender", -SURRENDER_LOSS
    elif is_bust(deck, hand.cards):
        outcome, payoff = "bust", -float(stake)
    elif dealer_natural:
        outcome, payoff = ("push", 0.0) if natural else ("loss", -float(stake))
    elif natural:
        outcome, payoff = "blackjack", BLACKJACK_PAYS
    elif dealer_total > BLACKJACK_VALUE or total > dealer_total:
        outcome, payoff = "win", float(stake)
    elif total == dealer_total:
        outcome, payoff = "push", 0.0
    else:
        outcome, payoff = "loss", -float(stake)
    return SettledHand(cards=hand.cards, total=total, stake=stake, outcome=outcome, payoff=payoff)


def play_out(
    deck: DeckSpec,
    shoe: Sequence[int],
    *,
    n_seats: int,
    policies: Sequence[Policy],
    allow_double: bool = True,
    allow_split: bool = True,
    allow_surrender: bool = True,
) -> BlackjackRound:
    """Play one round from ``shoe`` in order and return every seat's result.

    ``shoe`` is a shuffled shoe as a card sequence and the round deals from its
    start. Seats play in seat order, each hand in the order it was created, and
    the dealer plays once at the end if any hand is still live. A policy is called
    with ``(seat, hand index, hand, upcard value, options)`` and must return one
    of the options it was given.
    """
    if n_seats < 1:
        raise ValueError("a round needs at least one seat")
    if len(policies) != n_seats:
        raise ValueError(f"one policy per seat is required: {len(policies)} for {n_seats} seats")
    cards = tuple(int(card) for card in shoe)
    cursor = 0

    def draw() -> int:
        nonlocal cursor
        if cursor >= len(cards):
            raise ValueError("the shoe ran out of cards")
        card = cards[cursor]
        cursor += 1
        return card

    dealt: list[list[int]] = [[] for _ in range(n_seats)]
    dealer_cards: list[int] = []
    for _ in range(2):
        for seat in range(n_seats):
            dealt[seat].append(draw())
        dealer_cards.append(draw())
    upcard = dealer_upcard(deck, dealer_cards)
    dealer_natural = dealer_must_peek(upcard) and hand_total(deck, dealer_cards) == BLACKJACK_VALUE

    hands: list[list[Hand]] = [[Hand(cards=tuple(dealt[seat]))] for seat in range(n_seats)]
    decisions: list[list[tuple[int, str]]] = [[] for _ in range(n_seats)]
    if not dealer_natural:
        for seat in range(n_seats):
            index = 0
            table = hands[seat]
            while index < len(table):
                hand = table[index]
                options = player_options(
                    deck,
                    hand,
                    n_hands=len(table),
                    can_surrender=index == 0 and not hand.from_split and not decisions[seat],
                    allow_double=allow_double,
                    allow_split=allow_split,
                    allow_surrender=allow_surrender,
                )
                if not options or options == (STAND,):
                    index += 1
                    continue
                action = policies[seat](seat, index, hand, upcard, options)
                if action not in options:
                    raise ValueError(
                        f"seat {seat} hand {index} played {action!r}, not one of {options}"
                    )
                decisions[seat].append((index, action))
                if action == HIT:
                    table[index] = hand.with_card(draw())
                elif action == DOUBLE:
                    table[index] = hand.doubled_down(draw())
                elif action == SURRENDER:
                    table[index] = replace(hand, surrendered=True)
                    index += 1
                elif action == SPLIT:
                    first, second = hand.cards
                    split_aces = is_ace(deck, first)
                    table[index] = Hand(
                        cards=(first, draw()), from_split=True, split_aces=split_aces
                    )
                    table.append(
                        Hand(cards=(second, draw()), from_split=True, split_aces=split_aces)
                    )
                elif action == STAND:
                    index += 1

    live = any(
        not hand.surrendered and not is_bust(deck, hand.cards)
        for seat_hands in hands
        for hand in seat_hands
    )
    if live and not dealer_natural:
        while dealer_hits(hand_total(deck, dealer_cards)):
            dealer_cards.append(draw())
    dealer_total = hand_total(deck, dealer_cards)

    results: list[SeatResult] = []
    for seat in range(n_seats):
        settled = tuple(
            settle_hand(deck, hand, dealer_total=dealer_total, dealer_natural=dealer_natural)
            for hand in hands[seat]
        )
        results.append(
            SeatResult(seat=seat, hands=settled, payoff=sum(hand.payoff for hand in settled))
        )
    return BlackjackRound(
        seats=tuple(results),
        dealer=tuple(dealer_cards),
        dealer_total=dealer_total,
        dealer_natural=dealer_natural,
        decisions=tuple(tuple(entry) for entry in decisions),
        draws_used=cursor,
    )
