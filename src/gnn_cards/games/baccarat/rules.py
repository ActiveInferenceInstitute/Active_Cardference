"""Baccarat (Punto Banco) rule core: the third-card tableau and settlement.

Handoff §7 and §11.5. Pure rules: no engine import, no randomness. Card values
come from the shared deck views (``baccarat_value``, ``baccarat_total``,
``baccarat_natural``); the tableau and the settlement are game policy and live
here, not in a deck file.

The exact analyzer in :mod:`gnn_cards.eval.baccarat_exact` enumerates the same
tableau over the ten value classes, and ``tests/games/test_baccarat_game.py`` pins
the two against each other, so a change to one that the other does not make
fails.

One coup: two cards to the player and two to the banker, player first; a
two-card 8 or 9 is a natural and ends the coup; otherwise the player draws on
0..5 and stands on 6..7, and the banker draws under :func:`banker_draws`. The
higher total wins and equal totals tie. Banker wins pay 1:1 less the 5 %
commission, tie pays 8:1, and a tie pushes the player and banker bets.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from gnn_cards.core.deck import DeckSpec
from gnn_cards.decks import views

BANKER: Final[str] = "banker"
PLAYER: Final[str] = "player"
TIE: Final[str] = "tie"
BETS: Final[tuple[str, str, str]] = (BANKER, PLAYER, TIE)

BANKER_COMMISSION: Final[float] = 0.05
TIE_PAYOUT: Final[float] = 8.0
PLAYER_DRAWS_THROUGH: Final[int] = 5
#: When the player stood, the banker draws on 0..5; once the player drew, the
#: third-card tableau in :func:`banker_draws` governs instead.
BANKER_DRAWS_THROUGH: Final[int] = 5
NATURAL_TOTAL: Final[int] = 8

#: The declared rules, for receipts and for the exact analyzer's ``edges(rules)``.
BACCARAT_RULES: Final[dict[str, object]] = {
    "decks": 8,
    "banker_commission": BANKER_COMMISSION,
    "tie_payout": TIE_PAYOUT,
    "player_draws_through": PLAYER_DRAWS_THROUGH,
    "banker_draws_through": BANKER_DRAWS_THROUGH,
    "natural_total": NATURAL_TOTAL,
}

__all__ = [
    "BACCARAT_RULES",
    "BANKER",
    "BANKER_COMMISSION",
    "BANKER_DRAWS_THROUGH",
    "BETS",
    "NATURAL_TOTAL",
    "PLAYER",
    "PLAYER_DRAWS_THROUGH",
    "TIE",
    "TIE_PAYOUT",
    "Coup",
    "banker_draws",
    "hand_total",
    "is_natural",
    "outcome",
    "payoff",
    "player_draws",
    "resolve_coup",
]


@dataclass(frozen=True, slots=True)
class Coup:
    """One resolved coup: the hands, their totals, and the outcome."""

    player: tuple[int, ...]
    banker: tuple[int, ...]
    player_total: int
    banker_total: int
    outcome: str
    natural: bool

    @property
    def cards_used(self) -> int:
        """Number of cards the coup consumed from the shoe, in deal order."""
        return len(self.player) + len(self.banker)


def hand_total(deck: DeckSpec, cards: Sequence[int]) -> int:
    """Return the Baccarat total of a hand of card instances: the sum modulo ten."""
    values = views.baccarat_value(deck)[[deck.type_of(int(card)) for card in cards]]
    return views.baccarat_total(values)


def is_natural(deck: DeckSpec, cards: Sequence[int]) -> bool:
    """Return whether a hand is a natural: a two-card total of 8 or 9."""
    return views.baccarat_natural(hand_total(deck, cards), n_cards=len(cards))


def player_draws(player_total: int, *, natural: bool) -> bool:
    """Return whether the player draws: on 0..5, unless the coup is a natural."""
    if not 0 <= player_total <= 9:
        raise ValueError(f"player_total is 0..9, got {player_total!r}")
    return not natural and player_total <= PLAYER_DRAWS_THROUGH


def banker_draws(banker_total: int, player_third: int) -> bool:
    """Return whether the banker draws under the standard Punto Banco tableau.

    ``banker_total`` is the banker's two-card total modulo ten and
    ``player_third`` the value of the player's third card. The banker draws on
    0..2 always, on 3 unless the third card is an 8, on 4 against 2..7, on 5
    against 4..7, on 6 against 6..7, and never on 7..9.
    """
    if not 0 <= banker_total <= 9:
        raise ValueError(f"banker_total is 0..9, got {banker_total!r}")
    if not 0 <= player_third <= 9:
        raise ValueError(f"player_third is 0..9, got {player_third!r}")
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


def outcome(player_total: int, banker_total: int) -> str:
    """Return the coup's outcome: ``player``, ``banker`` or ``tie``."""
    if player_total > banker_total:
        return PLAYER
    if banker_total > player_total:
        return BANKER
    return TIE


def payoff(bet: str, result: str, stake: float = 1.0) -> float:
    """Return a seat's profit for ``bet`` when the coup resolves to ``result``.

    A banker win pays 1:1 less :data:`BANKER_COMMISSION`, a player win pays 1:1,
    and a tie pays :data:`TIE_PAYOUT`:1 while pushing the player and banker bets.
    """
    if bet not in BETS:
        raise ValueError(f"bet must be one of {BETS}, got {bet!r}")
    if result not in BETS:
        raise ValueError(f"result must be one of {BETS}, got {result!r}")
    if result == TIE:
        return TIE_PAYOUT * stake if bet == TIE else 0.0
    if bet == result:
        return (1.0 - BANKER_COMMISSION) * stake if bet == BANKER else stake
    return -stake


def resolve_coup(deck: DeckSpec, cards: Sequence[int]) -> Coup:
    """Resolve one coup from a shoe in Punto Banco deal order.

    ``cards`` is the shoe in the order the coup deals it: player, banker,
    player, banker, then a third card for the player if the player draws and a
    third card for the banker if the tableau says so. Only the cards the coup
    needs are read; :attr:`Coup.cards_used` says how many that was.
    """
    if len(cards) < 4:
        raise ValueError(f"a coup needs at least four cards, got {len(cards)}")

    def take(position: int) -> int:
        if position >= len(cards):
            raise ValueError(
                f"the shoe ran out: the coup needs {position + 1} cards, got {len(cards)}"
            )
        return int(cards[position])

    player = [take(0), take(2)]
    banker = [take(1), take(3)]
    player_total = hand_total(deck, player)
    banker_total = hand_total(deck, banker)
    natural = is_natural(deck, player) or is_natural(deck, banker)
    if not natural:
        if player_draws(player_total, natural=False):
            player.append(take(4))
            player_total = hand_total(deck, player)
            third_value = int(views.baccarat_value(deck)[deck.type_of(player[-1])])
            if banker_draws(banker_total, third_value):
                banker.append(take(5))
                banker_total = hand_total(deck, banker)
        elif banker_total <= BANKER_DRAWS_THROUGH:
            banker.append(take(4))
            banker_total = hand_total(deck, banker)
    return Coup(
        player=tuple(player),
        banker=tuple(banker),
        player_total=player_total,
        banker_total=banker_total,
        outcome=outcome(player_total, banker_total),
        natural=natural,
    )
