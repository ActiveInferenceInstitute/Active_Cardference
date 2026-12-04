"""Per-game views of a deck: card decodes, rank orders, and point values.

Handoff §5: per-game **views** map attributes to game values without changing
the deck. A view here is a pure function of a :class:`~gnn_cards.core.deck.DeckSpec`
plus its declared attributes, and returns a read-only numpy array indexed by
**card-type id**. For ``french52`` (``id = rank_index * 4 + suit_index``,
``2c = 0 ... As = 51``) the array is therefore indexable with a card id and, for
a shoe, with ``deck.type_of(instance)``:

.. code-block:: python

    deck = load_deck("french52")
    values = blackjack_value(deck)
    int(values.hard[51])        # As, counted 1 unless the soft total fits: 1
    int(values.soft[51])        # 11

``repeat(french52, 6)`` keeps the same 52 card types and multiplies their
copies, so its view is still 52 entries wide and 312 instances read through it
as ``view[shoe.type_of(instance)]``. Views never cover instance ids directly.

Division of work: this module owns the classical card facts (rank order, point
values, suit colors) and the views over them; ``DeckSpec.type_attributes`` /
``DeckSpec.attribute_index`` own the id and attribute decoding. ``games/`` and
``eval/`` own a game's scoring rules that are more than card values (baccarat's
third-card tableau, blackjack's dealer policy, cribbage's pegging), and neither
deck YAML files nor ``games/`` may redeclare the tables here.

Every table is keyed by the *label spelling* of a declared attribute value and
is matched case-insensitively, with ``"T"`` and ``"10"`` as synonyms. Labels
outside a table raise :class:`DeckViewError` naming the attribute and the value:
``tarot78``'s trumps, ``uno108`` which declares no ``rank`` attribute, and
``hanabi50`` whose ranks are ``1..5`` (an ace must be spelled ``A``). A deck
that declares only a subset of the classical labels is fine — ``kuhn3`` and
``leduc6`` declare ``J``/``Q``/``K`` only; ``joker54`` needs ``overrides`` for
its jokers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from gnn_cards.core.deck import DeckSpec

__all__ = [
    "BACCARAT_NATURAL_TOTALS",
    "BACCARAT_RANK_VALUES",
    "BLACKJACK_RANK_VALUES",
    "CRIBBAGE_RANK_ORDER",
    "CRIBBAGE_RANK_VALUES",
    "FRENCH_SUIT_COLORS",
    "POKER_RANK_ORDER",
    "BlackjackValues",
    "DeckViewError",
    "PokerRankOrder",
    "baccarat_natural",
    "baccarat_total",
    "baccarat_value",
    "blackjack_total",
    "blackjack_value",
    "card_counts",
    "cribbage_rank_order",
    "cribbage_value",
    "poker_rank_order",
    "rank_values",
    "suit_colors",
]


class DeckViewError(ValueError):
    """Raised when a deck has no view for the requested attribute or label."""


BLACKJACK_RANK_VALUES: Final[Mapping[str, int]] = MappingProxyType(
    {
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "T": 10,
        "J": 10,
        "Q": 10,
        "K": 10,
        "A": 1,
    }
)
"""Blackjack card values with every ace counted 1 (see :func:`blackjack_total`)."""

BACCARAT_RANK_VALUES: Final[Mapping[str, int]] = MappingProxyType(
    {
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "T": 0,
        "J": 0,
        "Q": 0,
        "K": 0,
        "A": 1,
    }
)
"""Baccarat/Punto Banco point values: tens and court cards count 0."""

BACCARAT_NATURAL_TOTALS: Final[tuple[int, ...]] = (8, 9)
"""Two-card totals that end the coup immediately."""

POKER_RANK_ORDER: Final[Mapping[str, int]] = MappingProxyType(
    {
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "T": 10,
        "J": 11,
        "Q": 12,
        "K": 13,
        "A": 14,
    }
)
"""High-card order; the ace ranks above the king (14)."""

CRIBBAGE_RANK_VALUES: Final[Mapping[str, int]] = MappingProxyType(
    {
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "T": 10,
        "J": 10,
        "Q": 10,
        "K": 10,
        "A": 1,
    }
)
"""Cribbage fifteens values; court cards count 10, the ace 1."""

CRIBBAGE_RANK_ORDER: Final[Mapping[str, int]] = MappingProxyType(
    {
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
        "6": 6,
        "7": 7,
        "8": 8,
        "9": 9,
        "T": 10,
        "J": 11,
        "Q": 12,
        "K": 13,
        "A": 1,
    }
)
"""Cribbage run and pair order; the ace ranks below the deuce (1)."""

FRENCH_SUIT_COLORS: Final[Mapping[str, str]] = MappingProxyType(
    {"C": "black", "D": "red", "H": "red", "S": "black"}
)
"""French suit colors, mirroring the ``color:`` metadata in ``french52.yaml``."""


def _canonical(label: Any) -> str:
    """Canonical table key for a declared attribute value."""
    text = str(label).strip()
    return "T" if text in {"10", "t"} else text.upper()


def _labels(deck: DeckSpec, attribute: str, view_name: str) -> list[Any]:
    """Return the declared label of ``attribute`` for every card type."""
    try:
        domain = deck.attributes[attribute]
    except KeyError as exc:
        raise DeckViewError(
            f"{view_name}: deck {deck.name!r} has no attribute {attribute!r}; "
            f"declared attributes are {list(deck.attributes)}"
        ) from exc
    column = tuple(deck.attributes).index(attribute)
    return [domain[int(code)] for code in deck.cards[:, column]]


def _mapped_view(
    deck: DeckSpec,
    attribute: str,
    table: Mapping[str, int] | Mapping[str, str],
    overrides: Mapping[str, int] | Mapping[str, str] | None,
    view_name: str,
) -> list[Any]:
    """Return one mapped value per card type, in card-type id order."""
    keys = {_canonical(label): value for label, value in table.items()}
    if overrides:
        keys.update({_canonical(label): value for label, value in overrides.items()})
    mapped: list[Any] = []
    for label in _labels(deck, attribute, view_name):
        try:
            mapped.append(keys[_canonical(label)])
        except KeyError as exc:
            raise DeckViewError(
                f"{view_name}: deck {deck.name!r} attribute {attribute!r} label "
                f"{label!r} has no value; pass overrides={{{label!r}: ...}} to supply one"
            ) from exc
    return mapped


def _read_only(values: npt.NDArray[Any]) -> npt.NDArray[Any]:
    values.setflags(write=False)
    return values


def rank_values(
    deck: DeckSpec,
    mapping: Mapping[str, int],
    *,
    attribute: str = "rank",
    overrides: Mapping[str, int] | None = None,
) -> npt.NDArray[np.int64]:
    """Map every card type to an integer declared over one rank attribute.

    This is the generic form of the game views below: call it to declare a
    project-specific view without touching this module, or to extend a classical
    table with ``overrides``.

    Args:
        deck: the deck to view; it must declare ``attribute``.
        mapping: label to value, keyed by label spelling (``"A"``, ``"T"`` or
            ``"10"``, ``2``; case-insensitive).
        attribute: name of the declared attribute holding the rank labels.
        overrides: extra or replacement labels, for decks whose ranks are not
            classical (``joker54``'s jokers, for example).

    Returns:
        Read-only ``(n_types,)`` ``int64`` array indexed by card-type id. A deck
        that declares a subset of the table's labels is fine; only labels
        missing from the table raise.

    Raises:
        DeckViewError: the deck has no such attribute, or a card type's label is
            in neither ``mapping`` nor ``overrides`` (the error names both).
    """
    mapped = _mapped_view(deck, attribute, mapping, overrides, "rank_values")
    return _read_only(np.array(mapped, dtype=np.int64))


@dataclass(frozen=True, slots=True)
class BlackjackValues:
    """Per-card-type blackjack values, indexed by card-type id.

    Attributes:
        hard: ace counts 1; every other type its blackjack value.
        soft: ace counts 11; identical to ``hard`` on non-ace types.
        aces: True for the card types whose declared rank is an ace.
    """

    hard: npt.NDArray[np.int64]
    soft: npt.NDArray[np.int64]
    aces: npt.NDArray[np.bool_]

    def total(self, counts: npt.ArrayLike) -> int:
        """Return the best blackjack total of a hand given per-type counts.

        ``counts`` is a ``(n_types,)`` count vector: for a list of card-type ids,
        :func:`card_counts` (or ``to_counts`` in ``core/encodings.py``) builds
        one. A shoe of repeated copies still has ``n_types`` types, so the
        vector stays 52 entries wide for ``repeat(french52, 6)``.
        """
        vector = np.asarray(counts, dtype=np.int64)
        if vector.shape != self.hard.shape:
            raise ValueError(
                f"counts must have one entry per card type ({self.hard.shape[0]}), "
                f"got shape {vector.shape}"
            )
        return blackjack_total(int((vector * self.hard).sum()), int(vector[self.aces].sum()))


def blackjack_value(
    deck: DeckSpec,
    *,
    attribute: str = "rank",
    overrides: Mapping[str, int] | None = None,
) -> BlackjackValues:
    """Return per-card-type blackjack values with dual-valued aces.

    ``hard`` counts an ace as 1 and ``soft`` counts it as 11; ``aces`` marks the
    ace types by their declared label, so an override cannot accidentally make a
    joker flex like an ace. Totals come from :func:`blackjack_total` (or
    :meth:`BlackjackValues.total`), which is the only place the ace flexes.
    Dealer hit/stand policy, busts, and payouts are game rules, not views.
    """
    hard = rank_values(deck, BLACKJACK_RANK_VALUES, attribute=attribute, overrides=overrides)
    soft = hard.copy()
    aces = np.array(
        [_canonical(label) == "A" for label in _labels(deck, attribute, "blackjack_value")],
        dtype=np.bool_,
    )
    soft[aces] = 11
    return BlackjackValues(hard=hard, soft=_read_only(soft), aces=_read_only(aces))


def blackjack_total(hard_sum: int, aces: int) -> int:
    """Return the best blackjack total: aces count 1, plus 10 when one fits.

    Args:
        hard_sum: the hand sum with every ace counted 1
            (``sum(counts * values.hard)``).
        aces: how many aces the hand holds.

    Returns:
        ``hard_sum + 10`` when the hand holds an ace and that total stays at or
        below 21, otherwise ``hard_sum``. At most one ace can count 11 without
        busting, so no other case exists.
    """
    if hard_sum < 0 or aces < 0:
        raise ValueError("hard_sum and aces must be non-negative")
    if aces and hard_sum + 10 <= 21:
        return hard_sum + 10
    return hard_sum


def baccarat_value(
    deck: DeckSpec,
    *,
    attribute: str = "rank",
    overrides: Mapping[str, int] | None = None,
) -> npt.NDArray[np.int64]:
    """Return per-card-type Baccarat/Punto Banco values.

    ``A = 1``, ``2..9`` their face value, ``T``/``J``/``Q``/``K`` = 0. The
    third-card tableau is game policy and lives in the baccarat game module.
    """
    return rank_values(deck, BACCARAT_RANK_VALUES, attribute=attribute, overrides=overrides)


def baccarat_total(values: npt.ArrayLike) -> int:
    """Return the Baccarat total of per-card values: the sum modulo 10.

    Args:
        values: per-card values, for example ``baccarat_value(deck)[card_ids]``.
            For a count vector, use
            ``int((counts * baccarat_value(deck)).sum() % 10)``.
    """
    array = np.asarray(values, dtype=np.int64)
    if array.size == 0:
        return 0
    return int(array.sum() % 10)


def baccarat_natural(total: int, *, n_cards: int | None = None) -> bool:
    """Return whether a Baccarat total is a natural (8 or 9).

    A natural is a property of the first two cards, so pass ``n_cards`` when the
    hand length is known: a three-card hand totalling 8 or 9 is not a natural.
    """
    if total not in BACCARAT_NATURAL_TOTALS:
        return False
    return n_cards is None or n_cards == 2


@dataclass(frozen=True, slots=True)
class PokerRankOrder:
    """Per-card-type poker ranks, indexed by card-type id.

    Attributes:
        high: 2..14, with the ace above the king.
        low: 2..14 with the ace at 1 (the A-5 wheel), or equal to ``high``.
    """

    high: npt.NDArray[np.int64]
    low: npt.NDArray[np.int64]


def poker_rank_order(
    deck: DeckSpec,
    *,
    ace_low_allowed: bool = True,
    attribute: str = "rank",
    overrides: Mapping[str, int] | None = None,
) -> PokerRankOrder:
    """Return per-card-type poker rank orders: ``high`` (ace above king) and ``low``.

    Args:
        deck: the deck to view; it must declare ``attribute``.
        ace_low_allowed: when True, ``low`` ranks the ace below the deuce (1) so
            the A-5 wheel straight is expressible; when False, ``low`` equals
            ``high``.
        attribute: name of the declared attribute holding the rank labels.
        overrides: extra or replacement labels for non-classical ranks.

    Returns:
        :class:`PokerRankOrder` with two read-only ``(n_types,)`` arrays:
        ``high`` is 2..14 with the ace at 14, ``low`` the same except the ace at
        1. Hearts, war, and euchre comparisons use ``high``. A deck declaring
        only ``J``/``Q``/``K`` (``kuhn3``, ``leduc6``) orders those three without
        an error.
    """
    high = rank_values(deck, POKER_RANK_ORDER, attribute=attribute, overrides=overrides)
    if not ace_low_allowed:
        return PokerRankOrder(high=high, low=high)
    low = high.copy()
    low[high == POKER_RANK_ORDER["A"]] = 1
    return PokerRankOrder(high=high, low=_read_only(low))


def cribbage_value(
    deck: DeckSpec,
    *,
    attribute: str = "rank",
    overrides: Mapping[str, int] | None = None,
) -> npt.NDArray[np.int64]:
    """Return per-card-type cribbage values for fifteens: ``A = 1``, court cards 10."""
    return rank_values(deck, CRIBBAGE_RANK_VALUES, attribute=attribute, overrides=overrides)


def cribbage_rank_order(
    deck: DeckSpec,
    *,
    attribute: str = "rank",
    overrides: Mapping[str, int] | None = None,
) -> npt.NDArray[np.int64]:
    """Return per-card-type cribbage order for runs and pairs: ``A = 1 .. K = 13``."""
    return rank_values(deck, CRIBBAGE_RANK_ORDER, attribute=attribute, overrides=overrides)


def suit_colors(
    deck: DeckSpec,
    *,
    attribute: str = "suit",
    colors: Mapping[str, str] | None = None,
) -> npt.NDArray[np.str_]:
    """Return per-card-type suit colors, ``"red"`` or ``"black"``.

    The default table is the classical French mapping (``c``/``s`` black,
    ``d``/``h`` red), the same data ``french52.yaml`` records as ``color:``
    metadata; the deck-file loader keeps domains only, so decks reusing the
    ``c/d/h/s`` domain share this table and others pass ``colors=``.

    Args:
        deck: the deck to view; it must declare ``attribute``.
        attribute: name of the declared attribute holding the suit labels.
        colors: label to color, replacing the default table for the labels it
            names.

    Raises:
        DeckViewError: the deck has no such attribute, or a suit label is in
            neither the default table nor ``colors``.
    """
    mapped = _mapped_view(deck, attribute, FRENCH_SUIT_COLORS, colors, "suit_colors")
    return _read_only(np.array(mapped, dtype=str))


def card_counts(deck: DeckSpec, card_ids: Sequence[int]) -> npt.NDArray[np.int64]:
    """Return the count vector of card-type ids: ``(n_types,)``, one entry per type.

    Convenience for the ``total`` helpers:
    ``blackjack_value(deck).total(card_counts(deck, hand_ids))``.
    """
    vector = np.zeros(deck.n_types, dtype=np.int64)
    for card_id in card_ids:
        if isinstance(card_id, bool) or not isinstance(card_id, int):
            raise ValueError("card-type ids must be ints")
        if not 0 <= card_id < deck.n_types:
            raise ValueError(f"card-type id {card_id} is outside [0, {deck.n_types})")
        vector[card_id] += 1
    return vector
