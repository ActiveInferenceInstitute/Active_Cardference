"""Canonical card-type id mapping for the committed French 52 deck.

The repository fixes card-type ids as **rank-major** product order
(``core/deck.py`` docstring and ``docs/architecture.md`` §5)::

    id = rank_index * 4 + suit_index

over ranks ``[2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A]`` and suits
``[c, d, h, s]``.  So ``2c = 0`` and ``As = 51``.

This module is the single place where the evaluators translate between the
integer ids the core loader produces and symbolic ``(rank, suit)`` cards.  If
the core convention ever changes, only this module changes.  Golden records
store symbolic cards, never bare ids, so a convention change cannot invalidate a
stored result.

The evaluators themselves work on *type* ids ``0..51`` and translate them with
``rank_index``/``suit_index`` from here.  That arithmetic is only meaningful when
the ids really are this deck's, so a caller holding a deck maps its physical
instances through :func:`french52_type_ids`, which refuses a deck whose type ids
are laid out differently instead of mistranslating them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from gnn_cards.core.deck import DeckSpec

FRENCH52_RANKS: Final[tuple[str, ...]] = (
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "T",
    "J",
    "Q",
    "K",
    "A",
)
"""Rank domain in declared order; ``rank_index`` 0..12."""

FRENCH52_SUITS: Final[tuple[str, ...]] = ("c", "d", "h", "s")
"""Suit domain in declared order; ``suit_index`` 0..3."""

N_RANKS: Final[int] = 13
N_SUITS: Final[int] = 4
N_FRENCH52: Final[int] = N_RANKS * N_SUITS
"""Number of distinct French 52 card types (52)."""

RANK_INDEX: Final[dict[str, int]] = {rank: index for index, rank in enumerate(FRENCH52_RANKS)}
SUIT_INDEX: Final[dict[str, int]] = {suit: index for index, suit in enumerate(FRENCH52_SUITS)}

ACE_HIGH_INDEX: Final[int] = 12
"""Rank index of the ace when ranked high (``A``)."""

ACE_LOW_INDEX: Final[int] = 0
"""Rank index of the deuce, used as the low end of the A-5 wheel straight."""


def french52_id(rank: str, suit: str) -> int:
    """Return the rank-major card-type id for a symbolic ``(rank, suit)`` card.

    Args:
        rank: One of ``FRENCH52_RANKS``.
        suit: One of ``FRENCH52_SUITS``.

    Returns:
        ``rank_index * 4 + suit_index``.

    Raises:
        KeyError: If ``rank`` or ``suit`` is not in the declared domain.
    """
    return RANK_INDEX[rank] * N_SUITS + SUIT_INDEX[suit]


def french52_rank_suit(card_id: int) -> tuple[str, str]:
    """Return the symbolic ``(rank, suit)`` for a French 52 card-type id."""
    if not 0 <= card_id < N_FRENCH52:
        raise ValueError(f"french52 card id out of range: {card_id}")
    return FRENCH52_RANKS[card_id // N_SUITS], FRENCH52_SUITS[card_id % N_SUITS]


def french52_rank_index(card_id: int) -> int:
    """Return the rank index of a French 52 card-type id."""
    if not 0 <= card_id < N_FRENCH52:
        raise ValueError(f"french52 card id out of range: {card_id}")
    return card_id // N_SUITS


def french52_suit_index(card_id: int) -> int:
    """Return the suit index of a French 52 card-type id."""
    if not 0 <= card_id < N_FRENCH52:
        raise ValueError(f"french52 card id out of range: {card_id}")
    return card_id % N_SUITS


def french52_cards(*cards: tuple[str, str]) -> tuple[int, ...]:
    """Map symbolic ``(rank, suit)`` cards to French 52 ids in argument order."""
    return tuple(french52_id(rank, suit) for rank, suit in cards)


def require_french52_layout(deck: DeckSpec) -> None:
    """Raise unless ``deck``'s type ids are exactly the French 52 layout.

    A deck that declares its 52 types in another order, or declares 54 of them
    (``uno108`` has 54 types over a 108-card id space), would be silently
    mistranslated by ``id // 4`` and ``id % 4``.  Instead of trusting the deck,
    decode all of its types and compare them with the French 52 spelling, which
    catches both a different domain and a different pairing of the two domains.

    Args:
        deck: The deck whose type ids a caller wants to treat as French 52 ids.

    Raises:
        ValueError: If the deck's type count or rank/suit domains differ from
            the French 52 declaration, or any type id decodes to another card.
    """
    if deck.n_types != N_FRENCH52:
        raise ValueError(
            f"deck {deck.name!r} has {deck.n_types} card types, and the french52 "
            f"convention needs exactly {N_FRENCH52}"
        )
    for attribute, domain in (("rank", FRENCH52_RANKS), ("suit", FRENCH52_SUITS)):
        declared = tuple(str(value) for value in deck.attributes.get(attribute, ()))
        if declared != domain:
            raise ValueError(
                f"deck {deck.name!r} declares {attribute} as {declared}, and the "
                f"french52 convention needs {domain}"
            )
    for card_id in range(N_FRENCH52):
        faces = {name: str(value) for name, value in deck.type_attributes(card_id).items()}
        expected = french52_rank_suit(card_id)
        if (faces.get("rank"), faces.get("suit")) != expected:
            raise ValueError(
                f"deck {deck.name!r} type {card_id} is {faces}, and the french52 "
                f"convention needs {expected[0]}{expected[1]}"
            )


def french52_type_ids(deck: DeckSpec, instances: Sequence[int]) -> tuple[int, ...]:
    """Map a deck's physical card instances to French 52 type ids, in order.

    ``french52`` is its own type space, while a shoe built from it
    (``repeat(french52, 6)``) has six physical copies per type: every copy maps
    to the same type id, which is what the evaluators enumerate.

    Args:
        deck: The deck the instances belong to.
        instances: Physical instance ids of ``deck``.

    Returns:
        One French 52 type id (0..51) per instance, in argument order.

    Raises:
        ValueError: If ``deck`` is not laid out as French 52, or an instance is
            not an id of that deck.
    """
    require_french52_layout(deck)
    return tuple(deck.type_of(int(instance)) for instance in instances)


__all__ = [
    "ACE_HIGH_INDEX",
    "ACE_LOW_INDEX",
    "FRENCH52_RANKS",
    "FRENCH52_SUITS",
    "N_FRENCH52",
    "N_RANKS",
    "N_SUITS",
    "RANK_INDEX",
    "SUIT_INDEX",
    "french52_cards",
    "french52_id",
    "french52_rank_index",
    "french52_rank_suit",
    "french52_suit_index",
    "french52_type_ids",
    "require_french52_layout",
]
