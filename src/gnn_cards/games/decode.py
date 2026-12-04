"""Deck-backed card decoding shared by the game modules.

A game must never restate the id convention, the rank order, or a card's labels:
those are the deck's declaration. These helpers are thin wrappers over the core's
``DeckSpec.card_attributes`` / ``attribute_index``, so a game module has one
import for the two things it needs:

- :func:`card_faces` names cards symbolically (``{"rank": "A", "suit": "s"}``)
  for observations and records, never as bare ids;
- :func:`rank_keys` maps every instance to the position of its declared rank
  label in the deck's declared rank domain, which is the comparison order games
  use (``french52`` declares ``2..A``, so the ace is high; ``kuhn3`` declares
  ``J, Q, K``).
"""

from __future__ import annotations

from collections.abc import Sequence

from gnn_cards.core.deck import DeckSpec

__all__ = ["card_attributes", "card_faces", "rank_index", "rank_keys"]


def card_attributes(deck: DeckSpec, instance: int) -> dict[str, str]:
    """Return the declared attribute values of one instance, as strings."""
    return {
        name: str(value) for name, value in deck.card_attributes(int(instance)).items()
    }


def card_faces(deck: DeckSpec, instances: Sequence[int]) -> list[dict[str, str]]:
    """Return the declared attribute values of each instance, in order."""
    return [card_attributes(deck, int(instance)) for instance in instances]


def rank_index(deck: DeckSpec, instance: int, *, attribute: str = "rank") -> int:
    """Return the position of ``instance``'s rank label in the declared domain."""
    values = deck.card_attributes(int(instance))
    try:
        value = values[attribute]
    except KeyError as exc:
        raise KeyError(f"deck {deck.name!r} has no attribute {attribute!r}") from exc
    return int(deck.attribute_index(attribute, value))


def rank_keys(deck: DeckSpec, *, attribute: str = "rank") -> dict[int, int]:
    """Return one rank index per physical card instance, lowest first.

    The keys are the ids the deck actually contains, in ascending order: a deck
    whose types have different copy counts has holes in its id space (``uno108``
    runs to 215 for 108 cards), so ``range(n_instances)`` would miss every id at
    or past ``n_instances`` and answer for ids that are not cards at all.
    """
    return {
        instance: rank_index(deck, instance, attribute=attribute)
        for instance in sorted(int(one) for one in deck.instances())
    }
