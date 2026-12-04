"""War's rule core: a deterministic battle simulation over card sequences.

Handoff §11.6: War is the canonical throughput benchmark, and its validation
question is the distribution of game length plus the probability of
non-termination under a deterministic pickup order. Nothing here imports the
engine: :mod:`gnn_cards.games.war.hooks` runs the same rules one battle per
engine step, and the two paths are compared on the same deal in
``tests/games/test_war.py``.

Rules, fixed and recorded in :data:`RULES`:

- 52 cards; ranks compare in the deck's declared rank order (ace high).
- Each seat holds a face-down pile, top first; both flip their top card.
- The higher rank takes the whole table and places it at the bottom of its pile,
  in play order (the deterministic pickup order).
- Equal ranks start a war: each seat adds ``face_down`` cards face down, then one
  face up; the higher decides, and a further tie repeats the war.
- A seat that cannot complete a war (fewer than ``face_down + 1`` cards) loses;
  if both are short, the larger pile wins and equal piles draw.
- A game that repeats a pre-battle position is a cycle: with a deterministic
  pickup order it never terminates, and :func:`play_out` reports it exactly
  instead of simulating forever.

Bindings: :func:`rank_keys` derives the comparison order from the deck's declared
attributes. It is a thin bridge until the deck views
(``gnn_cards.decks.views.poker_rank_order``) land; then it delegates, so the
ordering has one home.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from gnn_cards.core.deck import DeckSpec
from gnn_cards.core.rng import fisher_yates
from gnn_cards.games import decode

__all__ = [
    "DEFAULT_MAX_BATTLES",
    "RULES",
    "WAR_FACE_DOWN",
    "WarOutcome",
    "card_faces",
    "deal_piles",
    "play_out",
    "rank_keys",
]

WAR_FACE_DOWN = 3
"""Face-down spoils each seat adds when a war starts (classic three-card war)."""

DEFAULT_MAX_BATTLES = 20_000
"""Battle cap for one game before it is reported as undecided."""

RULES: Mapping[str, Any] = {
    "n_players": 2,
    "comparison": "declared-rank-order",
    "face_down_for_war": WAR_FACE_DOWN,
    "collect": "play-order",
    "cannot_complete_war": "short seat loses; both short, larger pile wins",
    "repeat_position": "cycle",
}


def rank_keys(deck: DeckSpec, *, attribute: str = "rank") -> dict[int, int]:
    """Return one rank key per card instance, lowest first.

    Thin delegation to :func:`gnn_cards.games.decode.rank_keys`, which reads the
    deck's declared attribute order instead of restating it.
    """
    return decode.rank_keys(deck, attribute=attribute)


def card_faces(deck: DeckSpec, instances: Sequence[int]) -> list[dict[str, str]]:
    """Return the declared attribute values of each instance, as strings.

    Cards are recorded symbolically (``{"rank": "A", "suit": "s"}``), never as
    bare ids; see :func:`gnn_cards.games.decode.card_faces`.
    """
    return decode.card_faces(deck, instances)


@dataclass(frozen=True, slots=True)
class WarOutcome:
    """The result of one simulated game.

    ``battles`` counts top-level battles (one flip each way); ``flips`` counts
    every face-up comparison, so a game with wars has ``flips > battles``.
    ``reason`` is one of ``empty-pile``, ``cannot-war``, ``battle-cap``, or
    ``cycle``; ``cycle_length`` is the number of battles in the detected cycle.
    """

    winner: int | None
    battles: int
    flips: int
    wars: int
    sizes: tuple[int, int]
    reason: str
    cycle_length: int | None = None
    battle_log: tuple[tuple[int, int], ...] = ()

    @property
    def stopped(self) -> bool:
        """Return whether the game hit the cap or a cycle instead of ending."""
        return self.reason in {"battle-cap", "cycle"}

    @property
    def draw(self) -> bool:
        """Return whether the game ended with no winner."""
        return self.winner is None and not self.stopped

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready outcome."""
        return {
            "winner": self.winner,
            "battles": self.battles,
            "flips": self.flips,
            "wars": self.wars,
            "sizes": list(self.sizes),
            "reason": self.reason,
            "cycle_length": self.cycle_length,
            "stopped": self.stopped,
        }


def _require_ranks(piles: Sequence[Sequence[int]], ranks: Mapping[int, int]) -> None:
    for pile in piles:
        for card in pile:
            if card not in ranks:
                raise KeyError(f"rank keys have no entry for card {card!r}")


def play_out(
    piles: Sequence[Sequence[int]],
    ranks: Mapping[int, int],
    *,
    max_battles: int = DEFAULT_MAX_BATTLES,
    face_down: int = WAR_FACE_DOWN,
    detect_cycles: bool = True,
    record_battles: int = 0,
) -> WarOutcome:
    """Play one game out deterministically and return its outcome.

    ``piles`` is ``(seat 0 pile, seat 1 pile)``, each with its top card first.
    ``ranks`` maps card ids to comparable keys. ``detect_cycles`` records the
    pre-battle position of both piles; a repeat is an exact non-termination
    proof, because the pickup order is deterministic. ``record_battles`` keeps
    the face-up pair of the first N battles in the outcome, for symbolic records.
    """
    if len(piles) != 2:
        raise ValueError(f"war needs exactly 2 piles, got {len(piles)}")
    if max_battles < 1:
        raise ValueError("max_battles must be positive")
    if face_down < 0:
        raise ValueError("face_down must be non-negative")
    if record_battles < 0:
        raise ValueError("record_battles must be non-negative")
    _require_ranks(piles, ranks)

    first = [int(card) for card in piles[0]]
    second = [int(card) for card in piles[1]]
    table: list[int] = []
    battle_log: list[tuple[int, int]] = []
    battles = 0
    flips = 0
    wars = 0
    seen: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}

    def outcome(winner: int | None, reason: str, cycle_length: int | None = None) -> WarOutcome:
        return WarOutcome(
            winner=winner,
            battles=battles,
            flips=flips,
            wars=wars,
            sizes=(len(first), len(second)),
            reason=reason,
            cycle_length=cycle_length,
            battle_log=tuple(battle_log),
        )

    while True:
        if not first or not second:
            return outcome(1 if not first else 0, "empty-pile")
        if battles >= max_battles:
            return outcome(None, "battle-cap")
        if detect_cycles:
            position = (tuple(first), tuple(second))
            if position in seen:
                return outcome(None, "cycle", cycle_length=battles - seen[position])
            seen[position] = battles

        battles += 1
        flips += 1
        top_first = first.pop(0)
        top_second = second.pop(0)
        if len(battle_log) < record_battles:
            battle_log.append((top_first, top_second))
        table.extend((top_first, top_second))
        while ranks[top_first] == ranks[top_second]:
            wars += 1
            need = face_down + 1
            short = [seat for seat, pile in ((0, first), (1, second)) if len(pile) < need]
            if short:
                if len(short) == 2:
                    if len(first) > len(second):
                        return outcome(0, "cannot-war")
                    if len(second) > len(first):
                        return outcome(1, "cannot-war")
                    return outcome(None, "cannot-war")
                return outcome(1 if short[0] == 0 else 0, "cannot-war")
            for _ in range(face_down):
                table.append(first.pop(0))
                table.append(second.pop(0))
            top_first = first.pop(0)
            top_second = second.pop(0)
            table.extend((top_first, top_second))
            flips += 1

        collector = first if ranks[top_first] > ranks[top_second] else second
        collector.extend(table)
        table.clear()


def deal_piles(deck: DeckSpec, rng: np.random.Generator) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Deal a shuffled deck alternately to two seats, as the hooks path does.

    The slots are exactly the engine's: one uniform Fisher-Yates shuffle of the
    deck's instances, then alternating single cards taken from the top of the
    shoe (the core's stack top is its last element), so a deal id played through
    the engine and simulated here start from the same two piles, each with the
    next card to play first.
    """
    cards = [int(instance) for instance in deck.instances()]
    shuffled = list(fisher_yates(cards, rng))
    return tuple(reversed(shuffled[1::2])), tuple(reversed(shuffled[0::2]))
