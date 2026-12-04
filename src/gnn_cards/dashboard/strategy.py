"""A small visible-card heuristic for the local poker table."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import combinations

import numpy as np
import numpy.typing as npt

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, LegalActions, ObsBatch, Observation
from gnn_cards.eval.card_ids import RANK_INDEX, french52_id, french52_rank_index
from gnn_cards.eval.evaluators import HAND_CLASS_RANK, evaluate_five


def _type_ids(cards: Sequence[dict[str, str]]) -> tuple[int, ...]:
    return tuple(french52_id(card["rank"], card["suit"]) for card in cards)


def _discard(hand: tuple[int, ...], strength: int) -> int:
    if strength >= HAND_CLASS_RANK["straight"]:
        return 0
    ranks = tuple(map(french52_rank_index, hand))
    counts = Counter(ranks)
    highest = max(ranks)
    return sum(
        1 << index
        for index, rank in enumerate(ranks)
        if counts[rank] == 1 and (len(counts) < len(ranks) or rank != highest)
    )


class PokerHeuristic(FirstLegalAgent):
    """Keep repeated ranks in Draw and bet based on current visible cards."""

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        enabled = legal.enabled_actions()
        hand = _type_ids(obs.private["hand"])
        board = _type_ids(obs.visible.get("board", ()))
        available = hand + board
        if len(available) < 5:
            ranks = tuple(map(french52_rank_index, hand))
            strong = ranks[0] == ranks[1] or min(ranks) >= RANK_INDEX["Q"]
        else:
            strength = max(evaluate_five(cards) for cards in combinations(available, 5))
            if obs.visible.get("phase") == "draw":
                mask = _discard(hand, strength)
                return mask if mask in enabled else enabled[0]
            strong = strength >= HAND_CLASS_RANK["two_pair"]

        preferences = ("raise", "bet", "check", "call") if strong else ("check", "call", "fold")
        return next((action for action in preferences if action in enabled), enabled[0])

    def batch_act(
        self, obs: ObsBatch, legal_mask: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.int64]:
        raise NotImplementedError("the table heuristic is a scalar agent")
