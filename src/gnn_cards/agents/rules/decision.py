"""Seat-projected features and explicit scoring rules for the strategy zoo."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import cast

import numpy as np
import numpy.typing as npt

from gnn_cards.agents.rules.blackjack_basic import BlackjackBasicStrategyAgent
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import Action, ComputeBudget, GameInfo, LegalActions, Observation
from gnn_cards.eval.card_ids import (
    RANK_INDEX,
    french52_id,
    french52_rank_index,
    french52_rank_suit,
)
from gnn_cards.eval.evaluators import N_HAND_CLASSES, evaluate_five


@dataclass(frozen=True, slots=True)
class ActionFeatures:
    """Semantic action family, bounded rule score, and four game-local features."""

    kind: str
    score: float
    context: tuple[float, float, float, float]


def _type_ids(cards: Sequence[dict[str, str]]) -> tuple[int, ...]:
    return tuple(french52_id(card["rank"], card["suit"]) for card in cards)


def _poker(game: str, obs: Observation, actions: Sequence[Action]) -> list[ActionFeatures]:
    to_call = float(obs.visible.get("to_call", 0))
    if game in {"kuhn", "leduc"}:
        strength = float(obs.private["card_index"]) / 2
        if game == "kuhn":
            facing = bool(obs.visible["history"] and obs.visible["history"][-1] == "bet")
            scores = {
                "bet": strength - 0.55,
                "pass": 0.0,
                "call": 2 * strength - 1,
                "fold": 0.0,
            }
            return [ActionFeatures(str(a), scores[str(a)], (strength, float(facing), 0, 0))
                    for a in actions]
        strength = 1.0 if obs.private.get("pairs_board") else strength * 0.7
        street = float(obs.visible.get("round", 0)) / 2
    else:
        hand = _type_ids(obs.private["hand"])
        board = _type_ids(obs.visible.get("board", ()))
        ranks = tuple(map(french52_rank_index, hand))
        counts = Counter(ranks)
        available = hand + board
        if len(available) < 5:
            strength = 0.64 if ranks[0] == ranks[1] else (sum(ranks) / 24) * 0.59
        else:
            category = max(evaluate_five(cards) for cards in combinations(available, 5))
            strength = category / (N_HAND_CLASSES - 1)
        street = len(board) / 5
        if obs.visible.get("phase") == "draw":
            desired = 0 if strength >= 0.5 else sum(
                1 << i for i, rank in enumerate(ranks)
                if counts[rank] == 1 and (len(counts) < len(ranks) or rank != max(ranks))
            )
            return [
                ActionFeatures(
                    "exchange",
                    1.0 - ((int(action) ^ desired).bit_count() / 3),
                    (strength, int(action).bit_count() / 5, desired.bit_count() / 5, 0),
                )
                for action in actions
            ]
    pressure = min(1.0, to_call / 4)
    scores = {
        "raise": 1.65 * strength - 0.70,
        "bet": 1.55 * strength - 0.65,
        "call": strength - 0.22 - pressure * 0.10,
        "check": 0.12,
        "fold": 0.0,
    }
    return [ActionFeatures(str(a), scores[str(a)], (strength, pressure, street, 0))
            for a in actions]


def _casino(game: str, obs: Observation, actions: Sequence[Action]) -> list[ActionFeatures]:
    if game == "baccarat":
        # The ordering agrees with the shipped Punto Banco validation record.
        scores = {"banker": 0.45, "player": 0.35, "tie": -0.40}
        return [ActionFeatures(str(a), scores[str(a)], (0, 0, 0, 0)) for a in actions]
    preferred = BlackjackBasicStrategyAgent().act(obs, LegalActions(tuple(actions)))
    ctx = (
        float(obs.private["player_total"]) / 21,
        float(obs.private["dealer_upcard"]) / 11,
        float(obs.private["soft"]),
        float(obs.private.get("pair_rank", 0)) / 11,
    )
    return [ActionFeatures(str(a), 0.8 if a == preferred else -0.35, ctx) for a in actions]


def _hearts(obs: Observation, actions: Sequence[Action]) -> list[ActionFeatures]:
    trick = obs.visible["trick"]
    ranks = [RANK_INDEX[card["rank"]] for card in trick if card["suit"] == trick[0]["suit"]]
    cutoff = max(ranks, default=-1)
    has_points = any(
        card["suit"] == "h" or (card["rank"], card["suit"]) == ("Q", "s") for card in trick
    )
    passing = obs.visible["phase"] == "pass"
    result = []
    for action in actions:
        # The Hearts declaration uses one rank-major French52 deck.
        rank, suit = french52_rank_suit(int(action))
        high = RANK_INDEX[rank] / 12
        penalty = float(suit == "h" or (rank, suit) == ("Q", "s"))
        follows = bool(trick and suit == trick[0]["suit"])
        beats = follows and RANK_INDEX[rank] > cutoff
        if passing:
            score = high * 0.8 + (0.26 if suit == "s" and rank in {"Q", "K", "A"} else 0)
        elif not trick:
            score = 0.7 - high - 0.4 * penalty
        elif not follows:
            score = 0.45 * high + 0.55 * penalty + 0.30 * float((rank, suit) == ("Q", "s"))
        elif not beats:
            score = 0.72 + 0.25 * high
        else:
            score = (0.16 * high if not has_points else -0.45 * high) - 0.12 * penalty
        result.append(ActionFeatures(
            "pass" if passing else "play", score,
            (high, penalty, float(beats), len(trick) / 3),
        ))
    return result


def _hanabi(obs: Observation, actions: Sequence[Action]) -> list[ActionFeatures]:
    fireworks = obs.visible["fireworks"]
    partners = obs.visible["partner_hands"]
    remaining = Counter({
        (color, rank): copies - int(rank <= top)
        for color, top in fireworks.items()
        for rank, copies in enumerate((3, 2, 2, 2, 1), start=1)
    })
    for cards in [obs.visible["discard"], *partners.values()]:
        for card in cards:
            remaining[card["color"], int(card["rank"])] -= 1
    clues = obs.private["clues"]
    hints = float(obs.visible["hints"]) / 8
    lives = float(obs.visible["lives"]) / 3
    result = []
    for action in actions:
        kind, slot, *clue = str(action).split(":")
        if kind == "hint":
            attribute, value = clue
            matching = [card for card in partners[int(slot)] if str(card[attribute]) == value]
            playable = sum(int(card["rank"]) == fireworks[card["color"]] + 1 for card in matching)
            probability = playable / len(matching)
            # A clue helps when it directs attention to a playable card.
            score = (0.11 + 0.50 * probability) if playable else -0.12
            result.append(ActionFeatures(kind, score, (probability, 0, hints, lives)))
            continue
        possibilities = [(color, int(rank)) for color in clues[int(slot)]["colors"]
                         for rank in clues[int(slot)]["ranks"]]
        weights = [max(0, remaining[face]) for face in possibilities]
        weighted = tuple(zip(possibilities, weights, strict=True))
        total = sum(weights)
        ready = sum(weight for (color, rank), weight in weighted
                    if rank == fireworks[color] + 1) / total if total else 0.0
        obsolete = sum(weight for (color, rank), weight in weighted
                       if rank <= fireworks[color]) / total if total else 0.0
        score = (1.8 * ready - (1.2 - 0.3 * lives) if kind == "play" else
                 0.1 + 0.5 * obsolete - 0.23 * ready - 0.1 * hints)
        result.append(ActionFeatures(kind, score, (ready, obsolete, hints, lives)))
    return result


def _klondike(obs: Observation, actions: Sequence[Action]) -> list[ActionFeatures]:
    tableau = obs.visible["tableau"]
    foundations = obs.visible["foundations"]
    progress = obs.visible["foundation_count"] / 52
    result = []
    for action in actions:
        kind, *move = str(action).split(":")
        if not move:
            score = 0.15 if kind == "draw" else 0.12
            result.append(ActionFeatures(kind, score, (0, 0, progress, 0)))
            continue
        source, count, target = move
        amount = int(count)
        column = tableau[int(source.split("_")[1]) - 1] if source.startswith("tableau") else None
        exposes = bool(column and column["face_down_count"] and amount == len(column["face_up"]))
        empty_target = target.startswith("tableau") and not (
            tableau[int(target.split("_")[1]) - 1]["face_up"]
        )
        if target.startswith("foundation"):
            suit = target.split("_")[1]
            rank = foundations[suit]["count"] + 1
            opposite = "cs" if suit in "dh" else "dh"
            safe = rank <= 2 or all(foundations[s]["count"] >= rank - 1 for s in opposite)
            score = (0.86 if safe else 0.43) + 0.14 * exposes
            kind = "build"
        elif source.startswith("foundation"):
            score = -0.65
            kind = "return"
        else:
            score = 0.76 if exposes else (0.53 if source == "waste" else -0.02)
            if column and empty_target and amount == len(column["face_up"]) and not exposes:
                score -= 0.20
        result.append(ActionFeatures(kind, score, (float(exposes), amount / 13, progress,
                                                    float(empty_target))))
    return result


def _uno(obs: Observation, actions: Sequence[Action]) -> list[ActionFeatures]:
    hand = obs.private["hand"]
    colors = Counter(card["color"] for card in hand)
    counts = obs.visible["hand_counts"]
    next_seat = (obs.player + obs.visible["direction"]) % len(counts)
    threat = 1.0 / counts[next_seat]
    result = []
    for action in actions:
        kind, *move = str(action).split(":")
        if not move:
            result.append(ActionFeatures(kind, -0.50, (0, threat, len(hand) / 24, 0)))
            continue
        slot, *declared_color = move
        face = hand[int(slot)]
        value = face["value"]
        color = declared_color[0] if declared_color else face["color"]
        color_supply = (colors[color] - int(not declared_color)) / max(1, len(hand) - 1)
        score = 0.40 + 0.28 * color_supply
        if value in {"draw2", "wild4", "skip", "reverse"}:
            score += 0.30 * threat + 0.07
            kind = "attack"
        if declared_color:
            score -= 0.28 * (1 - threat)
            kind = "wild4" if value == "wild4" else "wild"
        result.append(ActionFeatures(kind, score, (color_supply, threat, len(hand) / 24,
                                                    float(bool(declared_color)))))
    return result


DECISION_GAMES = (
    "baccarat", "blackjack", "draw5", "hanabi", "hearts",
    "holdem", "klondike", "kuhn", "leduc", "uno",
)


def action_features(
    game: str, obs: Observation, actions: Sequence[Action]
) -> list[ActionFeatures]:
    """Derive deterministic candidate features from one seat's legal projection."""
    if game in {"kuhn", "leduc", "holdem", "draw5"}:
        return _poker(game, obs, actions)
    if game in {"blackjack", "baccarat"}:
        return _casino(game, obs, actions)
    handlers = {"hearts": _hearts, "hanabi": _hanabi, "klondike": _klondike, "uno": _uno}
    try:
        handler = handlers[game]
    except KeyError as exc:
        raise ValueError(f"{game} has no rule-informed decision strategy") from exc
    return handler(obs, actions)


def softmax(scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    weights = np.exp(scores - np.max(scores))
    return cast(npt.NDArray[np.float64], weights / weights.sum())


class RuleInformedAgent(FirstLegalAgent):
    """Choose the highest rule score, or sample from a temperature-scaled policy."""

    compute_budget = ComputeBudget(wall_ms=25, notes="seat-projected rule scoring")

    def __init__(self, *, temperature: float = 0.0) -> None:
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        super().__init__("rule-stochastic" if temperature else "rule-informed")
        self.temperature = temperature

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        if game_info.name not in DECISION_GAMES:
            raise ValueError(f"{game_info.name} has no rule-informed decision strategy")
        self.game = game_info.name
        self.rng = cast(np.random.Generator, rng)

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        actions = legal.enabled_actions()
        scores = np.array([item.score for item in action_features(self.game, obs, actions)])
        if not self.temperature:
            return actions[int(np.argmax(scores))]
        return actions[int(self.rng.choice(len(actions), p=softmax(scores / self.temperature)))]
