"""Information-set codecs for the six larger card-game play profiles."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import cache
from itertools import combinations
from typing import Any

from gnn_cards.aif.decision_models import ControlProfile, DecisionProfile
from gnn_cards.api import Action, Observation
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.eval.card_ids import french52_id, french52_rank_index
from gnn_cards.eval.evaluators import five_card_key


@cache
def _deck(recipe: str) -> DeckSpec:
    return load_deck(recipe)


def _french_cards(cards: Sequence[Mapping[str, Any]]) -> tuple[int, ...]:
    return tuple(french52_id(str(card["rank"]), str(card["suit"])) for card in cards)


def _poker_context(obs: Observation) -> int:
    hand = _french_cards(obs.private["hand"])
    board = _french_cards(obs.visible.get("board", ()))
    cards = hand + board
    if len(cards) < 5:
        ranks = tuple(french52_rank_index(card) for card in hand)
        if ranks[0] == ranks[1]:
            return 2
        return int(max(ranks) >= 9)
    best = max(five_card_key(candidate) for candidate in combinations(cards, 5))
    if len(board) == 5 and five_card_key(board) == best:
        return 1
    return min(best[0], 2)


def _poker_betting_action(obs: Observation, action: Action) -> tuple[str, int]:
    name = str(action)
    strength = _poker_context(obs)
    if name == "fold":
        return name, 2 - strength
    if name == "check":
        return name, int(strength != 2) + 1
    if name == "call":
        contributions = sum(obs.visible["contributions"])
        cost = obs.visible["to_call"]
        return name, max(strength - int(3 * cost > contributions), 0)
    return name, strength


def _draw_action(obs: Observation, action: Action) -> tuple[str, int]:
    if type(action) is not int:
        return _poker_betting_action(obs, action)
    hand = _french_cards(obs.private["hand"])
    category = five_card_key(hand)[0]
    if action == 0:
        return "exchange", 2 if category >= 4 else 0
    if category >= 4:
        return "exchange", 0
    ranks = tuple(french52_rank_index(card) for card in hand)
    repeated = Counter(ranks)
    if any(repeated[rank] > 1 and action & (1 << index) for index, rank in enumerate(ranks)):
        return "exchange", 0
    kept = [rank for index, rank in enumerate(ranks) if not action & (1 << index)]
    # A draw that keeps made pairs and releases several singleton ranks exposes
    # more paths to an improved hand. No replacement cards are inspected.
    cue = 2 if action.bit_count() >= 2 and (category or max(ranks) in kept) else 1
    return "exchange", cue


def _heart_rank(face: Mapping[str, Any]) -> int:
    return french52_rank_index(french52_id(str(face["rank"]), str(face["suit"])))


def _heart_penalty(face: Mapping[str, Any]) -> bool:
    suit = str(face["suit"])
    return suit == "h" or (suit == "s" and str(face["rank"]) == "Q")


def _hearts_context(obs: Observation) -> int:
    hand = obs.private["hand"]
    high = sum(_heart_rank(face) >= 9 for face in hand)
    points = obs.visible["points"]
    if high >= 4 or points[obs.player] > min(points) + 3:
        return 0
    return 2 if high <= 1 else 1


def _hearts_action(obs: Observation, action: Action) -> tuple[str, int]:
    if type(action) is not int:
        raise ValueError("Hearts controls require a projected legal card instance")
    face = _deck("french52").card_attributes(action)
    rank = _heart_rank(face)
    if obs.visible["phase"] == "pass":
        return "pass-card", 2 if _heart_penalty(face) or rank >= 10 else int(rank >= 7)
    trick = obs.visible["trick"]
    if not trick:
        return "lead", 2 if rank <= 3 else int(rank <= 8)
    suit = trick[0]["suit"]
    if face["suit"] != suit:
        return "discard", 2 if _heart_penalty(face) or rank >= 10 else 1
    can_win = rank > max(_heart_rank(item) for item in trick if item["suit"] == suit)
    exposed_penalty = _heart_penalty(face) or any(_heart_penalty(item) for item in trick)
    return "follow", 0 if can_win and exposed_penalty else 2 if not can_win else 1


def _hanabi_face(face: Mapping[str, Any]) -> tuple[str, int]:
    return str(face["color"]), int(face["rank"])


@cache
def _hanabi_composition() -> Counter[tuple[str, int]]:
    deck = _deck("hanabi50")
    return Counter(_hanabi_face(deck.card_attributes(int(card))) for card in deck.instances())


def _hanabi_remaining(obs: Observation) -> Counter[tuple[str, int]]:
    remainder = _hanabi_composition().copy()
    for hand in obs.visible["partner_hands"].values():
        remainder.subtract(_hanabi_face(face) for face in hand)
    remainder.subtract(_hanabi_face(face) for face in obs.visible["discard"])
    for color, top in obs.visible["fireworks"].items():
        remainder.subtract((color, rank) for rank in range(1, top + 1))
    return +remainder


def _slot_support(obs: Observation, slot: int) -> Counter[tuple[str, int]]:
    clues = obs.private["clues"][slot]
    colors = set(clues["colors"])
    ranks = {int(rank) for rank in clues["ranks"]}
    return Counter({
        (color, rank): count for (color, rank), count in _hanabi_remaining(obs).items()
        if color in colors and rank in ranks
    })


def _hanabi_context(obs: Observation) -> int:
    if obs.visible["lives"] <= 1 or obs.visible["hints"] == 0:
        return 0
    return 2 if obs.visible["hints"] >= 5 else 1


def _hanabi_action(obs: Observation, action: Action) -> tuple[str, int]:
    kind, slot, *clue = str(action).split(":")
    fireworks = obs.visible["fireworks"]
    if kind == "hint":
        attribute, value = clue
        hand = obs.visible["partner_hands"][int(slot)]
        matches = [face for face in hand if str(face[attribute]) == value]
        now_playable = any(int(face["rank"]) == fireworks[face["color"]] + 1 for face in matches)
        return "clue", 2 if now_playable else int(len(matches) > 1)
    support = _slot_support(obs, int(slot))
    total = sum(support.values())
    if total == 0:
        return kind, 1
    if kind == "play":
        certain = sum(
            count for (color, rank), count in support.items() if rank == fireworks[color] + 1
        )
        return kind, 2 if certain == total else int(3 * certain >= total)
    spare = sum(
        count for (color, rank), count in support.items() if rank <= fireworks[color] or count > 1
    )
    return kind, 2 if spare == total else int(2 * spare >= total)


def _klondike_context(obs: Observation) -> int:
    remaining = obs.visible["move_limit"] - obs.visible["moves"]
    stock_unavailable = obs.visible["stock_count"] == 0 and not obs.visible["redeals_remaining"]
    if remaining <= 30 or stock_unavailable:
        return 0
    return 2 if obs.visible["foundation_count"] >= 20 else 1


def _klondike_action(obs: Observation, action: Action) -> tuple[str, int]:
    parts = str(action).split(":")
    if len(parts) == 1:
        return ("draw-stock", 1) if action == "draw" else ("redeal", 1)
    _, source, count, target = parts
    if source.startswith("foundation_"):
        return "return-foundation", 0
    column = None
    if source.startswith("tableau_"):
        column = obs.visible["tableau"][int(source.rsplit("_", 1)[1]) - 1]
    empties_column = column is not None and len(column["face_up"]) == int(count)
    if target.startswith("foundation_"):
        return "build-foundation", 2 if empties_column or source == "waste" else 1
    if empties_column:
        return "move-tableau", 2
    return "move-tableau", int(source == "waste")


def _uno_context(obs: Observation) -> int:
    counts = obs.visible["hand_counts"]
    mine = counts[obs.player]
    smallest = min(count for seat, count in counts.items() if seat != obs.player)
    return 0 if smallest + 1 < mine else 2 if mine + 1 < smallest else 1


def _uno_action(obs: Observation, action: Action) -> tuple[str, int]:
    if action == "draw" or action == "pass":
        return str(action), 0
    _, slot_text, *chosen_color = str(action).split(":")
    hand = obs.private["hand"]
    slot = int(slot_text)
    face = hand[slot]
    value = face["value"]
    color = chosen_color[0] if chosen_color else face["color"]
    rest = Counter(card["color"] for i, card in enumerate(hand) if i != slot)
    if len(hand) == 1:
        return _UNO_TYPES.get(value, "number"), 2
    count = rest[color]
    cue = 2 if count > 0 and count == max(rest.values(), default=0) else int(count > 0)
    return _UNO_TYPES.get(value, "number"), cue


_UNO_TYPES = {
    "draw2": "draw-two",
    "wild": "wild",
    "wild4": "wild-four",
    "reverse": "reverse",
    "skip": "skip",
}
_POKER_CONTROLS = (
    ControlProfile("fold", -0.35, 0.2),
    ControlProfile("check", 0.05, 0.45),
    ControlProfile("call", 0.1, 0.8),
    ControlProfile("bet", 0.2, 1.1),
    ControlProfile("raise", 0.15, 1.2),
)

PROJECTED_PLAY_PROFILES = {
    "draw5": DecisionProfile(
        "draw5", "french52", "Projected hand class", ("high card", "pair", "two pair or better"),
        ("loses chips", "roughly breaks even", "gains chips"),
        (*_POKER_CONTROLS, ControlProfile("exchange", 0.1, 0.4)),
        _poker_context, _draw_action,
        "Uses only own cards and public betting amounts. Exchange masks are compared by retained "
        "rank groups and cards to replace. The chip forecast is a coarse, stated model rather "
        "than exact opponent-hand or draw enumeration.",
    ),
    "holdem": DecisionProfile(
        "holdem", "french52", "Projected hand class",
        ("weak holding", "intermediate holding", "strong holding"),
        ("loses chips", "roughly breaks even", "gains chips"),
        _POKER_CONTROLS, _poker_context, _poker_betting_action,
        "Uses own cards, the public board, and price to call. Preflop uses ranks and pairing. "
        "After the flop it uses the best visible five-card class. It does not estimate equity "
        "against a specific hidden hand.",
    ),
    "hearts": DecisionProfile(
        "hearts", "french52", "Penalty pressure", ("high pressure", "mixed", "low pressure"),
        ("takes penalty points", "little change", "avoids penalty points"),
        (
            ControlProfile("pass-card", 0.05),
            ControlProfile("lead", -0.1, 1.1),
            ControlProfile("follow", 0.0, 0.9),
            ControlProfile("discard", 0.3, 0.5),
        ),
        _hearts_context, _hearts_action,
        "Uses the current seat's cards, public scores, and current trick. The forecast represents "
        "pressure from penalty cards and winning the led suit. It does not assume opponents' "
        "holdings are observable or optimize for shooting the moon.",
    ),
    "hanabi": DecisionProfile(
        "hanabi", "hanabi50", "Cooperative resources", ("depleted", "available", "ample"),
        ("costs a resource", "maintains resources", "advances team progress"),
        (
            ControlProfile("clue", 0.05, 0.65),
            ControlProfile("play", 0.0, 1.2),
            ControlProfile("discard", -0.05, 0.45),
        ),
        _hanabi_context, _hanabi_action,
        "Own-card cues use clue-compatible remaining multiplicities after subtracting visible "
        "partners, discards, and fireworks. Clue candidates use visible partner cards. This "
        "single-slot approximation does not condition on joint hidden hands or partner intent.",
    ),
    "klondike": DecisionProfile(
        "klondike", "french52", "Tableau and stock outlook", ("constrained", "mixed", "advanced"),
        ("loses flexibility", "maintains flexibility", "builds progress"),
        (
            ControlProfile("draw-stock", -0.1, 0.5),
            ControlProfile("redeal", -0.15, 0.5),
            ControlProfile("build-foundation", 0.6, 0.5),
            ControlProfile("move-tableau", 0.15, 0.85),
            ControlProfile("return-foundation", -0.55, 0.85),
        ),
        _klondike_context, _klondike_action,
        "Uses exposed stacks, stock and redeal counts, and the move limit. Tableau cues favor "
        "uncovering cards and clearing columns. Stock order and covered faces are unknown.",
    ),
    "uno": DecisionProfile(
        "uno", "uno108", "Relative hand size", ("behind", "similar", "ahead"),
        ("loses momentum", "holds position", "approaches going out"),
        (
            ControlProfile("draw", -0.6, 0.35),
            ControlProfile("pass", -0.5, 0.35),
            ControlProfile("number", 0.2),
            ControlProfile("reverse", 0.05),
            ControlProfile("skip", 0.25),
            ControlProfile("draw-two", 0.3),
            ControlProfile("wild", 0.15),
            ControlProfile("wild-four", 0.25),
        ),
        _uno_context, _uno_action,
        "Uses own hand, hand counts, and legal discard options. Separate wild-color actions "
        "receive cues from the remaining colors in the acting hand. The model uses visible cards.",
    ),
}
