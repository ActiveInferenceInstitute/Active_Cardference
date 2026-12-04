"""Seat-relative play codecs for Kuhn, Leduc, Blackjack, and Baccarat."""

from functools import lru_cache

from gnn_cards.aif.decision_models import ControlProfile, DecisionProfile
from gnn_cards.api import Action, Observation
from gnn_cards.eval.blackjack_exact import BUST_TOTAL, dealer_distribution, hand_total
from gnn_cards.games.baccarat import rules as baccarat
from gnn_cards.games.blackjack import rules as blackjack


def _kuhn_signal(obs: Observation) -> int:
    return int(obs.private["card_index"])


def _kuhn_control(obs: Observation, action: Action) -> tuple[str, int]:
    rank = _kuhn_signal(obs)
    return str(action), {"pass": 1, "bet": rank, "call": rank, "fold": 2 - rank}[str(action)]


def _leduc_signal(obs: Observation) -> int:
    rank = int(obs.private["card_index"])
    if obs.private["pairs_board"]:
        return 2
    # A public unpaired board adds a rank the opponent could have matched.
    return max(0, rank - int(bool(obs.visible["board_index"])))


def _leduc_control(obs: Observation, action: Action) -> tuple[str, int]:
    strength = _leduc_signal(obs)
    name = str(action)
    evidence = 2 - strength if name == "fold" else 1 if name == "check" else strength
    return name, evidence


_RANK_VALUES = {
    **{str(rank): rank for rank in range(2, 10)},
    "T": 10, "10": 10, "J": 10, "Q": 10, "K": 10, "A": 11,
}
_DRAW_COUNTS = ((2, 1), (3, 1), (4, 1), (5, 1), (6, 1),
                (7, 1), (8, 1), (9, 1), (10, 4), (11, 1))


@lru_cache(maxsize=10)
def _dealer(upcard: int) -> tuple[tuple[int, float], ...]:
    distribution = dict(dealer_distribution(upcard - 2 if upcard < 11 else 12,
                                            {"infinite": True}))
    # The engine has completed a no-natural peek before a player decision.
    natural = {10: 1 / 13, 11: 4 / 13}.get(upcard, 0)
    distribution[21] -= natural
    return tuple((total, probability / (1 - natural))
                 for total, probability in distribution.items())


def _stand(cards: tuple[int, ...], dealer: tuple[tuple[int, float], ...]) -> float:
    total, _ = hand_total(cards)
    if total > 21:
        return -1.0
    return sum(probability * (1 if finish == BUST_TOTAL or total > finish else
                              -1 if total < finish else 0)
               for finish, probability in dealer)


def _draw_then_stand(cards: tuple[int, ...], dealer: tuple[tuple[int, float], ...]) -> float:
    return sum(count * _stand((*cards, value), dealer) for value, count in _DRAW_COUNTS) / 13


@lru_cache(maxsize=512)
def _blackjack_values(cards: tuple[int, ...], upcard: int) -> dict[str, float]:
    dealer = _dealer(upcard)
    hit = _draw_then_stand(cards, dealer)
    split = sum(count * _split_branch(cards[0], value, dealer)
                for value, count in _DRAW_COUNTS) / 13
    return {
        blackjack.STAND: _stand(cards, dealer), blackjack.HIT: hit,
        blackjack.DOUBLE: 2 * hit, blackjack.SPLIT: 2 * split, blackjack.SURRENDER: -.5,
    }


def _split_branch(
    first: int, second: int, dealer: tuple[tuple[int, float], ...]
) -> float:
    cards = (first, second)
    stand = _stand(cards, dealer)
    return stand if first == 11 else max(stand, _draw_then_stand(cards, dealer))


def _blackjack_values_for(obs: Observation) -> dict[str, float]:
    values = tuple(_RANK_VALUES[card["rank"]] for card in obs.visible["hand"])
    return _blackjack_values(values, int(obs.visible["dealer_upcard"]))


def _blackjack_signal(obs: Observation) -> int:
    value = _blackjack_values_for(obs)[blackjack.STAND]
    return 0 if value < -.25 else 2 if value > .25 else 1


def _blackjack_control(obs: Observation, action: Action) -> tuple[str, int]:
    name = str(action)
    estimates = _blackjack_values_for(obs)
    best = max(estimates[option] for option in obs.visible["options"])
    shortfall = best - estimates[name]
    return name, 2 if shortfall < .02 else 1 if shortfall < .20 else 0


def _baccarat_signal(obs: Observation) -> int:
    # Neither seat observes a shoe card before placing its wager.
    return 1


def _baccarat_control(obs: Observation, action: Action) -> tuple[str, int]:
    return str(action), int(action != baccarat.TIE)


SEAT_PLAY_PROFILES: dict[str, DecisionProfile] = {
    "kuhn": DecisionProfile(
        game="kuhn", deck="kuhn3", signal_name="Own-rank signal",
        signal_labels=("Jack", "Queen", "King"),
        forecast_labels=("Loses chips", "Small or no change", "Gains chips"),
        controls=(ControlProfile("pass", .1), ControlProfile("bet", 0),
                  ControlProfile("fold", -.2), ControlProfile("call", 0)),
        encode_context=_kuhn_signal, encode_action=_kuhn_control,
        annotation="The signal is the acting seat's private rank. A prospective chip outlook "
                   "uses ordinal effects for check, bet, fold, and call in either seat.",
    ),
    "leduc": DecisionProfile(
        game="leduc", deck="leduc6", signal_name="Private rank and public pair signal",
        signal_labels=("Weak", "Intermediate", "Strong"),
        forecast_labels=("Loses chips", "Small or no change", "Gains chips"),
        controls=(ControlProfile("check", .1), ControlProfile("bet", 0),
                  ControlProfile("fold", -.2), ControlProfile("call", 0),
                  ControlProfile("raise", -.08)),
        encode_context=_leduc_signal, encode_action=_leduc_control,
        annotation="The acting seat sees its private rank and can detect a pair on the board. "
                   "Either seat can score every engine betting action.",
    ),
    "blackjack": DecisionProfile(
        game="blackjack", deck="repeat(french52,6)", signal_name="Stand return signal",
        signal_labels=("Adverse", "Close", "Favorable"),
        forecast_labels=("Loses stake", "Push or small return", "Gains stake"),
        controls=tuple(ControlProfile(name, 0) for name in blackjack.ACTION_ORDER),
        encode_context=_blackjack_signal, encode_action=_blackjack_control,
        annotation="Evidence tiers compare local returns for hit, stand, double, split, and "
                   "surrender under an infinite S17 approximation conditioned on no dealer "
                   "natural after a peek. Hits use a draw-then-stand horizon, and split "
                   "branches allow one follow-up hit. They do not enumerate the actual shoe.",
    ),
    "baccarat": DecisionProfile(
        game="baccarat", deck="repeat(french52,8)", signal_name="Pre-coup information",
        signal_labels=("Adverse cue", "No cue before bet", "Favorable cue"),
        forecast_labels=("Loss", "Push", "Win"),
        controls=(ControlProfile("banker", .06, 0), ControlProfile("player", .04, 0),
                  ControlProfile("tie", -.2, 0)),
        encode_context=_baccarat_signal, encode_action=_baccarat_control,
        annotation="The wager is placed without a shoe observation. Ordinal wager outlooks "
                   "favor Banker and Player over Tie, following the exact house-edge ordering. "
                   "The separate Baccarat research document models actual coup probabilities.",
    ),
}
