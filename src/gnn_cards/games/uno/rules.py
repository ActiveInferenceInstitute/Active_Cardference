"""Pure matching and turn rules for the single-round UNO variant."""

from collections.abc import Mapping

MIN_PLAYERS = 2
MAX_PLAYERS = 4
DEFAULT_PLAYERS = 2
OPENING_HAND = 7
DEFAULT_TURN_LIMIT = 400
WILD_VALUES = frozenset({"wild", "wild4"})
DRAW_PENALTIES = {"draw2": 2, "wild4": 4}


def validate_players(players: int) -> None:
    """Reject counts outside the executable table sizes."""
    if type(players) is not int or not MIN_PLAYERS <= players <= MAX_PLAYERS:
        raise ValueError("UNO requires two to four players")


def matches(
    card: Mapping[str, str], *, top_value: str, active_color: str, has_active_color: bool
) -> bool:
    """Apply color and value matching with the restricted Wild Draw Four."""
    value = card["value"]
    if value == "wild4":
        return not has_active_color
    return value == "wild" or card["color"] == active_color or value == top_value


def turn_after_play(seat: int, players: int, direction: int, value: str) -> tuple[int, int, int]:
    """Return (next seat, new direction, penalty target) for a played card."""
    if value == "reverse":
        direction *= -1
    neighbor = (seat + direction) % players
    skip = value in DRAW_PENALTIES or value == "skip" or (value == "reverse" and players == 2)
    next_seat = (neighbor + direction) % players if skip else neighbor
    return next_seat, direction, neighbor
