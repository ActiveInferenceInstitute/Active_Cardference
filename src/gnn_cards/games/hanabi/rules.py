"""Pure scoring and clue rules for base Hanabi."""

MAX_HINTS = 8
STARTING_LIVES = 3
MIN_PLAYERS = 2
MAX_PLAYERS = 5
DEFAULT_PLAYERS = 2


def hand_size(players: int) -> int:
    """Validate the seat count and return the opening hand size."""
    if type(players) is not int or not MIN_PLAYERS <= players <= MAX_PLAYERS:
        raise ValueError("Hanabi requires two to five players")
    return 5 if players <= 3 else 4


def updated_clue(mask: int, bit: int, *, matches: bool) -> int:
    """Mark both matching and nonmatching positions in a truthful clue."""
    return mask & (bit if matches else ~bit)
