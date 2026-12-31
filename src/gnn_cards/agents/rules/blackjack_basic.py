"""Blackjack basic-strategy expert agent (handoff §8.2, expert rule family).

The table encodes the canonical multi-deck basic strategy for the rule set
declared below. It is a *rule agent*: it carries game knowledge in the agent
layer by design, and the table is exposed as data so tests and receipts can cite
specific cells.

Declared rule set
-----------------
* six decks, dealer stands on all 17s (S17);
* double after split allowed (DAS);
* late surrender allowed (LS);
* blackjack pays 3:2;
* dealer peeks for blackjack on an ace or ten upcard.

Cells use the conventional codes ``H`` hit, ``S`` stand, ``D`` double (falling
back to hit when doubling is illegal), ``P`` split, ``R`` surrender (falling
back per the rules below).

Late surrender
--------------
The ``R`` cells are the late-surrender set *for the declared rule set*, checked
by Monte Carlo rather than copied: hard 15 against a ten, and hard 16 against 9,
10, and ace. Under late surrender a surrendered hand still loses to a
dealer blackjack, so the baseline to beat is
``-(0.5 + 0.5 * P(dealer blackjack | upcard))`` and not ``-0.5``. Standing minus
that baseline, from 40,000 simulated hands per cell (seed 20261102, six decks,
S17, the player standing, the player's two cards and the upcard removed from the
shoe):

============  ==========  =========
hand          upcard      gap
============  ==========  =========
hard 15       ten         -0.033
hard 15       ace         -0.112
hard 16       9           -0.040
hard 16       ten         -0.046
hard 16       ace         -0.114
hard 17       ace         +0.018
============  ==========  =========

Every negative gap is at least eight Monte Carlo standard errors, so surrender
beats standing in those cells. Hard 17 against an ace is the opposite case:
standing is better by 0.018 (about five standard errors), so it stays out of the
set.

Beating standing is necessary, not sufficient: the alternative in these cells is
hitting. Hard 15 against an ace is out of the set for that reason. Under S17
hitting it beats surrender, measured on paired shoes through the rule core's
``play_out`` with the chart playing every later decision (seed 20261102; a dealer
natural ends the round at the peek in both arms):

============  ==========  ===============  ===============
hand          upcard      hit - surrender  paired trials
============  ==========  ===============  ===============
10,5          ace         +0.0088          200,000
9,6           ace         +0.0131          200,000
8,7           ace         +0.0200          200,000
10,5          ten         -0.0042          100,000
10,6          ace         -0.0066          100,000
============  ==========  ===============  ===============

The three hard 15s against an ace are positive by 5.7, 8.4 and 12.8 standard
errors, so the cell hits. Hard 15 against a ten is within two standard errors of
a tie at this sample and keeps the canonical surrender; hard 16 against an ace
surrenders by three. Re-derive both tables with
``uv run pytest tests/agents/test_blackjack_chart.py -m slow -s``.

Marginal soft-double cells differ by a few tenths of a percent between published
charts; the table states its cells explicitly so a reader can compare them rather
than inferring them.

Pairs
-----
The 4,4 row is measured cell by cell rather than copied, because a pair row is
where a chart sits one column off its rule set if it is off at all. Canonical
six-deck S17 DAS plays 4,4 as three cells: hit against a 4, split against 5 and
6. From the rule core's own ``play_out``, both arms on the same shoe, the chart
playing every decision after the forced one (seed 20261102; 100,000 paired trials
against a 4 and a 6, 300,000 against a 5):

============  ==========  =========
hand          upcard      split - hit
============  ==========  =========
4,4           4           -0.0318
4,4           5           +0.0249
4,4           6           +0.0456
============  ==========  =========

Splitting against a 4 is the wrong side of the decision by 0.032 of a unit of
EV and hitting against a 6 is the wrong side by 0.046, so the row reads
``HHHPPHHHHH``. Re-derive the table with
``uv run pytest tests/agents/test_blackjack_chart.py -m slow -s``.

Observation contract
--------------------
The engine or benchmark fixture must expose, in ``obs.private`` or
``obs.visible``:

* ``player_total``: int, the player's current total;
* ``soft``: bool, whether the hand is soft (an ace counted as 11);
* ``dealer_upcard``: int 2..11 or a rank string (``"2"``..``"9"``, ``"T"``,
  ``"J"``, ``"Q"``, ``"K"``, ``"A"``);
* ``pair_rank``: optional int 2..11 when the hand is a pair. It is the only
  way the agent learns about a pair: without it the hand is played as a plain
  total, so the agent never splits a hand it cannot prove is a pair.

Legal actions are expected to be strings or aliases such as ``"hit"``, ``"stand"``,
``"double"``, ``"split"``, ``"surrender"``. The agent maps its preferred code to
the first legal action whose canonical name matches, and otherwise returns the
first legal action.
"""

from __future__ import annotations

from dataclasses import dataclass

from gnn_cards.api import (
    Action,
    ComputeBudget,
    GameInfo,
    LegalActions,
    Observation,
    PublicOrPrivateEvent,
)

__all__ = [
    "BlackjackBasicStrategyAgent",
    "BlackjackView",
    "basic_strategy_action",
    "read_blackjack_view",
]

_DEALERS = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_ACTION_ALIASES: dict[str, str] = {
    "hit": "hit",
    "h": "hit",
    "stand": "stand",
    "s": "stand",
    "double": "double",
    "d": "double",
    "double_or_stand": "double",
    "ds": "double",
    "split": "split",
    "p": "split",
    "surrender": "surrender",
    "r": "surrender",
}
_RANK_VALUES: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "t": 10,
    "j": 10,
    "q": 10,
    "k": 10,
    "a": 11,
}

# Hard totals 5..21, one ten-character row per total over dealers 2..A.
_HARD_ROWS: dict[int, str] = {
    5: "HHHHHHHHHH",
    6: "HHHHHHHHHH",
    7: "HHHHHHHHHH",
    8: "HHHHHHHHHH",
    9: "HDDDDHHHHH",
    10: "DDDDDDDDHH",
    11: "DDDDDDDDDH",
    12: "HHSSSHHHHH",
    13: "SSSSSHHHHH",
    14: "SSSSSHHHHH",
    15: "SSSSSHHHRH",
    16: "SSSSSHHRRR",
    17: "SSSSSSSSSS",
    18: "SSSSSSSSSS",
    19: "SSSSSSSSSS",
    20: "SSSSSSSSSS",
    21: "SSSSSSSSSS",
}

# Soft totals 13..20 (A,2 .. A,9), one row per total over dealers 2..A.
_SOFT_ROWS: dict[int, str] = {
    13: "HHDDDHHHHH",
    14: "HHDDDHHHHH",
    15: "HHDDDHHHHH",
    16: "HHDDDHHHHH",
    17: "HDDDDHHHHH",
    18: "SDDDDSSHHH",
    19: "SSSSSSSSSS",
    20: "SSSSSSSSSS",
}

# Pairs keyed by rank 2..10 and 11 for aces, one row per rank over dealers 2..A.
_PAIR_ROWS: dict[int, str] = {
    2: "PPPPPPHHHH",
    3: "PPPPPPHHHH",
    4: "HHHPPHHHHH",
    5: "DDDDDDDDHH",
    6: "PPPPPHHHHH",
    7: "PPPPPPHHHH",
    8: "PPPPPPPPPP",
    9: "PPPPPSPPSS",
    10: "SSSSSSSSSS",
    11: "PPPPPPPPPP",
}

_SURRENDER_CELLS: frozenset[tuple[int, int]] = frozenset(
    {
        (15, 10),
        (16, 9),
        (16, 10),
        (16, 11),
    }
)


def _normalize_dealer(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("dealer_upcard must be a rank or 2..11, not a bool")
    if isinstance(value, int):
        dealer = value
    elif isinstance(value, str):
        token = value.strip().lower()
        if token not in _RANK_VALUES:
            raise ValueError(f"unrecognised dealer upcard rank: {value!r}")
        dealer = _RANK_VALUES[token]
    else:
        raise ValueError(f"dealer_upcard must be int or rank string, got {type(value).__name__}")
    if not 2 <= dealer <= 11:
        raise ValueError(f"dealer_upcard must be 2..11, got {dealer}")
    return dealer


def canonical_action(action: Action) -> str | None:
    """Map an action name or alias to a canonical code, or ``None``."""
    if not isinstance(action, str):
        return None
    token = action.strip().lower().replace("-", "_").replace(" ", "_")
    return _ACTION_ALIASES.get(token)


@dataclass(frozen=True, slots=True)
class BlackjackView:
    """The blackjack information needed to select a basic-strategy action."""

    player_total: int
    soft: bool
    dealer_upcard: int
    pair_rank: int | None = None

    def __post_init__(self) -> None:
        if not 4 <= self.player_total <= 21:
            raise ValueError("player_total must be 4..21")
        if not 2 <= self.dealer_upcard <= 11:
            raise ValueError("dealer_upcard must be 2..11")
        if self.pair_rank is not None and not 2 <= self.pair_rank <= 11:
            raise ValueError("pair_rank must be 2..11")


_CELL_CODES: dict[str, str] = {
    "H": "hit",
    "S": "stand",
    "D": "double",
    "P": "split",
    "R": "surrender",
}


def _lookup(mapping: dict[int, str], key: int, dealer: int) -> str:
    row = mapping[key]
    letter = row[_DEALERS.index(dealer)]
    return _CELL_CODES[letter]


def basic_strategy_action(
    total: int,
    soft: bool,
    dealer: int,
    pair_rank: int | None = None,
) -> str:
    """Return the canonical basic-strategy code for a hand.

    The returned code is one of ``hit``, ``stand``, ``double``, ``split``,
    ``surrender``. Fallbacks for unavailable actions are applied by the caller
    through the legal action set; this function only reports the table cell.

    A pair row is consulted only when ``pair_rank`` is supplied. Without it an
    even total is treated as an ordinary total, so the agent never splits a hand
    it cannot prove is a pair.
    """
    dealer = _normalize_dealer(dealer)
    if not 4 <= total <= 21:
        raise ValueError("total must be 4..21")
    if pair_rank is not None:
        return _lookup(_PAIR_ROWS, pair_rank, dealer)
    if soft:
        soft_total = max(13, total)
        if soft_total in _SOFT_ROWS:
            return _lookup(_SOFT_ROWS, soft_total, dealer)
        return "stand"
    # The surrender cells are hard totals only.  Testing them before the soft
    # branch made soft 15 (A,4) surrender against 10 and ace, and soft 16 (A,5)
    # surrender against 9, 10 and ace, where the soft table says to hit.
    if (total, dealer) in _SURRENDER_CELLS:
        return "surrender"
    hard_total = max(5, total)
    return _lookup(_HARD_ROWS, hard_total, dealer)


def read_blackjack_view(obs: Observation) -> BlackjackView:
    """Read a :class:`BlackjackView` from the documented observation keys."""
    sources = (obs.private, obs.visible)

    def first(key: str) -> object | None:
        for source in sources:
            if key in source:
                value: object = source[key]
                return value
        return None

    raw_total = first("player_total")
    raw_soft = first("soft")
    raw_dealer = first("dealer_upcard")
    raw_pair = first("pair_rank")
    missing = [
        key
        for key, value in (
            ("player_total", raw_total),
            ("soft", raw_soft),
            ("dealer_upcard", raw_dealer),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            "blackjack observation is missing keys: "
            + ", ".join(missing)
            + "; document the observation contract on the game hook"
        )
    if isinstance(raw_total, bool) or not isinstance(raw_total, int):
        raise ValueError("player_total must be an int")
    if not isinstance(raw_soft, bool):
        raise ValueError("soft must be a bool")
    pair_rank: int | None = None
    if raw_pair is not None:
        if isinstance(raw_pair, bool) or not isinstance(raw_pair, int):
            raise ValueError("pair_rank must be an int when present")
        pair_rank = raw_pair
    return BlackjackView(
        player_total=raw_total,
        soft=raw_soft,
        dealer_upcard=_normalize_dealer(raw_dealer),
        pair_rank=pair_rank,
    )


class BlackjackBasicStrategyAgent:
    """Play the declared basic-strategy chart for six-deck S17 DAS LS."""

    compute_budget = ComputeBudget(wall_ms=1.0, notes="table lookup; six-deck S17 DAS LS")

    def __init__(self, name: str | None = None) -> None:
        self.name = name or "blackjack-basic"

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        """Store nothing; the chart is deterministic."""
        _ = (seat, game_info, rng)

    def _preferred_code(self, view: BlackjackView) -> str:
        """Return the chart's preferred canonical action for ``view``."""
        return basic_strategy_action(
            view.player_total, view.soft, view.dealer_upcard, view.pair_rank
        )

    def act(self, obs: Observation, legal: LegalActions) -> Action:
        """Return the legal action matching the chart's preferred code."""
        view = read_blackjack_view(obs)
        return self._select_action(self._preferred_code(view), legal)

    @staticmethod
    def _select_action(preferred: str, legal: LegalActions) -> Action:
        actions = legal.enabled_actions()
        legal_by_code: dict[str, Action] = {}
        for action in actions:
            code = canonical_action(action)
            if code is not None and code not in legal_by_code:
                legal_by_code[code] = action
        fallbacks = {
            "double": ("double", "hit", "stand"),
            "split": ("split", "hit", "stand"),
            "surrender": ("surrender", "hit", "stand"),
            "hit": ("hit", "stand"),
            "stand": ("stand", "hit"),
        }
        for code in fallbacks[preferred]:
            if code in legal_by_code:
                return legal_by_code[code]
        return actions[0]

    def observe(self, event: PublicOrPrivateEvent) -> None:
        """The basic-strategy agent does not track cards."""
        _ = event

    def end_episode(self, payoff: float) -> None:
        """The basic-strategy agent does not learn."""
        _ = payoff
