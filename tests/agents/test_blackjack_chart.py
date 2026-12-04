"""Monte Carlo validation of the blackjack chart's surrender cells.

Marked ``slow``. The declared rule set is six decks, dealer stands on all 17s,
double after split, late surrender. Under *late* surrender a surrendered hand
still loses to a dealer blackjack, so the value to beat is

    EV(surrender) = -(0.5 + 0.5 * P(dealer blackjack | upcard))

and not ``-0.5``. The simulation below estimates ``EV(stand)`` and
``P(dealer blackjack)`` from the same card-removal model: the player's two cards
and the dealer's upcard are removed from a six-deck shoe, the dealer then plays
the declared rule set, and the player stands. The test asserts the direction of
the play wherever the gap is larger than the Monte Carlo resolution and records
the near-ties as such.

The chart's 4,4 pair row is measured the same way, cell by cell. The declared
rule set plays 4,4 as three cells: hit against a 4, split against 5 and 6. Both
arms play the same shoe -- 4,4 in the seat, the named upcard, the hole card and
the rest of the shoe drawn from one shuffled remainder -- through the rule core's
own ``play_out``, with the chart playing every decision after the forced one, and
the test compares seat 0's payoff:

============  ==========  ============================
hand          upcard      split - hit (t, paired trials)
============  ==========  ============================
4,4           4           -0.0318 (t -3.9, 100,000)
4,4           5           +0.0249 (t +4.8, 300,000)
4,4           6           +0.0456 (t +5.1, 100,000)
============  ==========  ============================

The row before this measurement read ``"HHPPHHHHHH"``, one column left of the
declared rule set: it split against a 4 and hit against a 6, the wrong side of
both cells by 0.032 and 0.046 of a unit of EV, at about four hands in 10,000 --
the defect class the aggregate house edge cannot see and a named cell can.

Numbers printed by this module are the receipt for the cells in
:data:`gnn_cards.agents.rules.blackjack_basic._SURRENDER_CELLS`; run it with

    uv run pytest tests/agents/test_blackjack_chart.py -m slow -s
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from gnn_cards.agents.rules.blackjack_basic import (
    _HARD_ROWS,
    _PAIR_ROWS,
    _SOFT_ROWS,
    _SURRENDER_CELLS,
    basic_strategy_action,
)
from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.rng import SeedTree
from gnn_cards.decks import views
from gnn_cards.games.blackjack import rules

pytestmark = pytest.mark.slow

DECKS = 6
SHOE = "repeat(french52, 6)"
HANDS = 40_000
SEED = 20261102
# Per-deck rank counts; rank 11 is the ace, rank 10 covers T/J/Q/K.
_RANKS: dict[int, int] = {**{rank: 4 for rank in range(2, 10)}, 10: 16, 11: 4}
# A representative two-card hand for each hard total under test.
_HANDS: dict[int, tuple[int, int]] = {15: (10, 5), 16: (10, 6), 17: (10, 7)}
_CELLS: tuple[tuple[int, int], ...] = ((15, 10), (16, 9), (16, 10), (16, 11), (15, 11), (17, 11))


def _shoe_counts() -> np.ndarray:
    return np.array([_RANKS[rank] * DECKS for rank in range(2, 12)], dtype=np.int64)


def _draw(counts: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one rank from the remaining shoe and decrement it."""
    total = int(counts.sum())
    assert total > 0, "the shoe ran out"
    target = float(rng.random()) * total
    cumulative = 0.0
    for index in range(counts.size):
        cumulative += float(counts[index])
        if target < cumulative and counts[index] > 0:
            counts[index] -= 1
            return index + 2
    for index in range(counts.size - 1, -1, -1):
        if counts[index] > 0:
            counts[index] -= 1
            return index + 2
    raise AssertionError("unreachable")


def _hand_value(cards: list[int]) -> tuple[int, bool]:
    """Return ``(total, soft)`` for a hand, counting an ace as 11 when it fits."""
    total = sum(cards)
    aces = cards.count(11)
    while total > 21 and aces > 0:
        total -= 10
        aces -= 1
    return total, aces > 0


def _dealer_play(upcard: int, counts: np.ndarray, rng: np.random.Generator) -> tuple[int, bool]:
    """Play the dealer's hand under S17; return ``(total, blackjack)``."""
    cards = [upcard, _draw(counts, rng)]
    blackjack = (upcard == 11 and cards[1] == 10) or (upcard == 10 and cards[1] == 11)
    if blackjack:
        return 21, True
    total, _soft = _hand_value(cards)
    while total < 17:  # S17: the dealer stands on soft 17
        cards.append(_draw(counts, rng))
        total, _soft = _hand_value(cards)
    return total, False


def _stand_statistics(
    total: int, dealer: int, hands: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Return ``(EV(stand), standard error, P(dealer blackjack))``."""
    base = _shoe_counts()
    for card in (*_HANDS[total], dealer):
        base[card - 2] -= 1
    outcomes = np.empty(hands, dtype=np.float64)
    blackjacks = 0
    for hand in range(hands):
        counts = base.copy()
        dealer_total, blackjack = _dealer_play(dealer, counts, rng)
        blackjacks += int(blackjack)
        if dealer_total > 21:
            outcomes[hand] = 1.0
        elif dealer_total == total:
            outcomes[hand] = 0.0
        else:
            outcomes[hand] = -1.0
    mean = float(outcomes.mean())
    error = float(outcomes.std(ddof=1) / np.sqrt(hands))
    return mean, error, blackjacks / hands


def _report() -> list[tuple[tuple[int, int], float, float, float, float, float]]:
    rng = SeedTree(root_seed=SEED).generator("blackjack-chart")
    rows: list[tuple[tuple[int, int], float, float, float, float, float]] = []
    for total, dealer in _CELLS:
        stand, error, blackjack_rate = _stand_statistics(total, dealer, HANDS, rng)
        baseline = -(0.5 + 0.5 * blackjack_rate)
        rows.append(((total, dealer), stand, error, blackjack_rate, baseline, stand - baseline))
    return rows


def test_surrender_cells_against_the_late_surrender_baseline() -> None:
    rows = _report()
    print("\nplayer  dealer  EV(stand)      se       P(dealer BJ)  EV(surrender)  gap")
    for (total, dealer), stand, error, rate, baseline, gap in rows:
        upcard = "A" if dealer == 11 else str(dealer)
        flag = "declared" if (total, dealer) in _SURRENDER_CELLS else "excluded"
        print(
            f"{total:>6}  {upcard:>6}  {stand:>+.5f}  {error:.5f}  {rate:>11.5f}  "
            f"{baseline:>+12.5f}  {gap:>+8.5f}  {flag}"
        )
    table = {
        (total, dealer): (stand, error, baseline, gap)
        for (total, dealer), stand, error, _, baseline, gap in rows
    }
    # Every declared cell must beat the late-surrender baseline by more than four
    # standard errors, so a declared cell that is a tie would fail.
    for cell in sorted(_SURRENDER_CELLS):
        stand, error, baseline, gap = table[cell]
        assert gap < -4.0 * error, f"cell {cell} does not beat standing: {gap:+.5f}"
    # Hard 17 against an ace is the cell kept out of the set, and the reason is
    # that standing is measurably better there.
    stand, error, baseline, gap = table[(17, 11)]
    assert gap > 2.0 * error, f"cell (17, 11) is not better standing: {gap:+.5f}"
    assert abs(gap) < 0.05, f"cell (17, 11) should be a small edge: {gap:+.5f}"


def test_declared_set_matches_the_published_cells() -> None:
    for cell in sorted(_SURRENDER_CELLS):
        total, dealer = cell
        assert basic_strategy_action(total, False, dealer) == "surrender"
    for cell in ((17, 11), (17, 10), (17, 2)):
        total, dealer = cell
        assert basic_strategy_action(total, False, dealer) == "stand"
    assert basic_strategy_action(14, False, 10) == "hit"


def test_chart_rows_are_well_formed() -> None:
    for name, table in (("hard", _HARD_ROWS), ("soft", _SOFT_ROWS), ("pair", _PAIR_ROWS)):
        for key, row in table.items():
            assert len(row) == 10, f"{name} row {key} must cover dealers 2..A"
            assert set(row) <= set("HSDPR"), f"{name} row {key} has an unknown cell: {row!r}"


# --- the 4,4 pair row ---------------------------------------------------------

#: The 4,4 cells and the paired trials each is measured on.
_PAIR_TRIALS: dict[int, int] = {4: 100_000, 5: 300_000, 6: 100_000}
#: Enough drawn cards for four split hands and the dealer's play.
_PAIR_DRAWS: int = 44


def _shoe_instances(deck: DeckSpec) -> dict[int, list[int]]:
    """Return the six-deck shoe's instance ids grouped by blackjack value."""
    values = views.blackjack_value(deck)
    by_rank: dict[int, list[int]] = {}
    for instance in deck.instances():
        rank = int(values.soft[deck.type_of(int(instance))])
        by_rank.setdefault(rank, []).append(int(instance))
    return by_rank


def _forced_then_chart(deck: DeckSpec, values: Any, forced: str) -> rules.Policy:
    """Force the round's first decision, then play the chart on every later one."""
    fired = False

    def policy(seat: int, index: int, hand: Any, upcard: int, options: tuple[str, ...]) -> str:
        nonlocal fired
        del seat, index
        if not fired:
            fired = True
            return forced
        total = rules.hand_total(deck, hand.cards)
        soft = rules.hand_is_soft(deck, hand.cards)
        pair_rank = None
        if len(hand.cards) == 2:
            first = int(values.soft[deck.type_of(hand.cards[0])])
            second = int(values.soft[deck.type_of(hand.cards[1])])
            if first == second:
                pair_rank = first
        code = basic_strategy_action(total, soft, upcard, pair_rank)
        return code if code in options else options[0]

    return policy


def _pair_statistics(
    dealer: int, trials: int, rng: np.random.Generator
) -> tuple[float, float, float, float, float]:
    """Return ``(EV(split), EV(hit), gap, se, t)`` for 4,4 against ``dealer``.

    Both arms play the same shoe, so the gap is paired: the cards of a deal
    cancel out of it and only the forced decision and what follows it differ.
    """
    deck = load_deck(SHOE)
    values = views.blackjack_value(deck)
    by_rank = _shoe_instances(deck)
    base = _shoe_counts()
    fours = by_rank[4]
    if dealer == 4:
        upcard = fours[2]
        starting_cursor = {4: 3}
    else:
        upcard = by_rank[dealer][0]
        starting_cursor = {4: 2, dealer: 1}
    splits: list[float] = []
    hits: list[float] = []
    for _ in range(trials):
        counts = base.copy()
        counts[4 - 2] -= 2
        counts[dealer - 2] -= 1
        cursor = dict(starting_cursor)
        shoe = [int(fours[0]), int(upcard), int(fours[1])]
        for _card in range(_PAIR_DRAWS):
            rank = _draw(counts, rng)
            pool = by_rank[rank]
            position = cursor.get(rank, 0)
            shoe.append(int(pool[position]))
            cursor[rank] = position + 1
        arms = []
        for forced in (rules.SPLIT, rules.HIT):
            policy = _forced_then_chart(deck, values, forced)
            round_ = rules.play_out(deck, shoe, n_seats=1, policies=[policy])
            assert round_.decisions[0][0][1] == forced
            arms.append(round_.seats[0].payoff)
        splits.append(arms[0])
        hits.append(arms[1])
    gaps = [split - hit for split, hit in zip(splits, hits, strict=True)]
    count = len(gaps)
    gap = sum(gaps) / count
    variance = sum((value - gap) ** 2 for value in gaps) / (count - 1)
    error = (variance / count) ** 0.5
    return sum(splits) / count, sum(hits) / count, gap, error, gap / error


def test_the_pair_row_plays_four_fours_where_splitting_wins() -> None:
    """The 4,4 row is measured, not copied: hit against 4, split against 5 and 6."""
    rows: dict[int, tuple[float, float, float, float, float]] = {}
    for dealer, trials in _PAIR_TRIALS.items():
        rng = SeedTree(root_seed=SEED).generator(f"pair-row-{dealer}")
        rows[dealer] = _pair_statistics(dealer, trials, rng)
    print("\nplayer  upcard  trials   EV(split)     EV(hit)      split - hit  se       t")
    for dealer, trials in _PAIR_TRIALS.items():
        split, hit, gap, error, t = rows[dealer]
        print(
            f"{'4,4':>6}  {dealer:>6}  {trials:>7}  {split:>+.5f}  {hit:>+.5f}  "
            f"{gap:>+11.5f}  {error:.5f}  {t:>+6.2f}"
        )
    _, _, gap4, error4, _ = rows[4]
    assert gap4 < -3.0 * error4, f"splitting 4,4 against a 4 does not lose by 3 se: {gap4:+.5f}"
    for dealer in (5, 6):
        _, _, gap, error, _ = rows[dealer]
        assert gap > 3.0 * error, (
            f"splitting 4,4 against {dealer} does not win by 3 se: {gap:+.5f}"
        )
    # The row's measured cells, in dealer order 2..A: positions 2, 3 and 4 are
    # dealers 4, 5 and 6, and those three cells are the ones measured above.
    assert _PAIR_ROWS[4][2:5] == "HPP"
    assert basic_strategy_action(8, False, 4, pair_rank=4) == "hit"
    assert basic_strategy_action(8, False, 5, pair_rank=4) == "split"
    assert basic_strategy_action(8, False, 6, pair_rank=4) == "split"
