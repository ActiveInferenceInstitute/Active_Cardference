"""The cells where a published blackjack chart's answer depends on the game.

`tests/agents/test_blackjack_chart.py` measures the chart's surrender cells by
Monte Carlo and `test_rule_agents.py` pins a spread of cells, but neither ever
asked about the cells whose answer *changes with the variant* -- the ones a chart
is most likely to get wrong. This file asks those questions by name, with the
reason each cell is on the list and the multi-deck answer for the declared rule
set (six decks, dealer stands on 17, double after split, late surrender).

**Before-state, measured on the pre-repair chart** (`main` `9021ea77`, before PR
#34): of these 26 cells, exactly **eight** disagree with the multi-deck answer and
the other eighteen pass. The eight are hard 12, 13 and 14 against a dealer 7,
which stood where canonical six-deck S17 hits, and soft 15 against 10 and A and
soft 16 against 9, 10 and A, which surrendered because the surrender test ran
before the soft/hard branch. Those two defects were found by the blackjack golden
record's acceptance checks measuring a house edge, not by reading the table; this
table is the pin that would have caught them first, and the count assertions
below keep it from being quietly trimmed to a size that passes.

The hard-hand surrender cells themselves (15 vs 10/A, 16 vs 9/10/A) and the
anchors at the end are cells both variants agree on: a failure there is a
different problem from a failure above it.
"""

from __future__ import annotations

import pytest

from gnn_cards.agents.rules.blackjack_basic import basic_strategy_action

#: (total, soft, dealer, expected, why this cell is variant-sensitive)
CASES: tuple[tuple[int, bool, int, str, str], ...] = (
    # Single-deck S17 charts stand on 12-14 against a 7; multi-deck hits.
    (12, False, 7, "hit", "single-deck S17 stands, multi-deck hits"),
    (13, False, 7, "hit", "single-deck S17 stands, multi-deck hits"),
    (14, False, 7, "hit", "single-deck S17 stands, multi-deck hits"),
    # Surrender cells are hard totals only; a soft hand hits per the soft table.
    (15, True, 10, "hit", "soft hands are never in the surrender set"),
    (15, True, 11, "hit", "soft hands are never in the surrender set"),
    (16, True, 9, "hit", "soft hands are never in the surrender set"),
    (16, True, 10, "hit", "soft hands are never in the surrender set"),
    (16, True, 11, "hit", "soft hands are never in the surrender set"),
    # The soft-18 row: S17 stands vs 2, doubles 3-6, hits 9/10/A. These are the
    # marginal soft-double cells the chart's own docstring flags as differing
    # between published charts, so the reason names the declared row rather than
    # quoting a chart this repository does not hold.
    (18, True, 2, "stand", "declared S17 row stands vs 2; a marginal soft-double cell"),
    (18, True, 3, "double", "declared S17 row doubles 3-6; a marginal soft-double cell"),
    (18, True, 4, "double", "declared S17 row doubles 3-6; a marginal soft-double cell"),
    (18, True, 5, "double", "declared S17 row doubles 3-6; a marginal soft-double cell"),
    (18, True, 6, "double", "declared S17 row doubles 3-6; a marginal soft-double cell"),
    (18, True, 7, "stand", "S17 stands vs 7-8, hits 9/10/A"),
    (18, True, 8, "stand", "S17 stands vs 7-8, hits 9/10/A"),
    (18, True, 9, "hit", "S17 hits vs 9/10/A"),
    (18, True, 10, "hit", "S17 hits vs 9/10/A"),
    (18, True, 11, "hit", "S17 hits vs 9/10/A"),
    # 16 vs 9/10/A: late surrender is the multi-deck answer.
    (16, False, 9, "surrender", "late surrender is a multi-deck rule"),
    (16, False, 10, "surrender", "late surrender is a multi-deck rule"),
    (16, False, 11, "surrender", "late surrender is a multi-deck rule"),
    # 11 vs A: S17 hits, H17 doubles.
    (11, False, 11, "hit", "S17 hits vs an ace, H17 doubles"),
    # 9 vs 2: multi-deck hits; some single-deck charts double.
    (9, False, 2, "hit", "multi-deck hits, some single-deck charts double"),
    # Anchors: both variants agree, so a failure here is a different problem.
    (15, False, 10, "surrender", "anchor: hard-hand surrender cell, both variants"),
    (17, False, 11, "stand", "anchor: hard 17 vs A stands, both variants"),
    (12, False, 4, "stand", "anchor: hard 12 vs 4 stands, both variants"),
)

#: The cells that disagreed with the multi-deck answer before the chart repair.
PRE_REPAIR_DISAGREEMENTS: frozenset[tuple[int, bool, int]] = frozenset(
    {
        (12, False, 7),
        (13, False, 7),
        (14, False, 7),
        (15, True, 10),
        (15, True, 11),
        (16, True, 9),
        (16, True, 10),
        (16, True, 11),
    }
)


def test_the_cell_table_is_the_size_it_claims() -> None:
    """A table that silently shrinks is green and stops asking the question."""
    assert len(CASES) == 26
    assert len(PRE_REPAIR_DISAGREEMENTS) == 8
    keys = {(total, soft, dealer) for total, soft, dealer, _, _ in CASES}
    assert len(keys) == len(CASES), "the table must not repeat a cell"
    assert keys >= PRE_REPAIR_DISAGREEMENTS, "the recorded before-state must be in the table"


@pytest.mark.parametrize(
    ("total", "soft", "dealer", "expected", "why"),
    [
        pytest.param(*case, id=f"{case[0]}-{'soft' if case[1] else 'hard'}-vs-{case[2]}")
        for case in CASES
    ],
)
def test_variant_sensitive_cells(
    total: int, soft: bool, dealer: int, expected: str, why: str
) -> None:
    assert basic_strategy_action(total, soft, dealer) == expected, why
