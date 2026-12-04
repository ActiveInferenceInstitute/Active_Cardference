"""Exact best-response evaluation of Kuhn policies.

``reference_solvers`` enumerates Kuhn's 64 pure strategies per player, so a given
behavioural strategy has an *exact* exploitability: no solver, no iteration count
and no self-play interval.  These tests pin that number three ways: against
hand-written members of Kuhn's equilibrium family (which must score zero),
against the CFR+ oracle's own recorded exploitability, and against values derived
by hand for one policy whose best response has a single decision point.

An earlier attempt checked the enumeration against a recursive best response that
maximised at each node of the game tree.  That is *not* a best response: a player
chooses one action per information set, so a node-by-node maximum can use the
opponent's card, and it produced values that were too high (``0.333`` where the
answer is ``0.056`` for the equilibrium).  The hand-derived case below is the
honest replacement.

Command: ``uv run pytest tests/validation/test_reference_solvers.py -q``
"""

from __future__ import annotations

import pytest

from gnn_cards.validation.golden import load_record
from gnn_cards.validation.reference_solvers import (
    KUHN_ACTION_ORDER,
    KUHN_ACTIONS,
    KUHN_CARDS,
    kuhn_evaluate,
    kuhn_exploitability,
    kuhn_policy_from_names,
    kuhn_solution,
)

ActionRows = dict[tuple[object, ...], tuple[float, ...]]
NamedRows = dict[tuple[object, ...], dict[str, float]]

#: The declaration-style reversal is exactly 1/9 exploitable; the computation
#: returns 0.11111111111111106.
REVERSAL_EXPLOITABILITY = 1.0 / 9.0

#: The always-second-action policy has exactly these best-response values (4/3
#: for seat 0, 1/3 for seat 1); see the test for the derivation.
SECOND_ACTION_BEST_RESPONSE = (4.0 / 3.0, 1.0 / 3.0)


def _rows(player: int, history: str, by_card: dict[str, tuple[float, ...]]) -> ActionRows:
    return {(player, card, history): by_card[card] for card in KUHN_CARDS}


def _equilibrium(alpha: float = 1.0 / 3.0) -> ActionRows:
    """Return a member of Kuhn's equilibrium family with bluff rate ``alpha``."""
    rows: ActionRows = {}
    rows.update(
        _rows(
            0,
            "",
            {"J": (1.0 - alpha, alpha), "Q": (1.0, 0.0), "K": (1.0 - 3.0 * alpha, 3.0 * alpha)},
        )
    )
    rows.update(_rows(1, "c", {"J": (2 / 3, 1 / 3), "Q": (1.0, 0.0), "K": (0.0, 1.0)}))
    rows.update(_rows(1, "b", {"J": (0.0, 1.0), "Q": (1 / 3, 2 / 3), "K": (1.0, 0.0)}))
    rows.update(
        _rows(
            0,
            "cb",
            {"J": (0.0, 1.0), "Q": (alpha + 1 / 3, 2 / 3 - alpha), "K": (1.0, 0.0)},
        )
    )
    return rows


def _named_rows(
    player: int, history: str, by_card: dict[str, dict[str, float]]
) -> NamedRows:
    return {(player, card, history): by_card[card] for card in KUHN_CARDS}


def _named_equilibrium(alpha: float = 1.0 / 3.0) -> NamedRows:
    """The equilibrium family written with action names, as an engine policy would be.

    The rows at ``"b"`` and ``"cb"`` are deliberately keyed the way the engine
    offers the choice (``fold``, then ``call``); only the converter knows that the
    oracle stores that decision the other way round.
    """
    rows: NamedRows = {}
    rows.update(
        _named_rows(
            0,
            "",
            {
                "J": {"pass": 1.0 - alpha, "bet": alpha},
                "Q": {"pass": 1.0, "bet": 0.0},
                "K": {"pass": 1.0 - 3.0 * alpha, "bet": 3.0 * alpha},
            },
        )
    )
    rows.update(
        _named_rows(
            1,
            "c",
            {
                "J": {"pass": 2 / 3, "bet": 1 / 3},
                "Q": {"pass": 1.0, "bet": 0.0},
                "K": {"pass": 0.0, "bet": 1.0},
            },
        )
    )
    rows.update(
        _named_rows(
            1,
            "b",
            {
                "J": {"fold": 1.0, "call": 0.0},
                "Q": {"fold": 2 / 3, "call": 1 / 3},
                "K": {"fold": 0.0, "call": 1.0},
            },
        )
    )
    rows.update(
        _named_rows(
            0,
            "cb",
            {
                "J": {"fold": 1.0, "call": 0.0},
                "Q": {"fold": 2 / 3 - alpha, "call": alpha + 1 / 3},
                "K": {"fold": 0.0, "call": 1.0},
            },
        )
    )
    return rows


def _uniform() -> ActionRows:
    rows: ActionRows = {}
    for history in ("", "c", "b", "cb"):
        player = 0 if history in ("", "cb") else 1
        rows.update(_rows(player, history, dict.fromkeys(KUHN_CARDS, (0.5, 0.5))))
    return rows


def _second_action() -> ActionRows:
    """Always take the second action: bet in ``""``/``"c"``, fold in ``"b"``/``"cb"``."""
    rows: ActionRows = {}
    for history in ("", "c", "b", "cb"):
        player = 0 if history in ("", "cb") else 1
        rows.update(_rows(player, history, dict.fromkeys(KUHN_CARDS, (0.0, 1.0))))
    return rows


def _declared_reversal() -> ActionRows:
    """The equilibrium's mirror at one information set: P0 calls with J.

    The declared document the benchmark measured is pure everywhere and calls
    after a check-bet holding a jack, where the equilibrium folds.  Everything
    else here is the equilibrium, so the difference is that one cell's
    contribution.
    """
    rows = _equilibrium()
    rows[(0, "J", "cb")] = (1.0, 0.0)
    return rows


def test_the_equilibrium_family_is_exactly_unexploitable() -> None:
    for alpha in (0.0, 1.0 / 6.0, 1.0 / 3.0):
        evaluation = kuhn_evaluate(_equilibrium(alpha))
        assert evaluation.value == pytest.approx(-1.0 / 18.0, abs=1e-12)
        assert evaluation.exploitability == pytest.approx(0.0, abs=1e-12)
        # Each seat's best response is worth exactly the equilibrium value for
        # that seat: there is nothing left to gain by deviating.
        assert evaluation.best_response[0] == pytest.approx(evaluation.value, abs=1e-12)
        assert evaluation.best_response[1] == pytest.approx(-evaluation.value, abs=1e-12)


def test_the_per_history_action_order_is_explicit() -> None:
    """Pin the one place where the oracle's positional order is the engine's mirror.

    Facing a bet the oracle stores ``(call, fold)`` while the engine's decision
    table orders the same choice ``(fold, call)``.  Both orders are written down
    here so a refactor cannot quietly align them and change the meaning of every
    positional policy through ``kuhn_evaluate``.
    """
    assert KUHN_ACTIONS == {
        "": ("c", "b"),
        "c": ("c", "b"),
        "b": ("c", "f"),
        "cb": ("c", "f"),
    }
    assert KUHN_ACTION_ORDER == {
        "": ("pass", "bet"),
        "c": ("pass", "bet"),
        "b": ("call", "fold"),
        "cb": ("call", "fold"),
    }


def test_the_equilibrium_family_by_name_through_the_converter() -> None:
    """The family written with engine action names scores exactly like the original.

    This is the load-bearing use of :func:`kuhn_policy_from_names`: at ``"b"``
    and ``"cb"`` the names are written in the engine's order (fold, then call)
    while the oracle's rows are call-first, so a positional copy of the same
    numbers would score the mirror policy and the exploitability would not be
    zero.
    """
    for alpha in (0.0, 1.0 / 6.0, 1.0 / 3.0):
        converted = kuhn_policy_from_names(_named_equilibrium(alpha))
        original = _equilibrium(alpha)
        assert set(converted) == set(original)
        for key, row in converted.items():
            assert row == pytest.approx(original[key], abs=1e-15)
        evaluation = kuhn_evaluate(converted)
        assert evaluation.value == pytest.approx(-1.0 / 18.0, abs=1e-12)
        assert evaluation.exploitability == pytest.approx(0.0, abs=1e-12)
        assert kuhn_exploitability(converted) == pytest.approx(0.0, abs=1e-12)


def test_the_best_response_matches_values_derived_by_hand() -> None:
    """Against ``_second_action()``, both best responses have one decision point.

    Seat 1 acts only after seat 0's opening bet, so with its card uniformly one of
    the two remaining cards (chance only, since seat 0's reach is 1) it folds J
    (call, -2, is worse than -1), and calls Q and K (0 beats -1, and +2), worth
    ``(1/3)(-1) + (1/3)(0) + (1/3)(+2) = 1/3``.

    Seat 0 chooses at ``""`` and then, after a check and seat 1's bet, at ``"cb"``:
    fold J (-1, since calling loses 2), call Q (0, as seat 1's card is J or K half
    the time) and call K (+2).  Betting instead wins the pot (+1) against every
    card, because seat 1 folds to a bet, so J and Q bet (+1) while K checks (+2),
    worth ``(1/3)(+1) + (1/3)(+1) + (1/3)(+2) = 4/3``.
    """
    evaluation = kuhn_evaluate(_second_action())
    assert evaluation.best_response == pytest.approx(SECOND_ACTION_BEST_RESPONSE, abs=1e-12)
    assert evaluation.exploitability == pytest.approx(
        sum(SECOND_ACTION_BEST_RESPONSE) / 2, abs=1e-12
    )


def test_the_oracle_reproduces_its_recorded_exploitability() -> None:
    record = load_record("kuhn")
    result = kuhn_solution(iterations=record["oracle"]["iterations"])
    evaluation = kuhn_evaluate(result.strategy)
    assert evaluation.value == result.game_value
    assert evaluation.exploitability == result.exploitability
    assert evaluation.exploitability == pytest.approx(
        record["oracle"]["exploitability"], rel=1e-12
    )
    assert 1.0 / 1e5 < evaluation.exploitability <= 1.0 / 1e4


def test_a_best_response_is_never_worse_than_the_policy_itself() -> None:
    """The invariant that catches a sign error in either direction."""
    for policy in (_equilibrium(), _uniform(), _second_action(), _declared_reversal()):
        evaluation = kuhn_evaluate(policy)
        assert evaluation.best_response[0] >= evaluation.value - 1e-12
        assert evaluation.best_response[1] >= -evaluation.value - 1e-12
        assert evaluation.exploitability >= -1e-12


def test_a_pure_declared_style_policy_is_measurably_exploitable() -> None:
    """One reversed cell is worth four thousand times the oracle's exploitability.

    The reversed policy's own value moves as well (to ``-1/6`` against ``-1/18``),
    which is the honest picture: a pure policy pair can sit near the equilibrium
    value in self-play and still be exploitable, and it is the best response, not
    the value, that decides.  Seat 0 gains nothing here (its best response is
    still the equilibrium value) while seat 1 gains ``5/18``.
    """
    equilibrium = kuhn_evaluate(_equilibrium())
    reversal = kuhn_evaluate(_declared_reversal())
    assert equilibrium.exploitability == pytest.approx(0.0, abs=1e-12)
    assert reversal.value == pytest.approx(-1.0 / 6.0, abs=1e-12)
    assert reversal.best_response[0] == pytest.approx(-1.0 / 18.0, abs=1e-12)
    assert reversal.best_response[1] == pytest.approx(5.0 / 18.0, abs=1e-12)
    assert reversal.exploitability == pytest.approx(REVERSAL_EXPLOITABILITY, abs=1e-15)
    assert reversal.exploitability > 4_000 * 2.7687859567509382e-05
    assert kuhn_exploitability(_declared_reversal()) == reversal.exploitability


def test_incomplete_or_invalid_policies_are_errors() -> None:
    policy = _equilibrium()
    incomplete = dict(policy)
    del incomplete[(0, "J", "cb")]
    with pytest.raises(KeyError, match="missing information set"):
        kuhn_exploitability(incomplete)

    negative = dict(policy)
    negative[(0, "J", "cb")] = (-0.5, 1.5)
    with pytest.raises(ValueError, match="negative probability"):
        kuhn_exploitability(negative)

    short = dict(policy)
    short[(1, "K", "c")] = (1.0,)
    with pytest.raises(ValueError, match="entries"):
        kuhn_exploitability(short)

    unnormalised = dict(policy)
    unnormalised[(1, "K", "c")] = (0.5, 0.25)
    with pytest.raises(ValueError, match="sums to"):
        kuhn_exploitability(unnormalised)


def test_the_converter_refuses_incomplete_or_invalid_named_rows() -> None:
    policy = _named_equilibrium()

    incomplete = dict(policy)
    del incomplete[(0, "J", "cb")]
    with pytest.raises(KeyError, match="missing information set"):
        kuhn_policy_from_names(incomplete)

    unknown = dict(policy)
    unknown[(0, "J", "cb")] = {"check": 0.5, "fold": 0.5}
    with pytest.raises(ValueError, match="unexpected action names"):
        kuhn_policy_from_names(unknown)

    missing = dict(policy)
    missing[(1, "K", "b")] = {"call": 1.0}
    with pytest.raises(KeyError, match="missing action names"):
        kuhn_policy_from_names(missing)

    negative = dict(policy)
    negative[(0, "J", "cb")] = {"call": -0.5, "fold": 1.5}
    with pytest.raises(ValueError, match="negative probability"):
        kuhn_policy_from_names(negative)

    unnormalised = dict(policy)
    unnormalised[(0, "J", "cb")] = {"call": 0.5, "fold": 0.25}
    with pytest.raises(ValueError, match="sums to"):
        kuhn_policy_from_names(unnormalised)
