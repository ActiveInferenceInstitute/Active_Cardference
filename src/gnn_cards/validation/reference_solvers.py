"""Independent tabular solvers for the Kuhn and Leduc validation targets.

This module is the validation suite's *oracle*, deliberately independent of the
engine and of the benchmark agent lanes.  It implements CFR+ (regret matching
with regret flooring and linear averaging) for Kuhn poker and Leduc Hold'em plus
exact best-response evaluation, so the suite can assert:

- Kuhn's game value for the first player is ``-1/18`` at equilibrium and CFR+
  drives exploitability below ``1e-4`` (handoff §11.9);
- any given behavioural Kuhn policy has an *exact* exploitability
  (:func:`kuhn_exploitability`), computed by enumerating the 64 pure strategies
  per player, so a policy that is not an equilibrium can be scored without
  appealing to a self-play interval; :func:`kuhn_policy_from_names` translates a
  policy written with the engine's action names into the positional rows these
  functions expect;
- Leduc's exploitability decreases under CFR+ (the smoke test), giving a
  reference curve to compare against the engine later.

Nothing here uses the repository RNG service: the algorithms are deterministic
and the chance nodes are enumerated exactly.  Card identities are symbolic
(``"J"``, ``"Q"``, ``"K"``), not integer ids.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

KUHN_CARDS: Final[tuple[str, str, str]] = ("J", "Q", "K")
LEDUC_RANKS: Final[tuple[str, str, str]] = ("J", "Q", "K")
LEDUC_BET: Final[int] = 2
"""Raise amount in round 1 (OpenSpiel ``kFirstRaiseAmount``)."""
LEDUC_BET_ROUND2: Final[int] = 4
"""Raise amount in round 2 (OpenSpiel ``kSecondRaiseAmount``)."""
LEDUC_ANTE: Final[int] = 1
"""Ante each player posts before round 1."""
LEDUC_MAX_RAISES: Final[int] = 2
"""Maximum raise actions per round, counting the opening bet as a raise."""


def _leduc_raise_amount(round_: int) -> int:
    """Return the chips a raise adds in ``round_`` (1 or 2)."""
    return LEDUC_BET if round_ == 1 else LEDUC_BET_ROUND2

KuhnKey = tuple[int, str, str]
#: Leduc information-set key: ``(player, own card, board, round, round-1
#: history, round history)``.  The round-1 history is public information that
#: remains observable in round 2, so it must be part of the key; omitting it
#: would both coarsen the game and let a best-response recursion pick
#: different actions for one key on different paths.
LeducKey = tuple[int, str, str | None, int, str, str]


@dataclass(frozen=True, slots=True)
class SolverResult:
    """The outcome of one reference solve."""

    iterations: int
    game_value: float
    exploitability: float
    strategy: dict[tuple[object, ...], tuple[float, ...]]
    history: tuple[float, ...] = ()


# ---------------------------------------------------------------------------
# Shared card ordering
# ---------------------------------------------------------------------------

#: Total order over the symbolic card labels used by the toy poker games.
#: Never compare the labels themselves: ``"Q" > "K"`` as strings is wrong.
_CARD_RANK: Final[dict[str, int]] = {"J": 0, "Q": 1, "K": 2}


# ---------------------------------------------------------------------------
# Kuhn poker
# ---------------------------------------------------------------------------

#: The oracle's action order at each Kuhn decision history, as the letters
#: appended to a history string.  The order is part of the contract, not an
#: accident: facing a bet (``"b"``/``"cb"``) it is ``("c", "f")`` -- call before
#: fold -- while the engine's decision tables order that same choice ``fold``
#: first, so a policy built for the engine must be translated by name through
#: :func:`kuhn_policy_from_names`, never copied in positionally.
KUHN_ACTIONS: Final[dict[str, tuple[str, ...]]] = {
    "": ("c", "b"),
    "c": ("c", "b"),
    "cb": ("c", "f"),
    "b": ("c", "f"),
}

#: The same order written with action names, which is what a policy author sees:
#: ``pass``/``bet`` at the opening decisions and ``call``/``fold`` after a bet.
KUHN_ACTION_ORDER: Final[dict[str, tuple[str, ...]]] = {
    "": ("pass", "bet"),
    "c": ("pass", "bet"),
    "b": ("call", "fold"),
    "cb": ("call", "fold"),
}


def _kuhn_terminal(history: str, card1: str, card2: str) -> float | None:
    """Return player 1's utility at a terminal Kuhn history, else ``None``."""
    if history == "cc":
        return 1.0 if _CARD_RANK[card1] > _CARD_RANK[card2] else -1.0
    if history == "bc":
        return 2.0 if _CARD_RANK[card1] > _CARD_RANK[card2] else -2.0
    if history == "cbc":
        return 2.0 if _CARD_RANK[card1] > _CARD_RANK[card2] else -2.0
    if history == "bf":
        return 1.0
    if history == "cbf":
        return -1.0
    return None


def _kuhn_player(history: str) -> int:
    return 0 if history in ("", "cb") else 1


def _regret_matching(regrets: list[float]) -> tuple[float, ...]:
    positive = [max(regret, 0.0) for regret in regrets]
    total = sum(positive)
    if total <= 0.0:
        uniform = 1.0 / len(regrets)
        return tuple(uniform for _ in regrets)
    return tuple(value / total for value in positive)


def _kuhn_cfr(
    card1: str,
    card2: str,
    history: str,
    reach0: float,
    reach1: float,
    frozen: dict[KuhnKey, tuple[float, ...]],
    deltas: dict[KuhnKey, list[float]],
    strategy_sum: dict[KuhnKey, list[float]],
    weight: float,
    update_player: int,
) -> float:
    terminal = _kuhn_terminal(history, card1, card2)
    if terminal is not None:
        return terminal

    player = _kuhn_player(history)
    own_card = card1 if player == 0 else card2
    key: KuhnKey = (player, own_card, history)
    actions = KUHN_ACTIONS[history]
    strategy = frozen[key]

    values = [0.0] * len(actions)
    for index, action in enumerate(actions):
        if player == 0:
            values[index] = _kuhn_cfr(
                card1, card2, history + action, reach0 * strategy[index], reach1,
                frozen, deltas, strategy_sum, weight, update_player,
            )
        else:
            values[index] = _kuhn_cfr(
                card1, card2, history + action, reach0, reach1 * strategy[index],
                frozen, deltas, strategy_sum, weight, update_player,
            )

    node_value = sum(strategy[index] * values[index] for index in range(len(actions)))
    if player == update_player:
        if player == 0:
            for index in range(len(actions)):
                deltas[key][index] += reach1 * (values[index] - node_value)
            for index in range(len(actions)):
                strategy_sum[key][index] += weight * reach0 * strategy[index]
        else:
            for index in range(len(actions)):
                deltas[key][index] += reach0 * (node_value - values[index])
            for index in range(len(actions)):
                strategy_sum[key][index] += weight * reach1 * strategy[index]
    return node_value


def _kuhn_average_strategy(
    strategy_sum: dict[KuhnKey, list[float]],
) -> dict[KuhnKey, tuple[float, ...]]:
    result: dict[KuhnKey, tuple[float, ...]] = {}
    for key, sums in strategy_sum.items():
        total = sum(sums)
        if total <= 0.0:
            uniform = 1.0 / len(sums)
            result[key] = tuple(uniform for _ in sums)
        else:
            result[key] = tuple(value / total for value in sums)
    return result


def _kuhn_profile_value(
    strategy0: dict[KuhnKey, tuple[float, ...]],
    strategy1: dict[KuhnKey, tuple[float, ...]],
) -> float:
    total = 0.0
    for card1 in KUHN_CARDS:
        for card2 in KUHN_CARDS:
            if card1 == card2:
                continue
            total += _kuhn_eval(card1, card2, "", strategy0, strategy1)
    return total / 6.0


def _kuhn_eval(
    card1: str,
    card2: str,
    history: str,
    strategy0: dict[KuhnKey, tuple[float, ...]],
    strategy1: dict[KuhnKey, tuple[float, ...]],
) -> float:
    terminal = _kuhn_terminal(history, card1, card2)
    if terminal is not None:
        return terminal
    player = _kuhn_player(history)
    own_card = card1 if player == 0 else card2
    key: KuhnKey = (player, own_card, history)
    strategy = strategy0[key] if player == 0 else strategy1[key]
    actions = KUHN_ACTIONS[history]
    return sum(
        strategy[index] * _kuhn_eval(card1, card2, history + action, strategy0, strategy1)
        for index, action in enumerate(actions)
    )


def _kuhn_best_response(
    average: dict[KuhnKey, tuple[float, ...]], br_player: int
) -> float:
    """Exact best-response value for ``br_player`` against ``average``.

    Kuhn has six information sets per player and two actions per set, so the 64
    pure strategies are enumerated directly; the value is the best response to
    the fixed opponent profile.
    """
    infosets = sorted(key for key in average if key[0] == br_player)
    opponent = {key: value for key, value in average.items() if key[0] != br_player}
    best = float("-inf")
    for mask in range(1 << len(infosets)):
        pure: dict[KuhnKey, tuple[float, ...]] = {}
        for index, key in enumerate(infosets):
            actions = KUHN_ACTIONS[key[2]]
            chosen = (mask >> index) & 1
            pure[key] = tuple(
                1.0 if action_index == chosen else 0.0
                for action_index in range(len(actions))
            )
        if br_player == 0:
            value = _kuhn_profile_value(pure, opponent)
        else:
            value = -_kuhn_profile_value(opponent, pure)
        best = max(best, value)
    return best


def kuhn_solution(iterations: int = 50_000) -> SolverResult:
    """Solve Kuhn poker with CFR+ and return the value and exploitability.

    Args:
        iterations: Number of CFR+ iterations over all six deals.

    Returns:
        A :class:`SolverResult` whose ``game_value`` is player 1's expected
        payoff under the average strategy and whose ``exploitability`` is
        ``(BR0 + BR1) / 2`` in the zero-sum sense.
    """
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    regrets: dict[KuhnKey, list[float]] = {}
    strategy_sum: dict[KuhnKey, list[float]] = {}
    for history, actions in KUHN_ACTIONS.items():
        player = _kuhn_player(history)
        for card in KUHN_CARDS:
            key: KuhnKey = (player, card, history)
            regrets[key] = [0.0] * len(actions)
            strategy_sum[key] = [0.0] * len(actions)

    history_values: list[float] = []
    for iteration in range(1, iterations + 1):
        weight = float(iteration)  # linear averaging
        value = 0.0
        # Alternating CFR+ updates.  Each player's sweep freezes one strategy
        # per information set, accumulates regret increments, and applies them
        # with the CFR+ floor before the opponent sweeps, so no in-place update
        # can leak into the strategy of a deal already visited.
        for update_player in (0, 1):
            frozen = {key: _regret_matching(regret) for key, regret in regrets.items()}
            deltas = {key: [0.0] * len(regret) for key, regret in regrets.items()}
            for card1 in KUHN_CARDS:
                for card2 in KUHN_CARDS:
                    if card1 == card2:
                        continue
                    value += _kuhn_cfr(
                        card1, card2, "", 1.0, 1.0, frozen, deltas, strategy_sum,
                        weight, update_player,
                    )
            for key, regret in regrets.items():
                increments = deltas[key]
                for index in range(len(regret)):
                    regret[index] = max(0.0, regret[index] + increments[index])
        history_values.append(value / 12.0)

    average = _kuhn_average_strategy(strategy_sum)
    strategy0 = {key: value for key, value in average.items() if key[0] == 0}
    strategy1 = {key: value for key, value in average.items() if key[0] == 1}
    game_value = _kuhn_profile_value(strategy0, strategy1)
    br0 = _kuhn_best_response(average, 0)  # max u1 against P2
    br1 = _kuhn_best_response(average, 1)  # max u2 against P1
    exploitability = (br0 + br1) / 2.0
    kuhn_strategy: dict[tuple[object, ...], tuple[float, ...]] = {
        tuple(key): value for key, value in average.items()
    }
    return SolverResult(
        iterations=iterations,
        game_value=game_value,
        exploitability=exploitability,
        strategy=kuhn_strategy,
        history=tuple(history_values),
    )


def _kuhn_policy(
    policy: Mapping[tuple[object, ...], Sequence[float]],
) -> dict[KuhnKey, tuple[float, ...]]:
    """Return a complete behavioural Kuhn strategy from ``policy``.

    Every information set has to be present with one probability per legal
    action: a best response is free to reach information sets the supplied policy
    never visits, so an absent row would quietly stand for an arbitrary action.
    An agent's row for such a set belongs to the agent's own beliefs about it,
    never to a generic probe; :func:`kuhn_evaluate` spells out why.

    Args:
        policy: Mapping from ``(player, card, history)`` to action probabilities
            in :data:`KUHN_ACTIONS` order, exactly as
            :attr:`SolverResult.strategy` holds them.

    Returns:
        The same policy, keyed by :data:`KuhnKey`.

    Raises:
        KeyError: If an information set is missing.
        ValueError: If a row has the wrong number of actions, a negative entry,
            or does not sum to one.
    """
    result: dict[KuhnKey, tuple[float, ...]] = {}
    for history, actions in KUHN_ACTIONS.items():
        player = _kuhn_player(history)
        for card in KUHN_CARDS:
            key: KuhnKey = (player, card, history)
            if tuple(key) not in policy:
                raise KeyError(f"kuhn policy is missing information set {key}")
            row = tuple(float(value) for value in policy[tuple(key)])
            if len(row) != len(actions):
                raise ValueError(
                    f"kuhn policy row {key} has {len(row)} entries, and the "
                    f"decision at {history!r} has {len(actions)} actions"
                )
            if any(value < 0.0 for value in row):
                raise ValueError(f"kuhn policy row {key} has a negative probability: {row}")
            total = sum(row)
            if abs(total - 1.0) > 1e-9:
                raise ValueError(f"kuhn policy row {key} sums to {total!r}, not 1")
            result[key] = row
    return result


@dataclass(frozen=True, slots=True)
class KuhnEvaluation:
    """An exact evaluation of one behavioural Kuhn policy.

    ``best_response`` holds each seat's own best-response utility against the
    other seat's half of the policy, and ``exploitability`` is their mean, which
    is ``NashConv / 2``: adding the two utilities cancels the game value, so the
    number does not depend on which seat a value is quoted from, and an exact
    equilibrium scores zero.
    """

    value: float
    best_response: tuple[float, float]
    exploitability: float

    def to_dict(self) -> dict[str, object]:
        """Return the evaluation as a receipt-ready mapping."""
        return {
            "value": self.value,
            "best_response": {"0": self.best_response[0], "1": self.best_response[1]},
            "exploitability": self.exploitability,
        }


def kuhn_evaluate(
    policy: Mapping[tuple[object, ...], Sequence[float]],
) -> KuhnEvaluation:
    """Return the exact value, best responses and exploitability of ``policy``.

    The best response is enumeration rather than search: Kuhn has six information
    sets per player with two actions each, so all 64 pure strategies are played
    against the fixed opponent half of the policy and the best is taken. There is
    no iteration count, no approximation and no solver, so the answer is exact for
    the policy it is given -- including a policy that is not an equilibrium, which
    is exactly the case a self-play interval cannot decide.

    The policy must be complete, and the rows for information sets its own play
    never reaches still have to express the agent's own beliefs about that set:
    its strategy there, as its policy would have played it.  Filling a row with a
    generic probe -- a uniform row, or a first-legal guess -- would make the best
    response score the probe instead of the agent, and the number would describe
    the probe; it can move in either direction.

    This does not generalise to Leduc by enumeration: Leduc has eighteen decision
    nodes per seat and several offer three actions, so its pure-strategy space is
    of order ``1e7`` and :func:`_leduc_best_response` walks the tree instead.

    Args:
        policy: A complete behavioural strategy, as :func:`kuhn_solution` returns.

    Returns:
        The policy's :class:`KuhnEvaluation`.

    Raises:
        KeyError: If the policy omits an information set.
        ValueError: If a policy row is not a probability distribution.
    """
    normalised = _kuhn_policy(policy)
    strategy0 = {key: value for key, value in normalised.items() if key[0] == 0}
    strategy1 = {key: value for key, value in normalised.items() if key[0] == 1}
    value = _kuhn_profile_value(strategy0, strategy1)
    br0 = _kuhn_best_response(normalised, 0)
    br1 = _kuhn_best_response(normalised, 1)
    return KuhnEvaluation(
        value=value,
        best_response=(br0, br1),
        exploitability=(br0 + br1) / 2.0,
    )


def kuhn_exploitability(
    policy: Mapping[tuple[object, ...], Sequence[float]],
) -> float:
    """Return the exact exploitability of one behavioural Kuhn policy.

    ``kuhn_exploitability(kuhn_solution(...).strategy)`` reproduces that
    :class:`SolverResult`'s own ``exploitability``, since both use the same
    enumeration; ``tests/validation/test_reference_solvers.py`` asserts they agree
    and that the enumeration agrees with a recursive best response and with a
    hand-written member of Kuhn's equilibrium family.
    """
    return kuhn_evaluate(policy).exploitability


def kuhn_policy_from_names(
    policy: Mapping[tuple[object, ...], Mapping[str, float]],
) -> dict[tuple[object, ...], tuple[float, ...]]:
    """Translate a policy written with action names into positional rows.

    A policy author thinks in actions -- ``pass``, ``bet``, ``call``, ``fold`` --
    and the engine's decision tables present the second decision as
    ``(fold, call)``.  This module keys rows by position in
    :data:`KUHN_ACTIONS`, which at ``"b"``/``"cb"`` is ``(call, fold)``: the
    reverse.  Passing an engine-shaped row positionally would silently score the
    mirror policy, so translate by name through this function instead.

    Args:
        policy: Mapping from ``(player, card, history)`` to a mapping from action
            name to probability.  The names at each history are exactly
            :data:`KUHN_ACTION_ORDER`'s.

    Returns:
        A complete positional policy suitable for :func:`kuhn_evaluate`,
        :func:`kuhn_exploitability` or :func:`_kuhn_policy`.

    Raises:
        KeyError: If an information set, or an action name inside a row, is
            missing.
        ValueError: If a row carries an unknown action name, a negative
            probability, or probabilities that do not sum to one.
    """
    result: dict[tuple[object, ...], tuple[float, ...]] = {}
    for history, names in KUHN_ACTION_ORDER.items():
        player = _kuhn_player(history)
        for card in KUHN_CARDS:
            key: tuple[object, ...] = (player, card, history)
            if key not in policy:
                raise KeyError(f"kuhn policy is missing information set {key}")
            row = policy[key]
            unexpected = sorted(set(row) - set(names))
            if unexpected:
                raise ValueError(
                    f"kuhn policy row {key} has unexpected action names "
                    f"{unexpected}; the decision at {history!r} has {names}"
                )
            missing = [name for name in names if name not in row]
            if missing:
                raise KeyError(f"kuhn policy row {key} is missing action names {missing}")
            values = tuple(float(row[name]) for name in names)
            if any(value < 0.0 for value in values):
                raise ValueError(f"kuhn policy row {key} has a negative probability: {values}")
            total = sum(values)
            if abs(total - 1.0) > 1e-9:
                raise ValueError(f"kuhn policy row {key} sums to {total!r}, not 1")
            result[key] = values
    return result


# ---------------------------------------------------------------------------
# Leduc Hold'em
# ---------------------------------------------------------------------------


def _leduc_deals() -> tuple[tuple[str, str, str], ...]:
    """Return the 120 equally likely (card1, card2, board) deals."""
    physical = ["J", "J", "Q", "Q", "K", "K"]
    deals: list[tuple[str, str, str]] = []
    for i, card1 in enumerate(physical):
        for j, card2 in enumerate(physical):
            if i == j:
                continue
            for k, board in enumerate(physical):
                if k in (i, j):
                    continue
                deals.append((card1, card2, board))
    return tuple(deals)


def _leduc_showdown(card1: str, card2: str, board: str, contrib: list[int]) -> float:
    """Return player 1's utility at showdown."""
    pair1 = card1 == board
    pair2 = card2 == board
    if pair1 and not pair2:
        winner = 1
    elif pair2 and not pair1:
        winner = -1
    elif _CARD_RANK[card1] > _CARD_RANK[card2]:
        winner = 1
    elif _CARD_RANK[card2] > _CARD_RANK[card1]:
        winner = -1
    else:
        winner = 0
    if winner > 0:
        return float(contrib[1])
    if winner < 0:
        return -float(contrib[0])
    return 0.0


def _leduc_round_over(history: str, action: str, to_call: int) -> bool:
    """Return whether the betting round ends after ``action``."""
    if action == "f":
        return True
    if action == "c":
        return to_call > 0 or history == "c"
    return False


def _leduc_actions(raises: int, to_call: int) -> tuple[str, ...]:
    """Return the legal action set at a Leduc decision point.

    Folding is only legal when facing a bet; checking and calling share the
    ``"c"`` symbol and raising is capped by :data:`LEDUC_MAX_RAISES`.
    """
    actions: list[str] = []
    if to_call > 0:
        actions.append("f")
    actions.append("c")
    if raises < LEDUC_MAX_RAISES:
        actions.append("r")
    return tuple(actions)


def _leduc_history_state(history: str, round_: int = 1) -> tuple[int, int]:
    """Return ``(raises, to_call)`` after replaying one round's history."""
    contrib = [LEDUC_ANTE, LEDUC_ANTE]
    raises = 0
    for index, action in enumerate(history):
        player = index % 2
        if action == "c":
            contrib[player] = max(contrib)
        else:
            contrib[player] = max(contrib) + _leduc_raise_amount(round_)
            raises += 1
    player = len(history) % 2
    return raises, max(contrib) - contrib[player]


def _leduc_round_states() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Enumerate decision histories and the round-1 paths that reach round 2."""
    decisions: list[str] = []
    paths: list[str] = []
    stack: list[tuple[str, tuple[int, ...], int]] = [("", (LEDUC_ANTE, LEDUC_ANTE), 0)]
    while stack:
        history, contrib, raises = stack.pop()
        player = len(history) % 2
        to_call = max(contrib) - contrib[player]
        decisions.append(history)
        for action in _leduc_actions(raises, to_call):
            if action == "f":
                continue
            new_contrib = list(contrib)
            new_raises = raises
            if action == "c":
                new_contrib[player] = max(new_contrib)
            else:
                new_contrib[player] = max(contrib) + LEDUC_BET
                new_raises += 1
            if _leduc_round_over(history, action, to_call):
                paths.append(history + action)
            else:
                stack.append((history + action, tuple(new_contrib), new_raises))
    return tuple(sorted(decisions)), tuple(sorted(paths))


#: Betting histories at which a player must act, in either round.
_LEDUC_DECISION_HISTORIES: tuple[str, ...]
#: Round-1 histories that end the round without a fold.
_LEDUC_ROUND_TWO_HISTORIES: tuple[str, ...]
_LEDUC_DECISION_HISTORIES, _LEDUC_ROUND_TWO_HISTORIES = _leduc_round_states()

#: ``(round-1 history, 2)`` pairs enumerating every round-2 information set.
_LEDUC_ROUND_TWO_PATHS: Final[tuple[tuple[str, int], ...]] = tuple(
    (path, 2) for path in _LEDUC_ROUND_TWO_HISTORIES
)


def _leduc_cfr(
    card1: str,
    card2: str,
    board: str,
    round_: int,
    path: str,
    history: str,
    contrib: list[int],
    raises: int,
    reach0: float,
    reach1: float,
    frozen: dict[LeducKey, tuple[float, ...]],
    deltas: dict[LeducKey, list[float]],
    strategy_sum: dict[LeducKey, list[float]],
    weight: float,
    update_player: int,
) -> float:
    player = len(history) % 2
    to_call = max(contrib) - contrib[player]
    actions = _leduc_actions(raises, to_call)
    own_card = card1 if player == 0 else card2
    key: LeducKey = (
        player,
        own_card,
        board if round_ == 2 else None,
        round_,
        path,
        history,
    )
    strategy = frozen[key]

    values = [0.0] * len(actions)
    for index, action in enumerate(actions):
        values[index] = _leduc_child(
            card1,
            card2,
            board,
            round_,
            path,
            history,
            contrib,
            raises,
            reach0,
            reach1,
            frozen,
            deltas,
            strategy_sum,
            weight,
            update_player,
            player,
            action,
            strategy[index],
        )

    node_value = sum(strategy[index] * values[index] for index in range(len(actions)))
    if player == update_player:
        if player == 0:
            for index in range(len(actions)):
                deltas[key][index] += reach1 * (values[index] - node_value)
            for index in range(len(actions)):
                strategy_sum[key][index] += weight * reach0 * strategy[index]
        else:
            for index in range(len(actions)):
                deltas[key][index] += reach0 * (node_value - values[index])
            for index in range(len(actions)):
                strategy_sum[key][index] += weight * reach1 * strategy[index]
    return node_value


def _leduc_child(
    card1: str,
    card2: str,
    board: str,
    round_: int,
    path: str,
    history: str,
    contrib: list[int],
    raises: int,
    reach0: float,
    reach1: float,
    frozen: dict[LeducKey, tuple[float, ...]],
    deltas: dict[LeducKey, list[float]],
    strategy_sum: dict[LeducKey, list[float]],
    weight: float,
    update_player: int,
    player: int,
    action: str,
    probability: float,
) -> float:
    new_contrib = list(contrib)
    new_history = history + action
    new_raises = raises
    if action == "f":
        return -float(contrib[0]) if player == 0 else float(contrib[1])
    if action == "c":
        new_contrib[player] = max(new_contrib)
    elif action == "r":
        new_contrib[player] = max(contrib) + _leduc_raise_amount(round_)
        new_raises += 1
    to_call_before = max(contrib) - contrib[player]
    next_reach0 = reach0 * probability if player == 0 else reach0
    next_reach1 = reach1 * probability if player == 1 else reach1
    if not _leduc_round_over(history, action, to_call_before):
        return _leduc_cfr(
            card1,
            card2,
            board,
            round_,
            path,
            new_history,
            new_contrib,
            new_raises,
            next_reach0,
            next_reach1,
            frozen,
            deltas,
            strategy_sum,
            weight,
            update_player,
        )
    if round_ == 1:
        return _leduc_cfr(
            card1,
            card2,
            board,
            2,
            new_history,
            "",
            new_contrib,
            0,
            next_reach0,
            next_reach1,
            frozen,
            deltas,
            strategy_sum,
            weight,
            update_player,
        )
    return _leduc_showdown(card1, card2, board, new_contrib)


def _leduc_average_strategy(
    strategy_sum: dict[LeducKey, list[float]],
) -> dict[LeducKey, tuple[float, ...]]:
    result: dict[LeducKey, tuple[float, ...]] = {}
    for key, sums in strategy_sum.items():
        total = sum(sums)
        if total <= 0.0:
            uniform = 1.0 / len(sums)
            result[key] = tuple(uniform for _ in sums)
        else:
            result[key] = tuple(value / total for value in sums)
    return result


def leduc_solution(iterations: int = 2_000) -> SolverResult:
    """Solve Leduc Hold'em with CFR+ and report the value and exploitability.

    Args:
        iterations: Number of CFR+ iterations over all 120 deals.

    Returns:
        A :class:`SolverResult` with player 1's game value, exploitability, and
        the full average strategy keyed by information set.
    """
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    regrets: dict[LeducKey, list[float]] = {}
    strategy_sum: dict[LeducKey, list[float]] = {}
    for path, round_ in (("", 1), *_LEDUC_ROUND_TWO_PATHS):
        for history in _LEDUC_DECISION_HISTORIES:
            player = len(history) % 2
            raises, to_call = _leduc_history_state(history)
            actions = _leduc_actions(raises, to_call)
            boards = (None,) if round_ == 1 else LEDUC_RANKS
            for own_card in LEDUC_RANKS:
                for board in boards:
                    key: LeducKey = (player, own_card, board, round_, path, history)
                    regrets[key] = [0.0] * len(actions)
                    strategy_sum[key] = [0.0] * len(actions)

    deals = _leduc_deals()
    history_values: list[float] = []
    for iteration in range(1, iterations + 1):
        weight = float(iteration)
        value = 0.0
        # Alternating CFR+ updates; see the note in :func:`kuhn_solution`.
        for update_player in (0, 1):
            frozen = {key: _regret_matching(regret) for key, regret in regrets.items()}
            deltas = {key: [0.0] * len(regret) for key, regret in regrets.items()}
            for card1, card2, board in deals:
                value += _leduc_cfr(
                    card1,
                    card2,
                    board,
                    1,
                    "",
                    "",
                    [LEDUC_ANTE, LEDUC_ANTE],
                    0,
                    1.0,
                    1.0,
                    frozen,
                    deltas,
                    strategy_sum,
                    weight,
                    update_player,
                )
            for key, regret in regrets.items():
                increments = deltas[key]
                for index in range(len(regret)):
                    regret[index] = max(0.0, regret[index] + increments[index])
        history_values.append(value / (2 * len(deals)))

    average = _leduc_average_strategy(strategy_sum)
    flattened: dict[tuple[object, ...], tuple[float, ...]] = {
        tuple(key): value for key, value in average.items()
    }
    game_value = _leduc_profile_value(average)
    br0 = _leduc_best_response(average, 0)  # max u1 against P2
    br1 = _leduc_best_response(average, 1)  # max u2 against P1
    exploitability = (br0 + br1) / 2.0
    return SolverResult(
        iterations=iterations,
        game_value=game_value,
        exploitability=exploitability,
        strategy=flattened,
        history=tuple(history_values),
    )


def _leduc_profile_value(strategy: dict[LeducKey, tuple[float, ...]]) -> float:
    deals = _leduc_deals()
    total = 0.0
    for card1, card2, board in deals:
        total += _leduc_eval(
            card1,
            card2,
            board,
            1,
            "",
            "",
            [LEDUC_ANTE, LEDUC_ANTE],
            0,
            strategy,
        )
    return total / len(deals)


def _leduc_eval(
    card1: str,
    card2: str,
    board: str,
    round_: int,
    path: str,
    history: str,
    contrib: list[int],
    raises: int,
    strategy: dict[LeducKey, tuple[float, ...]],
) -> float:
    player = len(history) % 2
    to_call = max(contrib) - contrib[player]
    actions = _leduc_actions(raises, to_call)
    own_card = card1 if player == 0 else card2
    key: LeducKey = (
        player,
        own_card,
        board if round_ == 2 else None,
        round_,
        path,
        history,
    )
    probabilities = strategy[key]
    total = 0.0
    for index, action in enumerate(actions):
        if probabilities[index] == 0.0:
            continue
        new_contrib = list(contrib)
        new_raises = raises
        if action == "f":
            value = -float(contrib[0]) if player == 0 else float(contrib[1])
        else:
            if action == "c":
                new_contrib[player] = max(new_contrib)
            else:
                new_contrib[player] = max(contrib) + _leduc_raise_amount(round_)
                new_raises += 1
            if not _leduc_round_over(history, action, to_call):
                value = _leduc_eval(
                    card1,
                    card2,
                    board,
                    round_,
                    path,
                    history + action,
                    new_contrib,
                    new_raises,
                    strategy,
                )
            elif round_ == 1:
                value = _leduc_eval(
                    card1,
                    card2,
                    board,
                    2,
                    history + action,
                    "",
                    new_contrib,
                    0,
                    strategy,
                )
            else:
                value = _leduc_showdown(card1, card2, board, new_contrib)
        total += probabilities[index] * value
    return total


def _leduc_best_response(
    strategy: dict[LeducKey, tuple[float, ...]], br_player: int
) -> float:
    """Exact best-response value for ``br_player`` in that player's utility.

    The computation fixes the best responder's own card and recurses over the
    public tree carrying a reach weight for every consistent deal; at the best
    responder's nodes the action maximizing the reach-weighted continuation is
    chosen, which is exact for perfect-recall games.  The recursion evaluates
    player 1's utility, so player 2's result is negated at the end.
    """
    deals = _leduc_deals()
    total = 0.0
    for own_card in LEDUC_RANKS:
        subset = [
            (card1, card2, board)
            for card1, card2, board in deals
            if (card1 if br_player == 0 else card2) == own_card
        ]
        weight_each = 1.0 / len(deals)
        weights = [weight_each for _ in subset]
        value = _leduc_br_recursion(
            subset, weights, 1, "", "", [LEDUC_ANTE, LEDUC_ANTE], 0, br_player, strategy
        )
        total += value
    return total if br_player == 0 else -total


def _leduc_br_recursion(
    deals: list[tuple[str, str, str]],
    weights: list[float],
    round_: int,
    path: str,
    history: str,
    contrib: list[int],
    raises: int,
    br_player: int,
    strategy: dict[LeducKey, tuple[float, ...]],
) -> float:
    player = len(history) % 2
    if player != br_player:
        return _leduc_br_opponent_node(
            deals, weights, round_, path, history, contrib, raises, br_player, strategy
        )
    # Best responder node: maximize the reach-weighted value in the best
    # responder's own utility (player 1's utility is negated for player 2).
    to_call = max(contrib) - contrib[player]
    actions = _leduc_actions(raises, to_call)
    sign = 1.0 if br_player == 0 else -1.0
    best = float("-inf")
    best_utility = float("-inf")
    for action in actions:
        value = _leduc_br_apply(
            deals,
            weights,
            round_,
            path,
            history,
            contrib,
            raises,
            br_player,
            strategy,
            player,
            action,
        )
        utility = sign * value
        if utility > best_utility:
            best_utility = utility
            best = value
    return best


def _leduc_br_opponent_node(
    deals: list[tuple[str, str, str]],
    weights: list[float],
    round_: int,
    path: str,
    history: str,
    contrib: list[int],
    raises: int,
    br_player: int,
    strategy: dict[LeducKey, tuple[float, ...]],
) -> float:
    player = len(history) % 2
    to_call = max(contrib) - contrib[player]
    actions = _leduc_actions(raises, to_call)
    total = 0.0
    for action in actions:
        child_weights = list(weights)
        action_index = actions.index(action)
        for index, (card1, card2, board) in enumerate(deals):
            own_card = card2 if br_player == 0 else card1
            key: LeducKey = (
                player,
                own_card,
                board if round_ == 2 else None,
                round_,
                path,
                history,
            )
            probabilities = strategy[key]
            child_weights[index] *= probabilities[action_index]
        if not any(child_weights):
            continue
        total += _leduc_br_apply(
            deals,
            child_weights,
            round_,
            path,
            history,
            contrib,
            raises,
            br_player,
            strategy,
            player,
            action,
        )
    return total


def _leduc_br_apply(
    deals: list[tuple[str, str, str]],
    weights: list[float],
    round_: int,
    path: str,
    history: str,
    contrib: list[int],
    raises: int,
    br_player: int,
    strategy: dict[LeducKey, tuple[float, ...]],
    player: int,
    action: str,
) -> float:
    new_contrib = list(contrib)
    new_raises = raises
    to_call = max(contrib) - contrib[player]
    if action == "f":
        if player == 0:
            return -float(contrib[0]) * sum(weights)
        return float(contrib[1]) * sum(weights)
    if action == "c":
        new_contrib[player] = max(new_contrib)
    else:
        new_contrib[player] = max(contrib) + _leduc_raise_amount(round_)
        new_raises += 1
    if not _leduc_round_over(history, action, to_call):
        return _leduc_br_recursion(
            deals,
            weights,
            round_,
            path,
            history + action,
            new_contrib,
            new_raises,
            br_player,
            strategy,
        )
    if round_ == 1:
        # The board becomes public: split the deals by board and recurse.
        total = 0.0
        for board_value in LEDUC_RANKS:
            subset = [deal for deal in deals if deal[2] == board_value]
            subset_weights = [
                weight
                for deal, weight in zip(deals, weights, strict=True)
                if deal[2] == board_value
            ]
            if not any(subset_weights):
                continue
            total += _leduc_br_recursion(
                subset,
                subset_weights,
                2,
                history + action,
                "",
                new_contrib,
                0,
                br_player,
                strategy,
            )
        return total
    # Showdown.
    total = 0.0
    for index, (card1, card2, board) in enumerate(deals):
        total += weights[index] * _leduc_showdown(card1, card2, board, new_contrib)
    return total


__all__ = [
    "KUHN_ACTIONS",
    "KUHN_ACTION_ORDER",
    "KUHN_CARDS",
    "LEDUC_ANTE",
    "LEDUC_BET",
    "LEDUC_BET_ROUND2",
    "LEDUC_MAX_RAISES",
    "LEDUC_RANKS",
    "KuhnEvaluation",
    "KuhnKey",
    "LeducKey",
    "SolverResult",
    "kuhn_evaluate",
    "kuhn_exploitability",
    "kuhn_policy_from_names",
    "kuhn_solution",
    "leduc_solution",
]
