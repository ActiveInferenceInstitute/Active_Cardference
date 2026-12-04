"""Exact Leduc Hold'em derivation for the declared AIF agent file (handoff §9.3).

The declared model follows handoff §9.3: ``own card (3) x opponent card (3) x
board (4 incl. none) x history``. The history factor is the *public betting
state*, enumerated exactly rather than abstracted away, so the factorised
expected free energy stays the exact expected payoff of a policy.

Rules implemented (the standard Leduc Hold'em of the poker literature, matching
the handoff's catalog entry):

- two players, ante 1 each, one private card each from a six-card deck
  (J, Q, K twice), one public board card revealed before the second betting
  round;
- two betting rounds, bet sizes 2 and 4, at most two bets (raises) per round;
- actions are ``fold``, ``call`` (check or call) and ``raise`` (bet or raise);
- showdown: pairing the board beats a non-pair, otherwise the higher rank wins,
  and equal ranks split the pot.

Declared abstraction (documented in the agent file and in ``metadata``):

- ``shoe="infinite"``: private cards and the board are drawn independently and
  uniformly from ``(J, Q, K)``, so the opponent card and the board stay
  independent of the focal card and of each other. That is what makes the
  mean-field expected free energy the exact expected payoff; the without-
  replacement ``leduc6`` deck is declared by the document but not yet derived
  (the finite-deck variant needs a joint factor over the two hidden cards, which
  a later milestone owns).
- the opponent policy is a fixed distribution over the legal actions at each
  public state (handoff §10.6 "fixed opponent model"). A policy may be
  card-dependent in the game but not in the declared ``B``, because ``B`` has no
  card axis for the opponent factor.

Every table below is generated, not hand-written: the public state machine is
enumerated from the betting sequences, and the tensors are filled from it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from gnn_cards.aif.derive_ab import ModelDims
from gnn_cards.aif.model import DerivedModel, FloatArray

LEDUC_RANKS: Final[tuple[str, ...]] = ("J", "Q", "K")
LEDUC_ANTE: Final[int] = 1
LEDUC_BET_SIZES: Final[tuple[int, int]] = (2, 4)
LEDUC_MAX_RAISES: Final[int] = 2

LEDUC_ACTIONS: Final[tuple[str, ...]] = ("fold", "call", "raise")
LEDUC_ACTION_OBSERVATIONS: Final[tuple[str, ...]] = ("none", "fold", "call", "raise")
LEDUC_BOARD_OBSERVATIONS: Final[tuple[str, ...]] = ("none", "J", "Q", "K")
LEDUC_OUTCOME_LABELS: Final[tuple[str, ...]] = (
    "ongoing",
    "split",
    "neutral",
    "-1",
    "1",
    "-3",
    "3",
    "-5",
    "5",
    "-7",
    "7",
    "-9",
    "9",
    "-11",
    "11",
    "-13",
    "13",
)
LEDUC_PAYOFFS: Final[FloatArray] = np.asarray(
    [
        0.0,
        0.0,
        0.0,
        -1.0,
        1.0,
        -3.0,
        3.0,
        -5.0,
        5.0,
        -7.0,
        7.0,
        -9.0,
        9.0,
        -11.0,
        11.0,
        -13.0,
        13.0,
    ],
    dtype=np.float64,
)

_FOLD: Final = 0
_CALL: Final = 1
_RAISE: Final = 2

_ACTION_OBSERVATION_NONE: Final = 0
_ACTION_OBSERVATION_FOLD: Final = 1
_ACTION_OBSERVATION_CALL: Final = 2
_ACTION_OBSERVATION_RAISE: Final = 3

_BOARD_NONE: Final = 0

_OUTCOME_ONGOING: Final = 0
_OUTCOME_SPLIT: Final = 1
_OUTCOME_NEUTRAL: Final = 2

# Payoff value -> outcome index, for the paid-out values only: zero is the split
# outcome while the game is live and the neutral outcome once it has been paid.
_PAYOFF_OUTCOME: Final[dict[int, int]] = {
    int(value): index
    for index, value in enumerate(LEDUC_PAYOFFS.tolist())
    if index not in (_OUTCOME_ONGOING, _OUTCOME_SPLIT, _OUTCOME_NEUTRAL)
}

# The betting sequences inside one round. The player to act at a sequence is
# implied by its length (the round starts with seat 0 and players alternate).
_ROUND_SEQUENCES: Final[tuple[str, ...]] = ("", "c", "r", "cr", "rr", "crr")


@dataclass(frozen=True, slots=True)
class LeducState:
    """One public state of the Leduc betting machine."""

    name: str
    round: int
    actor: int
    entry: int
    contributions: tuple[int, int]
    history: str
    kind: Literal["decision", "fold", "transition", "showdown", "paid"]
    folder: int = -1
    pot: int = 0


def _sequence_contributions(sequence: str, entry: int, bet: int) -> tuple[int, int]:
    """Chips committed by each seat after ``sequence``, starting from ``entry`` each."""

    contributions = [entry, entry]
    for index, step in enumerate(sequence):
        if step == "r":
            actor = index % 2
            contributions[actor] = max(contributions) + bet
    return contributions[0], contributions[1]


def _sequence_completes(sequence: str) -> bool:
    """Whether a call at ``sequence`` closes the betting round."""

    return sequence.endswith("r") or sequence == "c"


def _sequence_raises(sequence: str) -> int:
    return sequence.count("r")


def _build_states() -> tuple[LeducState, ...]:
    """Enumerate the public betting machine exactly."""

    states: list[LeducState] = []
    decisions: dict[tuple[int, int, str], LeducState] = {}

    def decision(round_no: int, entry: int, sequence: str) -> LeducState:
        key = (round_no, entry, sequence)
        if key in decisions:
            return decisions[key]
        bet = LEDUC_BET_SIZES[round_no - 1]
        contributions = _sequence_contributions(sequence, entry, bet)
        suffix = "" if round_no == 1 else f"@{entry}"
        state = LeducState(
            name=f"r{round_no}{suffix}:{sequence or 'start'}",
            round=round_no,
            actor=len(sequence) % 2,
            entry=entry,
            contributions=contributions,
            history=sequence,
            kind="decision",
        )
        decisions[key] = state
        states.append(state)
        if contributions[0] != contributions[1]:
            folder = state.actor
            states.append(
                LeducState(
                    name=f"{state.name}|fold",
                    round=round_no,
                    actor=-1,
                    entry=entry,
                    contributions=contributions,
                    history=sequence,
                    kind="fold",
                    folder=folder,
                    pot=contributions[folder],
                )
            )
        return state

    def completed_pot(round_no: int, entry: int, sequence: str) -> int:
        bet = LEDUC_BET_SIZES[round_no - 1]
        return max(_sequence_contributions(sequence, entry, bet))

    def completed_sequences(round_no: int) -> tuple[str, ...]:
        return tuple(sequence for sequence in _ROUND_SEQUENCES if _sequence_completes(sequence))

    round_one_pots = tuple(
        sorted({completed_pot(1, LEDUC_ANTE, s) for s in completed_sequences(1)})
    )
    round_two_pots = tuple(
        sorted(
            {
                completed_pot(2, entry, sequence)
                for entry in round_one_pots
                for sequence in completed_sequences(2)
            }
        )
    )

    for sequence in _ROUND_SEQUENCES:
        decision(1, LEDUC_ANTE, sequence)
    for pot in round_one_pots:
        states.append(
            LeducState(
                name=f"r1->r2@{pot}",
                round=0,
                actor=-1,
                entry=pot,
                contributions=(pot, pot),
                history="",
                kind="transition",
                pot=pot,
            )
        )
    for entry in round_one_pots:
        for sequence in _ROUND_SEQUENCES:
            decision(2, entry, sequence)
    for pot in round_two_pots:
        states.append(
            LeducState(
                name=f"showdown@{pot}",
                round=0,
                actor=-1,
                entry=pot,
                contributions=(pot, pot),
                history="",
                kind="showdown",
                pot=pot,
            )
        )
    # Once a terminal has reported its payoff the round is over; the absorbing
    # "paid" state is what keeps the payoff from being observed again.
    states.append(
        LeducState(
            name="paid",
            round=0,
            actor=-1,
            entry=0,
            contributions=(0, 0),
            history="",
            kind="paid",
        )
    )
    return tuple(states)


LEDUC_STATES: Final[tuple[LeducState, ...]] = _build_states()
LEDUC_NODE_NAMES: Final[tuple[str, ...]] = tuple(state.name for state in LEDUC_STATES)
LEDUC_NODE_INDEX: Final[dict[str, int]] = {
    state.name: index for index, state in enumerate(LEDUC_STATES)
}
LEDUC_START: Final[int] = LEDUC_NODE_INDEX["r1:start"]

LEDUC_DIMS: Final[ModelDims] = ModelDims(
    factor_names=("s_f0", "s_f1", "s_f2", "s_f3"),
    factor_dims=(
        len(LEDUC_RANKS),
        len(LEDUC_RANKS),
        len(LEDUC_BOARD_OBSERVATIONS),
        len(LEDUC_STATES),
    ),
    modality_names=("o_m0", "o_m1", "o_m2", "o_m3"),
    modality_dims=(
        len(LEDUC_RANKS),
        len(LEDUC_ACTION_OBSERVATIONS),
        len(LEDUC_BOARD_OBSERVATIONS),
        len(LEDUC_OUTCOME_LABELS),
    ),
    control_names=("u_c0", "u_c1", "u_c2", "u_c3"),
    control_dims=(1, 1, 1, len(LEDUC_ACTIONS)),
)


def _legal_actions(state: LeducState) -> tuple[bool, bool, bool]:
    """``(fold, call, raise)`` legality at ``state``."""

    if state.kind != "decision":
        return (False, False, False)
    facing_bet = state.contributions[0] != state.contributions[1]
    return (facing_bet, True, _sequence_raises(state.history) < LEDUC_MAX_RAISES)


def _decision_index(round_no: int, entry: int, sequence: str) -> int:
    suffix = "" if round_no == 1 else f"@{entry}"
    return LEDUC_NODE_INDEX[f"r{round_no}{suffix}:{sequence or 'start'}"]


def _call_target(state: LeducState) -> int:
    """State reached when the player to act calls or checks."""

    if _sequence_completes(state.history):
        bet = LEDUC_BET_SIZES[state.round - 1]
        pot = max(_sequence_contributions(state.history, state.entry, bet))
        if state.round == 1:
            return LEDUC_NODE_INDEX[f"r1->r2@{pot}"]
        return LEDUC_NODE_INDEX[f"showdown@{pot}"]
    return _decision_index(state.round, state.entry, "c")


def _raise_target(state: LeducState) -> int:
    return _decision_index(state.round, state.entry, f"{state.history}r")


def _transition_target(state: LeducState, action: int) -> int:
    """Target public state for ``action`` at ``state`` with the focal player acting.

    An action that is illegal at the state is a placeholder self-loop, matching
    the Kuhn derivation: no legal policy can select it, and the pair is listed in
    ``metadata["placeholder_actions"]``. A terminal pays its payoff when it is
    entered and hands over to the absorbing ``paid`` state on the next step, so
    the payoff is observed exactly once.
    """

    index = LEDUC_NODE_INDEX[state.name]
    if state.kind in ("fold", "showdown"):
        return LEDUC_NODE_INDEX["paid"]
    if state.kind == "paid":
        return index
    if state.kind == "transition":
        return _decision_index(2, state.entry, "")
    if not _legal_actions(state)[action]:
        return index
    if action == _FOLD:
        return LEDUC_NODE_INDEX[f"{state.name}|fold"]
    if action == _CALL:
        return _call_target(state)
    return _raise_target(state)


@dataclass(frozen=True, slots=True)
class LeducOpponentPolicy:
    """Fixed opponent policy: one action distribution per public state.

    Rows are ``(fold, call, raise)``. Rows for states where the opponent does not
    act are unused; all rows are masked to the legal actions and renormalized by
    the derivation, so :meth:`always_raise` raises whenever raising is legal and
    calls otherwise.
    """

    name: str
    action_probabilities: FloatArray

    def __post_init__(self) -> None:
        table = np.asarray(self.action_probabilities, dtype=np.float64)
        if table.shape != (len(LEDUC_STATES), len(LEDUC_ACTIONS)):
            raise ValueError(
                f"action_probabilities must have shape ({len(LEDUC_STATES)}, "
                f"{len(LEDUC_ACTIONS)}), got {table.shape}"
            )
        if np.any(table < 0.0) or np.any(table > 1.0):
            raise ValueError("action probabilities must lie in [0, 1]")
        if not np.allclose(table.sum(axis=1), 1.0):
            raise ValueError("every policy row must sum to one")
        object.__setattr__(self, "action_probabilities", table)

    @classmethod
    def always_call(cls) -> LeducOpponentPolicy:
        return cls(name="always_call", action_probabilities=_preset_rows(call=True))

    @classmethod
    def always_raise(cls) -> LeducOpponentPolicy:
        return cls(name="always_raise", action_probabilities=_preset_rows(raise_=True))

    @classmethod
    def folds_facing_a_bet(cls) -> LeducOpponentPolicy:
        return cls(
            name="folds_facing_a_bet", action_probabilities=_preset_rows(fold_facing_bet=True)
        )

    @classmethod
    def uniform(cls) -> LeducOpponentPolicy:
        return cls(name="uniform", action_probabilities=_preset_rows(uniform=True))

    @classmethod
    def from_table(cls, table: Sequence[Sequence[float]], *, name: str) -> LeducOpponentPolicy:
        return cls(name=name, action_probabilities=np.asarray(table, dtype=np.float64))


def _preset_rows(
    *,
    call: bool = False,
    raise_: bool = False,
    fold_facing_bet: bool = False,
    uniform: bool = False,
) -> FloatArray:
    """Deterministic policy rows over the legal actions at every public state."""

    table = np.zeros((len(LEDUC_STATES), len(LEDUC_ACTIONS)), dtype=np.float64)
    for index, state in enumerate(LEDUC_STATES):
        legal = _legal_actions(state)
        weights = np.asarray(legal, dtype=np.float64)
        if float(weights.sum()) <= 0.0:
            # Rows for states where the opponent does not act are unused, but they
            # still have to be distributions.
            table[index, _CALL] = 1.0
        elif uniform:
            table[index] = weights / float(weights.sum())
        elif fold_facing_bet and legal[_FOLD]:
            table[index, _FOLD] = 1.0
        elif raise_ and legal[_RAISE]:
            table[index, _RAISE] = 1.0
        else:
            table[index, _CALL] = 1.0
    return table


LEDUC_POLICY_NAMES: Final[tuple[str, ...]] = (
    "always_call",
    "always_raise",
    "folds_facing_a_bet",
    "uniform",
)


def resolve_leduc_policy(candidate: object) -> LeducOpponentPolicy:
    """Opponent policy from a name, an instance, or ``None`` (defaults to calling)."""
    if candidate is None:
        return LeducOpponentPolicy.always_call()
    if isinstance(candidate, LeducOpponentPolicy):
        return candidate
    if isinstance(candidate, str):
        factories = {
            "always_call": LeducOpponentPolicy.always_call,
            "always_raise": LeducOpponentPolicy.always_raise,
            "folds_facing_a_bet": LeducOpponentPolicy.folds_facing_a_bet,
            "uniform": LeducOpponentPolicy.uniform,
        }
        if candidate not in factories:
            raise ValueError(
                f"unknown opponent policy {candidate!r}; expected one of {sorted(factories)}"
            )
        return factories[candidate]()
    raise TypeError(
        f"opponent policy must be a LeducOpponentPolicy or one of {list(LEDUC_POLICY_NAMES)}"
    )


def opponent_action_probabilities(
    policy: LeducOpponentPolicy, node_index: int
) -> FloatArray:
    """Legal-action distribution of the opponent at public state ``node_index``."""

    row = np.asarray(policy.action_probabilities[node_index], dtype=np.float64).copy()
    for action, allowed in enumerate(_legal_actions(LEDUC_STATES[node_index])):
        if not allowed:
            row[action] = 0.0
    total = float(row.sum())
    if total <= 0.0:
        raise ValueError(
            f"opponent policy {policy.name!r} places no mass on a legal action at "
            f"{LEDUC_STATES[node_index].name}"
        )
    return row / total


def showdown_result(own: int, opponent: int, board: int) -> int:
    """``(+1, 0, -1)`` for the focal seat: a board pair beats a non-pair."""

    own_pair = board != _BOARD_NONE and own == board - 1
    opponent_pair = board != _BOARD_NONE and opponent == board - 1
    if own_pair != opponent_pair:
        return 1 if own_pair else -1
    if own > opponent:
        return 1
    if own < opponent:
        return -1
    return 0


def leduc_model(
    dims: ModelDims,
    *,
    policy: LeducOpponentPolicy,
    beta: float,
    policy_len: int,
) -> DerivedModel:
    """Exact ``A``/``B``/``C``/``D``/``E`` for the declared Leduc agent file."""

    if dims.factor_dims != LEDUC_DIMS.factor_dims or dims.modality_dims != LEDUC_DIMS.modality_dims:
        raise ValueError(f"Leduc expects the declared dims {LEDUC_DIMS}; got {dims}")

    own_dim, opponent_dim, board_dim, node_dim = dims.factor_dims
    actions = dims.control_dims[-1]
    if own_dim != len(LEDUC_RANKS) or opponent_dim != len(LEDUC_RANKS):
        raise ValueError("the declared Leduc card dimensions must be three ranks")
    if node_dim != len(LEDUC_STATES):
        raise ValueError(
            f"the declared Leduc node dimension must be {len(LEDUC_STATES)}, got {node_dim}"
        )
    if actions != len(LEDUC_ACTIONS):
        raise ValueError(f"the declared Leduc action dimension must be 3, got {actions}")

    # Own card and board are read out exactly; the likelihoods ignore other axes.
    a_own = np.eye(own_dim, dtype=np.float64)
    a_board = np.eye(board_dim, dtype=np.float64)

    # Opponent action likelihood: the opponent's action at states where it acts,
    # and nothing new observed everywhere else.
    a_action = np.zeros((len(LEDUC_ACTION_OBSERVATIONS), node_dim), dtype=np.float64)
    for index, state in enumerate(LEDUC_STATES):
        if state.kind == "fold" and state.folder == 1:
            a_action[_ACTION_OBSERVATION_FOLD, index] = 1.0
        elif state.kind == "decision" and state.actor == 1:
            probabilities = opponent_action_probabilities(policy, index)
            a_action[_ACTION_OBSERVATION_FOLD, index] = probabilities[_FOLD]
            a_action[_ACTION_OBSERVATION_CALL, index] = probabilities[_CALL]
            a_action[_ACTION_OBSERVATION_RAISE, index] = probabilities[_RAISE]
        else:
            a_action[_ACTION_OBSERVATION_NONE, index] = 1.0

    # Outcome likelihood: ongoing away from terminals, the paid-out payoff at a
    # fold, and the showdown comparison of the three cards at a showdown.
    a_outcome = np.zeros(
        (len(LEDUC_OUTCOME_LABELS), own_dim, opponent_dim, board_dim, node_dim),
        dtype=np.float64,
    )
    for index, state in enumerate(LEDUC_STATES):
        if state.kind == "fold":
            payoff = -state.pot if state.folder == 0 else state.pot
            a_outcome[_PAYOFF_OUTCOME[payoff], :, :, :, index] = 1.0
        elif state.kind == "showdown":
            for own in range(own_dim):
                for opponent in range(opponent_dim):
                    for board in range(board_dim):
                        result = showdown_result(own, opponent, board)
                        outcome = (
                            _OUTCOME_SPLIT if result == 0 else _PAYOFF_OUTCOME[result * state.pot]
                        )
                        a_outcome[outcome, own, opponent, board, index] = 1.0
        elif state.kind == "paid":
            a_outcome[_OUTCOME_NEUTRAL, :, :, :, index] = 1.0
        else:
            a_outcome[_OUTCOME_ONGOING, :, :, :, index] = 1.0

    # Public-node transitions. A terminal hands over to the absorbing paid state,
    # the round-transition state is inert, the focal player's actions select the
    # target, and while the opponent acts the transition is its policy marginal
    # over the legal actions.
    b_node = np.zeros((node_dim, node_dim, actions), dtype=np.float64)
    for index, state in enumerate(LEDUC_STATES):
        if state.kind in ("fold", "showdown", "paid"):
            b_node[_transition_target(state, _CALL), index, :] = 1.0
            continue
        if state.kind == "transition":
            b_node[_transition_target(state, _CALL), index, :] = 1.0
            continue
        if state.actor == 0:
            for action in range(actions):
                b_node[_transition_target(state, action), index, action] = 1.0
            continue
        probabilities = opponent_action_probabilities(policy, index)
        for action in range(actions):
            for opponent_action in range(actions):
                weight = float(probabilities[opponent_action])
                if weight > 0.0:
                    b_node[_transition_target(state, opponent_action), index, action] += weight

    # The board is hidden through the first betting round, revealed on the round
    # transition, and fixed afterwards. Every node keeps a full transition matrix
    # (the board cannot be un-drawn), so each column stays a distribution.
    b_board = np.zeros((board_dim, board_dim, node_dim, 1), dtype=np.float64)
    for index, state in enumerate(LEDUC_STATES):
        for board in range(board_dim):
            b_board[board, board, index, 0] = 1.0
        if state.kind == "transition":
            b_board[:, _BOARD_NONE, index, 0] = 0.0
            b_board[1:, _BOARD_NONE, index, 0] = 1.0 / len(LEDUC_RANKS)

    # Log-preferences: the payoff value of each outcome observation, scaled by beta.
    preferences = np.zeros((len(LEDUC_OUTCOME_LABELS),), dtype=np.float64)
    for value, index in _PAYOFF_OUTCOME.items():
        preferences[index] = float(value)

    n_policies = int(actions**policy_len)
    return DerivedModel(
        name="leduc_aif_p1",
        factor_names=dims.factor_names,
        factor_dims=dims.factor_dims,
        modality_names=dims.modality_names,
        modality_dims=dims.modality_dims,
        control_names=dims.control_names,
        control_dims=dims.control_dims,
        a_dependencies=((0,), (3,), (2,), (0, 1, 2, 3)),
        b_dependencies=((0,), (1,), (2, 3), (3,)),
        A=(a_own, a_action, a_board, a_outcome),
        B=(_static_transition(own_dim), _static_transition(opponent_dim), b_board, b_node),
        C=(
            np.zeros(own_dim, dtype=np.float64),
            np.zeros(len(LEDUC_ACTION_OBSERVATIONS), dtype=np.float64),
            np.zeros(board_dim, dtype=np.float64),
            beta * preferences,
        ),
        D=(
            np.full(own_dim, 1.0 / own_dim, dtype=np.float64),
            np.full(opponent_dim, 1.0 / opponent_dim, dtype=np.float64),
            _one_hot(board_dim, _BOARD_NONE),
            _one_hot(node_dim, LEDUC_START),
        ),
        E=np.full(n_policies, 1.0 / n_policies, dtype=np.float64),
        policy_len=policy_len,
        metadata={
            "game": "leduc",
            "seat": 0,
            "opponent_policy": policy.name,
            "ranks": LEDUC_RANKS,
            "node_names": LEDUC_NODE_NAMES,
            "node_kinds": tuple(state.kind for state in LEDUC_STATES),
            "action_names": LEDUC_ACTIONS,
            "action_observations": LEDUC_ACTION_OBSERVATIONS,
            "board_observations": LEDUC_BOARD_OBSERVATIONS,
            "outcome_labels": LEDUC_OUTCOME_LABELS,
            "payoffs": tuple(float(value) for value in LEDUC_PAYOFFS),
            "bet_sizes": LEDUC_BET_SIZES,
            "max_raises": LEDUC_MAX_RAISES,
            "rules": (
                "ante 1, bets 2/4, at most two bets per round, board pair beats a "
                "high card, equal ranks split"
            ),
            "shoe": "infinite",
            "simplifications": (
                "cards drawn independently and uniformly from J/Q/K (no without-replacement "
                "conditioning; the six-card leduc6 deck is declared by the document but its "
                "joint over the two hidden cards is a later milestone); the opponent policy "
                "is fixed per public state and card-independent in B"
            ),
            "inert_control_nodes": tuple(
                index
                for index, state in enumerate(LEDUC_STATES)
                if state.kind != "decision" or state.actor != 0
            ),
            "placeholder_actions": tuple(
                (index, action)
                for index, state in enumerate(LEDUC_STATES)
                if state.kind == "decision" and state.actor == 0
                for action in range(actions)
                if not _legal_actions(state)[action]
            ),
        },
    )


# Local copies of two tiny helpers: ``derive_ab`` imports this module lazily (its
# ``derive_model`` dispatch), so importing the shared versions back from it would
# create a cycle at import time.
def _one_hot(size: int, index: int) -> FloatArray:
    vector = np.zeros(size, dtype=np.float64)
    vector[index] = 1.0
    return vector


def _static_transition(dim: int) -> FloatArray:
    matrix = np.zeros((dim, dim, 1), dtype=np.float64)
    matrix[np.arange(dim), np.arange(dim), 0] = 1.0
    return matrix
