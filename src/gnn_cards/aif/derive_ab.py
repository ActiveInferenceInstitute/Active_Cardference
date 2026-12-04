"""Exact derivation of A/B/C/D from deck combinatorics (handoff §9, §10.5).

Two games are derived today:

- **Kuhn poker, first-to-act seat** (``"kuhn"``): the model declared by
  ``specs/kuhn_aif_p1.gnn.md``. Two hidden card factors plus a six-state betting
  node; the focal player's opponent follows a fixed
  :class:`KuhnOpponentPolicy`. The declared six-state node space conflates the
  two fold directions and the two showdown pot sizes (the state does not record
  who folded or whether the pot was raised), so the derived likelihoods at the
  terminal nodes are the policy-conditional marginals of the outcome given the
  coarse state: exact given the declared state space and the opponent policy,
  recomputed whenever that policy changes.
- **Blackjack, single seat** (``"blackjack"``): a four-factor model over the
  player's hand (hard/soft totals plus bust), the dealer upcard, the dealer's
  final total and the settlement phase, with ``hit``/``stand`` control.
  Transitions are exact under an infinite-deck shoe (or a peeked shoe where the
  next card and the dealer's final total are known), the dealer plays out under
  a stand-on-all-17s rule, and payoffs are even money with no natural bonus,
  double, split, insurance or surrender.

Both derivations are pure functions of the declared dimensions and the game
parameters: no sampling, no network, no global state.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import numpy.typing as npt

from gnn_cards.aif.model import DerivedModel, FloatArray
from gnn_cards.api import GameSpec

InitialPriorHook = Callable[[Sequence[int]], tuple[FloatArray, ...]]

DerivationMethod = Literal["exact", "mc"]

# --------------------------------------------------------------------------- #
# Declared structure
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ModelDims:
    """Declared factor/modality/control names and dimensions.

    A GNN document declares these names and shapes; the derivation fills them
    with exact tensors. Names are carried through to receipts, dimensions drive
    every tensor.
    """

    factor_names: tuple[str, ...]
    factor_dims: tuple[int, ...]
    modality_names: tuple[str, ...]
    modality_dims: tuple[int, ...]
    control_names: tuple[str, ...]
    control_dims: tuple[int, ...]

    def __post_init__(self) -> None:
        n = len(self.factor_dims)
        if not (len(self.factor_names) == len(self.control_names) == len(self.control_dims) == n):
            raise ValueError("one control per hidden-state factor is required")
        if len(self.modality_names) != len(self.modality_dims):
            raise ValueError("modality names and dimensions must align")

    def with_compatible(self, other: ModelDims | None) -> ModelDims:
        """Merge declared names with a template, keeping template dimensions.

        The template fixes the structure (factor/modality/control counts and
        dimensions); the declared names win when the counts agree, so a GNN
        document can name the same structure differently.
        """

        if other is None:
            return self
        if other.factor_dims != self.factor_dims or other.modality_dims != self.modality_dims:
            raise ValueError(
                f"declared dims {other.factor_dims}/{other.modality_dims} do not match "
                f"template {self.factor_dims}/{self.modality_dims}"
            )
        return other


KUHN_DIMS: Final[ModelDims] = ModelDims(
    factor_names=("s_f0", "s_f1", "s_f2"),
    factor_dims=(3, 3, 6),
    modality_names=("o_m0", "o_m1", "o_m2"),
    modality_dims=(3, 3, 5),
    control_names=("u_c0", "u_c1", "u_c2"),
    control_dims=(1, 1, 2),
)

BLACKJACK_DIMS: Final[ModelDims] = ModelDims(
    factor_names=("s_f0", "s_f1", "s_f2", "s_f3"),
    # hand (hard 4..21, soft 12..21, bust, settled), upcard, dealer
    # (not_played, 17..21, bust, settled), phase (playing, settling, reported)
    factor_dims=(30, 10, 8, 3),
    modality_names=("o_m0", "o_m1", "o_m2"),
    modality_dims=(30, 10, 5),
    control_names=("u_c0", "u_c1", "u_c2", "u_c3"),
    control_dims=(2, 1, 2, 2),
)

KUHN_ACTION_NAMES: Final[tuple[str, ...]] = ("pass", "bet")
BLACKJACK_ACTION_NAMES: Final[tuple[str, ...]] = ("hit", "stand")

# War is the one catalog game with no decision problem at all: both players' top
# cards are revealed together, the battle outcome is a deterministic function of
# the deal, and nothing about the opponent's future draws is inferable from a
# private signal. The suite keeps it as an engine and RNG control (handoff §11.6)
# and documents it as a non-model rather than filling a template with structure
# that would not carry any decision content.
WAR_NON_MODEL_REASON: Final[str] = (
    "war has no decisions: both players' top cards are revealed together and the battle "
    "outcome is a deterministic function of the deal, so there is no action to choose and "
    "no private state to infer. War is the suite's engine/RNG control (handoff §11.6), not "
    "an inference target; see src/gnn_cards/gnn/templates/README.md. No agent model is "
    "derived for it, by design."
)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #


def _one_hot(size: int, index: int) -> FloatArray:
    vector = np.zeros(size, dtype=np.float64)
    vector[index] = 1.0
    return vector


def _observed_index(observation: Any) -> int:
    """Observation entry as a state index.

    Renderers may pass the raw index or the encoded one-hot vector, so accept
    both: a scalar is the index, a vector is read with ``argmax`` (an
    unobserved modality is a flat vector and is not accepted here).
    """

    array = np.asarray(observation, dtype=np.float64)
    if array.ndim == 0:
        return int(array)
    if array.size == 0:
        raise ValueError("empty observation entry")
    index = int(np.argmax(array))
    if float(array.reshape(-1)[index]) <= 0.0:
        raise ValueError("observation entry has no mass")
    return index


def _static_transition(dim: int) -> FloatArray:
    """Identity transition for a factor that does not move.

    A factor with no parents cannot express "stay put" (a parent-less ``B`` is a
    single distribution over next states, not a matrix), so static factors carry
    a self-dependency and use the identity matrix.
    """

    matrix = np.zeros((dim, dim, 1), dtype=np.float64)
    matrix[np.arange(dim), np.arange(dim), 0] = 1.0
    return matrix


# --------------------------------------------------------------------------- #
# Kuhn poker
# --------------------------------------------------------------------------- #

KUHN_NODE_NAMES: Final[tuple[str, ...]] = (
    "start",
    "p1_check",
    "p1_bet",
    "p2_bet_after_check",
    "terminal_fold",
    "terminal_showdown",
)
KUHN_ACTION_OBSERVATIONS: Final[tuple[str, ...]] = ("none", "pass", "bet")
KUHN_OUTCOME_VALUES: Final[tuple[float, ...]] = (0.0, -2.0, -1.0, 1.0, 2.0)
KUHN_CARD_LABELS: Final[tuple[str, ...]] = ("J", "Q", "K")

_START: Final = 0
_P1_CHECK: Final = 1
_P1_BET: Final = 2
_P2_AFTER_CHECK: Final = 3
_TERMINAL_FOLD: Final = 4
_TERMINAL_SHOWDOWN: Final = 5

_OUTCOME_ONGOING: Final = 0
_OUTCOME_LOSE_BIG: Final = 1
_OUTCOME_LOSE_SMALL: Final = 2
_OUTCOME_WIN_SMALL: Final = 3
_OUTCOME_WIN_BIG: Final = 4

# The focal player never folds facing a bet in this model: the declared state
# space cannot represent a focal fold without conflating it with the opponent
# fold. The (node, action) pair is marked illegal and its transition is a
# placeholder self-loop that no legal policy can select.
KUHN_ILLEGAL_ACTIONS: Final[tuple[tuple[int, int], ...]] = ((_P2_AFTER_CHECK, 0),)


@dataclass(frozen=True, slots=True)
class KuhnOpponentPolicy:
    """Opponent aggression probabilities, indexed by card.

    ``bet_probabilities[node, card]`` is the probability that the opponent takes
    the aggressive action (bet after the focal player's check for node 0, call
    the focal player's bet for node 1) holding ``card`` in ``("J", "Q", "K")``
    order, matching the ``kuhn3`` declaration order.
    """

    name: str
    bet_probabilities: FloatArray

    def __post_init__(self) -> None:
        table = np.asarray(self.bet_probabilities, dtype=np.float64)
        if table.shape != (2, 3):
            raise ValueError(f"bet_probabilities must have shape (2, 3), got {table.shape}")
        if np.any(table < 0.0) or np.any(table > 1.0):
            raise ValueError("bet probabilities must lie in [0, 1]")
        object.__setattr__(self, "bet_probabilities", table)

    @classmethod
    def always_call(cls) -> KuhnOpponentPolicy:
        return cls(name="always_call", bet_probabilities=np.ones((2, 3)))

    @classmethod
    def always_fold(cls) -> KuhnOpponentPolicy:
        return cls(name="always_fold", bet_probabilities=np.zeros((2, 3)))

    @classmethod
    def uniform(cls) -> KuhnOpponentPolicy:
        return cls(name="uniform", bet_probabilities=np.full((2, 3), 0.5))

    @classmethod
    def from_table(cls, table: Sequence[Sequence[float]], *, name: str) -> KuhnOpponentPolicy:
        return cls(name=name, bet_probabilities=np.asarray(table, dtype=np.float64))

    @classmethod
    def canonical_equilibrium(cls) -> KuhnOpponentPolicy:
        """The Kuhn equilibrium opponent from the focal player's perspective.

        Player 2 bets after a check with probability 1/3 holding J, always with
        K and never with Q; facing a bet, J always folds, Q calls with
        probability 1/3 and K always calls.
        """

        table = np.array(
            [
                [1.0 / 3.0, 0.0, 1.0],
                [0.0, 1.0 / 3.0, 1.0],
            ],
            dtype=np.float64,
        )
        return cls(name="canonical_equilibrium", bet_probabilities=table)

    def marginal_aggression(self, node: int) -> float:
        """Card-marginal aggression probability under the uniform card prior."""

        return float(self.bet_probabilities[node].mean())


def _kuhn_model(
    dims: ModelDims,
    *,
    policy: KuhnOpponentPolicy,
    beta: float,
    policy_len: int = 1,
) -> DerivedModel:
    if dims.factor_dims != KUHN_DIMS.factor_dims or dims.modality_dims != KUHN_DIMS.modality_dims:
        raise ValueError(f"Kuhn expects the declared dims {KUHN_DIMS}; got {dims}")
    n0, n1, n2 = dims.factor_dims
    n_action_obs = dims.modality_dims[1]
    n_outcome = dims.modality_dims[2]

    cards = np.arange(n0)
    # Own-card read-out, declared over all three factors for generality: the
    # likelihood is constant along the opponent-card and betting-node axes.
    a_own = np.zeros((n0, n0, 1, 1), dtype=np.float64)
    a_own[np.arange(n0), np.arange(n0), 0, 0] = 1.0
    a_own = np.broadcast_to(a_own, (n0, n0, n1, n2)).copy()

    # Opponent-action likelihood: the last observed opponent action at the
    # coarse node, with the conflated terminals marginalized over the path.
    raise_after_check = policy.bet_probabilities[0]  # shape (n1,)
    call_after_bet = policy.bet_probabilities[1]  # shape (n1,)
    no_bet_weight = 1.0 - raise_after_check  # check-check showdown
    bet_weight = raise_after_check + call_after_bet  # bet-call or check-raise-call
    total_weight = no_bet_weight + bet_weight

    a_action = np.zeros((n_action_obs, n0, n1, n2), dtype=np.float64)
    a_action[0, :, :, :3] = 1.0  # nothing new observed while betting continues
    a_action[2, :, :, _P2_AFTER_CHECK] = 1.0  # the opponent bet after a check
    a_action[1, :, :, _TERMINAL_FOLD] = 1.0  # the opponent folded
    a_action[1, :, :, _TERMINAL_SHOWDOWN] = no_bet_weight / total_weight
    a_action[2, :, :, _TERMINAL_SHOWDOWN] = bet_weight / total_weight

    # Outcome likelihood: ongoing until a terminal, then the policy-conditional
    # marginal of the payoff given the coarse node.
    a_outcome = np.zeros((n_outcome, n0, n1, n2), dtype=np.float64)
    a_outcome[_OUTCOME_ONGOING, :, :, :4] = 1.0
    a_outcome[_OUTCOME_WIN_SMALL, :, :, _TERMINAL_FOLD] = 1.0  # the opponent folded
    better = (cards[:, None] > cards[None, :]).astype(np.float64)
    weight = np.broadcast_to(total_weight[None, :], (n0, n1))
    a_outcome[_OUTCOME_WIN_SMALL, :, :, _TERMINAL_SHOWDOWN] = (
        no_bet_weight[None, :] * better / weight
    )
    a_outcome[_OUTCOME_WIN_BIG, :, :, _TERMINAL_SHOWDOWN] = (
        bet_weight[None, :] * better / weight
    )
    a_outcome[_OUTCOME_LOSE_SMALL, :, :, _TERMINAL_SHOWDOWN] = (
        no_bet_weight[None, :] * (1.0 - better) / weight
    )
    a_outcome[_OUTCOME_LOSE_BIG, :, :, _TERMINAL_SHOWDOWN] = (
        bet_weight[None, :] * (1.0 - better) / weight
    )

    # Betting-node transitions. The opponent's action probabilities are
    # marginalized over the opponent card under the uniform prior because the
    # declared B_f2 carries no card axis.
    p_bet_after_check = policy.marginal_aggression(0)
    p_call_after_bet = policy.marginal_aggression(1)
    b_node = np.zeros((n2, n2, 2), dtype=np.float64)
    b_node[_P1_CHECK, _START, 0] = 1.0
    b_node[_P1_BET, _START, 1] = 1.0
    for action in (0, 1):
        b_node[_TERMINAL_SHOWDOWN, _P1_CHECK, action] = 1.0 - p_bet_after_check
        b_node[_P2_AFTER_CHECK, _P1_CHECK, action] = p_bet_after_check
        b_node[_TERMINAL_FOLD, _P1_BET, action] = 1.0 - p_call_after_bet
        b_node[_TERMINAL_SHOWDOWN, _P1_BET, action] = p_call_after_bet
        b_node[_TERMINAL_FOLD, _TERMINAL_FOLD, action] = 1.0
        b_node[_TERMINAL_SHOWDOWN, _TERMINAL_SHOWDOWN, action] = 1.0
    b_node[_P2_AFTER_CHECK, _P2_AFTER_CHECK, 0] = 1.0  # illegal placeholder
    b_node[_TERMINAL_SHOWDOWN, _P2_AFTER_CHECK, 1] = 1.0  # call the check-raise

    def initial_prior(observations: Sequence[int]) -> tuple[FloatArray, ...]:
        own_card = _observed_index(observations[0])
        without_replacement = np.ones(n1, dtype=np.float64)
        without_replacement[own_card] = 0.0
        without_replacement /= without_replacement.sum()
        return (_one_hot(n0, own_card), without_replacement, _one_hot(n2, _START))

    return DerivedModel(
        name="kuhn_aif_p1",
        factor_names=dims.factor_names,
        factor_dims=dims.factor_dims,
        modality_names=dims.modality_names,
        modality_dims=dims.modality_dims,
        control_names=dims.control_names,
        control_dims=dims.control_dims,
        a_dependencies=((0, 1, 2), (0, 1, 2), (0, 1, 2)),
        b_dependencies=((0,), (1,), (2,)),
        A=(a_own, a_action, a_outcome),
        B=(_static_transition(n0), _static_transition(n1), b_node),
        C=(
            np.zeros(n0, dtype=np.float64),
            np.zeros(n1, dtype=np.float64),
            beta * np.asarray(KUHN_OUTCOME_VALUES, dtype=np.float64),
        ),
        D=(
            np.full(n0, 1.0 / n0, dtype=np.float64),
            np.full(n1, 1.0 / n1, dtype=np.float64),
            _one_hot(n2, _START),
        ),
        E=np.full(2, 0.5, dtype=np.float64)
        if policy_len == 1
        else np.full(2**policy_len, 2.0**-policy_len, dtype=np.float64),
        policy_len=policy_len,
        metadata={
            "game": "kuhn",
            "seat": 0,
            "card_labels": KUHN_CARD_LABELS,
            "node_names": KUHN_NODE_NAMES,
            "action_observations": KUHN_ACTION_OBSERVATIONS,
            "outcome_values": KUHN_OUTCOME_VALUES,
            "opponent_policy": policy.name,
            "illegal_actions": KUHN_ILLEGAL_ACTIONS,
            "terminal_likelihoods": "policy-conditional marginals over the coarse node",
        },
        initial_prior=initial_prior,
    )


# --------------------------------------------------------------------------- #
# Blackjack
# --------------------------------------------------------------------------- #

BLACKJACK_HARD_TOTALS: Final[tuple[int, ...]] = tuple(range(4, 22))
BLACKJACK_SOFT_TOTALS: Final[tuple[int, ...]] = tuple(range(12, 22))
BLACKJACK_BUST: Final[int] = len(BLACKJACK_HARD_TOTALS) + len(BLACKJACK_SOFT_TOTALS)
BLACKJACK_SETTLED: Final[int] = BLACKJACK_BUST + 1
BLACKJACK_HAND_DIM: Final[int] = BLACKJACK_SETTLED + 1
BLACKJACK_UPCARDS: Final[tuple[int, ...]] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
BLACKJACK_DEALER_STATES: Final[tuple[Any, ...]] = (
    "not_played",
    17,
    18,
    19,
    20,
    21,
    "bust",
    "settled",
)
BLACKJACK_DEALER_SETTLED: Final[int] = len(BLACKJACK_DEALER_STATES) - 1
BLACKJACK_PHASES: Final[tuple[str, ...]] = ("playing", "settling", "reported")
BLACKJACK_OUTCOMES: Final[tuple[str, ...]] = ("ongoing", "win", "lose", "push", "neutral")
BLACKJACK_PAYOFFS: Final[tuple[float, ...]] = (0.0, 1.0, -1.0, 0.0, 0.0)

_CARD_VALUES: Final[tuple[int, ...]] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_CARD_WEIGHTS: Final[FloatArray] = np.asarray(
    [4, 4, 4, 4, 4, 4, 4, 4, 16, 4], dtype=np.float64
)
_CARD_WEIGHTS.setflags(write=False)

_PHASE_PLAYING: Final = 0
_PHASE_SETTLING: Final = 1
_PHASE_REPORTED: Final = 2

_OUTCOME_ONGOING_BJ: Final = 0
_OUTCOME_WIN: Final = 1
_OUTCOME_LOSE: Final = 2
_OUTCOME_PUSH: Final = 3
_OUTCOME_NEUTRAL: Final = 4

_DRAW: Final = 0
_STAND: Final = 1


@dataclass(frozen=True, slots=True)
class BlackjackShoe:
    """Card and dealer-outcome distribution used by the derivation.

    ``kind="infinite"`` is a fresh infinite deck: the player's draw distribution
    is the standard composition and the dealer's final total follows the
    stand-on-17 play-out. ``kind="peeked"`` is a fully observable shoe: the next
    card drawn by the player and the dealer's final total are known, so every
    transition is deterministic and the expected free energy collapses to the
    expected utility. ``kind="given"`` supplies explicit distributions.
    """

    kind: Literal["infinite", "peeked", "given"] = "infinite"
    card_distribution: FloatArray | None = None
    dealer_distribution: FloatArray | None = None
    next_card: int | None = None
    dealer_total: int | None = None

    def card_weights(self) -> FloatArray:
        if self.kind == "given":
            if self.card_distribution is None:
                raise ValueError("kind='given' requires card_distribution")
            weights = np.asarray(self.card_distribution, dtype=np.float64)
        elif self.kind == "peeked":
            if self.next_card is None:
                raise ValueError("kind='peeked' requires next_card")
            weights = np.zeros(len(_CARD_VALUES), dtype=np.float64)
            weights[_CARD_VALUES.index(self.next_card)] = 1.0
        else:
            weights = _CARD_WEIGHTS.copy()
        if weights.shape != (len(_CARD_VALUES),) or weights.sum() <= 0.0:
            raise ValueError("card weights must be a positive vector over card values")
        return weights / weights.sum()

    def dealer_weights(self, upcard_index: int) -> FloatArray:
        if self.kind == "given":
            if self.dealer_distribution is None:
                raise ValueError("kind='given' requires dealer_distribution")
            weights = np.asarray(self.dealer_distribution, dtype=np.float64)
        elif self.kind == "peeked":
            if self.dealer_total is None:
                raise ValueError("kind='peeked' requires dealer_total")
            weights = np.zeros(BLACKJACK_DEALER_SETTLED - 1, dtype=np.float64)
            weights[_dealer_state_index(self.dealer_total)] = 1.0
        else:
            weights = _dealer_playout(upcard_index)
        if weights.shape != (BLACKJACK_DEALER_SETTLED - 1,):
            raise ValueError("dealer weights must cover 17..21 and bust")
        if weights.sum() <= 0.0:
            raise ValueError("dealer weights must have positive mass")
        return weights / weights.sum()


def _advance_total(total: int, soft: bool, value: int) -> tuple[int, bool]:
    """Apply one drawn card value to ``(total, soft)``.

    Returns the new best total and whether an ace still counts as eleven. A total
    above 21 is a bust for the caller to detect.
    """

    if soft:
        # A soft hand already has one ace counted as eleven, so a drawn ace is
        # worth one unless the eleven can move to it (soft totals below 21).
        drawn = 1 if value == 11 else value
        if total + drawn <= 21:
            return total + drawn, True
        if value == 11:
            # Soft 21 plus an ace: neither ace can count as eleven, so the hand
            # is hard 12, not a bust.
            return total - 9, False
        return total + value - 10, False
    candidate = total + value
    if candidate <= 21:
        return candidate, value == 11
    if value == 11:
        return total + 1, False
    return candidate, False


def _hand_total(index: int) -> int:
    if index < len(BLACKJACK_HARD_TOTALS):
        return BLACKJACK_HARD_TOTALS[index]
    if index < BLACKJACK_BUST:
        return BLACKJACK_SOFT_TOTALS[index - len(BLACKJACK_HARD_TOTALS)]
    raise ValueError("the bust state has no numeric total")


def _is_soft(index: int) -> bool:
    return len(BLACKJACK_HARD_TOTALS) <= index < BLACKJACK_BUST


def _hand_index(total: int, soft: bool) -> int:
    if total > 21:
        return BLACKJACK_BUST
    if soft:
        return len(BLACKJACK_HARD_TOTALS) + BLACKJACK_SOFT_TOTALS.index(total)
    return BLACKJACK_HARD_TOTALS.index(total)


def _dealer_state_index(total: Any) -> int:
    """Index of a final dealer total inside the ``17..21, bust`` weights."""

    return BLACKJACK_DEALER_STATES.index(total) - 1


def _draw(hand: int, value: int) -> int:
    """Exact hand transition for one drawn card value."""

    if hand == BLACKJACK_BUST:
        return BLACKJACK_BUST
    total, soft = _advance_total(_hand_total(hand), _is_soft(hand), value)
    return _hand_index(total, soft)


def _draw_distribution(hand: int, weights: FloatArray) -> FloatArray:
    counts = np.zeros(BLACKJACK_HAND_DIM, dtype=np.float64)
    for value, weight in zip(_CARD_VALUES, weights, strict=True):
        if weight == 0.0:
            continue
        counts[_draw(hand, value)] += float(weight)
    return counts


def _dealer_playout(upcard_index: int) -> FloatArray:
    """Exact dealer final-total distribution under stand-on-all-17s."""

    weights = _CARD_WEIGHTS / float(_CARD_WEIGHTS.sum())
    memo: dict[tuple[int, bool], FloatArray] = {}

    def play(total: int, soft: bool) -> FloatArray:
        key = (total, soft)
        if key in memo:
            return memo[key]
        result = np.zeros(BLACKJACK_DEALER_SETTLED - 1, dtype=np.float64)
        if total > 21:
            result[-1] = 1.0
        elif total >= 17:
            # Stand on all 17s, including soft 17 (S17).
            result[_dealer_state_index(total)] = 1.0
        else:
            for value, weight in zip(_CARD_VALUES, weights, strict=True):
                if weight == 0.0:
                    continue
                next_total, next_soft = _advance_total(total, soft, value)
                result += float(weight) * play(next_total, next_soft)
        memo[key] = result
        return result

    upcard = BLACKJACK_UPCARDS[upcard_index]
    total, soft = (11, True) if upcard == 11 else (upcard, False)
    return play(total, soft)


def _settle(hand: int, dealer_index: int) -> int:
    """Outcome index for a settled round."""

    if hand == BLACKJACK_BUST:
        return _OUTCOME_LOSE
    dealer_total = BLACKJACK_DEALER_STATES[dealer_index + 1]
    if dealer_total == "bust":
        return _OUTCOME_WIN
    player_total = _hand_total(hand)
    if player_total > int(dealer_total):
        return _OUTCOME_WIN
    if player_total < int(dealer_total):
        return _OUTCOME_LOSE
    return _OUTCOME_PUSH


def _initial_hand_distribution() -> FloatArray:
    """Exact two-card opening-hand distribution under an infinite deck."""

    weights = _CARD_WEIGHTS / float(_CARD_WEIGHTS.sum())
    counts = np.zeros(BLACKJACK_HAND_DIM, dtype=np.float64)
    for first, weight_first in zip(_CARD_VALUES, weights, strict=True):
        if weight_first == 0.0:
            continue
        total, soft = (11, True) if first == 11 else (first, False)
        for second, weight_second in zip(_CARD_VALUES, weights, strict=True):
            joint = float(weight_first) * float(weight_second)
            if joint == 0.0:
                continue
            next_total, next_soft = _advance_total(total, soft, second)
            counts[_hand_index(next_total, next_soft)] += joint
    return counts


def _control_product(policy_len: int) -> list[tuple[int, ...]]:
    dims = list(BLACKJACK_DIMS.control_dims) * policy_len
    return [tuple(int(value) for value in combo) for combo in itertools.product(*map(range, dims))]


def _is_coherent(row: Sequence[int]) -> bool:
    return all(
        (row[step] == 0 and row[step + 2] == 0 and row[step + 3] == 0)
        or (row[step] == 1 and row[step + 2] == 1 and row[step + 3] == 1)
        for step in range(0, len(row), 4)
    )


def _coherent_policy_indices(policy_len: int) -> tuple[int, ...]:
    """Policy rows whose control values follow ``hit`` or ``stand`` everywhere.

    ``control_dims = (2, 1, 2, 2)`` enumerates eight combinations per timestep,
    of which only the all-hit and all-stand rows describe a legal action. The
    policy prior is supported on the coherent rows only.
    """

    return tuple(
        index for index, row in enumerate(_control_product(policy_len)) if _is_coherent(row)
    )


def _blackjack_model(
    dims: ModelDims,
    *,
    shoe: BlackjackShoe,
    beta: float,
    policy_len: int,
) -> DerivedModel:
    if (
        dims.factor_dims != BLACKJACK_DIMS.factor_dims
        or dims.modality_dims != BLACKJACK_DIMS.modality_dims
    ):
        raise ValueError(f"blackjack expects the declared dims {BLACKJACK_DIMS}; got {dims}")

    hand_dim, upcard_dim, dealer_dim, phase_dim = dims.factor_dims
    outcome_dim = dims.modality_dims[2]
    card_weights = shoe.card_weights()

    # Hand dynamics. ``BLACKJACK_SETTLED`` is the absorbing "already paid" state:
    # a busted hand moves there on the next action, so the loss it already
    # realised is never charged twice.
    b_hand = np.zeros((hand_dim, hand_dim, phase_dim, 2), dtype=np.float64)
    for hand in range(hand_dim):
        if hand == BLACKJACK_SETTLED:
            b_hand[hand, hand, :, :] = 1.0
            continue
        if hand == BLACKJACK_BUST:
            b_hand[BLACKJACK_SETTLED, hand, :, :] = 1.0
            continue
        b_hand[hand, hand, :, _STAND] = 1.0
        b_hand[:, hand, _PHASE_PLAYING, _DRAW] = _draw_distribution(hand, card_weights)
        # Once the round is settled no further card is drawn, so a stale "hit"
        # cannot harvest information after the round is over.
        b_hand[hand, hand, _PHASE_SETTLING:, _DRAW] = 1.0

    # Dealer dynamics. The dealer plays out once and then reports "settled", so
    # the round is paid exactly once no matter how the agent acts afterwards.
    b_dealer = np.zeros((dealer_dim, dealer_dim, upcard_dim, 2), dtype=np.float64)
    for upcard in range(upcard_dim):
        b_dealer[0, 0, upcard, _DRAW] = 1.0  # the dealer has not played after a hit
        b_dealer[1:BLACKJACK_DEALER_SETTLED, 0, upcard, _STAND] = shoe.dealer_weights(upcard)
        b_dealer[BLACKJACK_DEALER_SETTLED, BLACKJACK_DEALER_SETTLED, upcard, :] = 1.0
        for dealer in range(1, BLACKJACK_DEALER_SETTLED):
            b_dealer[BLACKJACK_DEALER_SETTLED, dealer, upcard, :] = 1.0

    # The phase tracks whether the round is live, and it is a deterministic
    # function of the action sequence alone. That keeps it independent of the
    # hand, which is what makes the mean-field expected free energy exact here.
    b_phase = np.zeros((phase_dim, phase_dim, 2), dtype=np.float64)
    b_phase[_PHASE_PLAYING, _PHASE_PLAYING, _DRAW] = 1.0
    b_phase[_PHASE_SETTLING, _PHASE_PLAYING, _STAND] = 1.0
    b_phase[_PHASE_REPORTED, _PHASE_SETTLING, :] = 1.0
    b_phase[_PHASE_REPORTED, _PHASE_REPORTED, :] = 1.0

    # Outcome likelihood. It depends on the hand and the dealer only: both are
    # independent under every policy, so the factorised expectation is exact.
    a_outcome = np.zeros((outcome_dim, hand_dim, dealer_dim), dtype=np.float64)
    for hand in range(hand_dim):
        for dealer in range(dealer_dim):
            if hand == BLACKJACK_SETTLED or dealer == BLACKJACK_DEALER_SETTLED:
                a_outcome[_OUTCOME_NEUTRAL, hand, dealer] = 1.0
            elif dealer == 0:
                # No card drawn yet: only a busted hand has something to report.
                a_outcome[
                    _OUTCOME_LOSE if hand == BLACKJACK_BUST else _OUTCOME_ONGOING_BJ,
                    hand,
                    dealer,
                ] = 1.0
            else:
                a_outcome[_settle(hand, dealer - 1), hand, dealer] = 1.0

    n_policies = int(np.prod(BLACKJACK_DIMS.control_dims, dtype=np.int64) ** policy_len)
    coherent = _coherent_policy_indices(policy_len)
    e_prior = np.zeros(n_policies, dtype=np.float64)
    e_prior[list(coherent)] = 1.0 / len(coherent)
    coherent_set = set(coherent)

    def initial_prior(observations: Sequence[int]) -> tuple[FloatArray, ...]:
        return (
            _one_hot(hand_dim, _observed_index(observations[0])),
            _one_hot(upcard_dim, _observed_index(observations[1])),
            _one_hot(dealer_dim, 0),
            _one_hot(phase_dim, _PHASE_PLAYING),
        )

    return DerivedModel(
        name="blackjack_aif_p1",
        factor_names=dims.factor_names,
        factor_dims=dims.factor_dims,
        modality_names=dims.modality_names,
        modality_dims=dims.modality_dims,
        control_names=dims.control_names,
        control_dims=dims.control_dims,
        a_dependencies=((0,), (1,), (0, 2)),
        b_dependencies=((0, 3), (1,), (2, 1), (3,)),
        A=(np.eye(hand_dim, dtype=np.float64), np.eye(upcard_dim, dtype=np.float64), a_outcome),
        B=(b_hand, _static_transition(upcard_dim), b_dealer, b_phase),
        C=(
            np.zeros(hand_dim, dtype=np.float64),
            np.zeros(upcard_dim, dtype=np.float64),
            beta * np.asarray(BLACKJACK_PAYOFFS, dtype=np.float64),
        ),
        D=(
            _initial_hand_distribution(),
            _CARD_WEIGHTS / float(_CARD_WEIGHTS.sum()),
            _one_hot(dealer_dim, 0),
            _one_hot(phase_dim, _PHASE_PLAYING),
        ),
        E=e_prior,
        policy_len=policy_len,
        metadata={
            "game": "blackjack",
            "seat": 0,
            "shoe": shoe.kind,
            "hand_labels": BLACKJACK_HARD_TOTALS + BLACKJACK_SOFT_TOTALS + ("bust", "settled"),
            "upcard_labels": BLACKJACK_UPCARDS,
            "dealer_labels": BLACKJACK_DEALER_STATES,
            "phase_labels": BLACKJACK_PHASES,
            "outcome_labels": BLACKJACK_OUTCOMES,
            "payoffs": BLACKJACK_PAYOFFS,
            "coherent_policy_indices": coherent,
            "invalid_policy_indices": tuple(
                index for index in range(n_policies) if index not in coherent_set
            ),
            "rules": "S17, infinite deck, even money, no double/split/insurance/surrender",
            "payment": "paid once, on the action that plays the dealer out or busts the hand",
            "simplifications": (
                "no natural-blackjack bonus, no hole-card peek: the dealer plays out from its "
                "upcard, so a dealer ace is not an immediate 21"
            ),
        },
        initial_prior=initial_prior,
    )


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def derive_model(
    game: GameSpec | str,
    seat: int = 0,
    abstraction: Mapping[str, Any] | None = None,
    *,
    opponent_policy: KuhnOpponentPolicy | str | None = None,
    method: DerivationMethod = "exact",
    n_samples: int = 10**6,
    dims: ModelDims | None = None,
) -> DerivedModel:
    """Build the renderer-independent model for ``game`` and ``seat``.

    ``abstraction`` is the handoff §9 abstraction mapping. Recognized keys:
    ``beta`` (inverse temperature on payoffs, default 1.0), ``policy_len``
    (planning horizon used for the policy prior, default 1), ``shoe`` (blackjack:
    ``"infinite"`` or a :class:`BlackjackShoe`; baccarat: ``"eight_deck"`` or
    ``"infinite"``), ``opponent`` (Kuhn: :class:`KuhnOpponentPolicy` or a
    registered name such as ``"always_call"``, ``"always_fold"``, ``"uniform"``,
    ``"canonical_equilibrium"``; Leduc: a ``LeducOpponentPolicy`` or one of
    ``"always_call"``, ``"always_raise"``, ``"folds_facing_a_bet"``,
    ``"uniform"``).

    Games with no derivation raise ``ValueError``: an unknown game with "no
    derivation for game", and war with its documented non-model reason
    (:data:`WAR_NON_MODEL_REASON`).
    """

    name = game if isinstance(game, str) else game.name
    options: Mapping[str, Any] = abstraction or {}
    if method == "mc":
        raise NotImplementedError(
            "Monte Carlo A/B estimation is a later milestone; the exact derivation is the "
            "supported method"
        )
    del n_samples

    beta = float(options.get("beta", 1.0))
    policy_len = int(options.get("policy_len", 1))
    if beta < 0.0:
        raise ValueError("beta must be non-negative (payoff log-preference scale)")
    if policy_len < 1:
        raise ValueError("policy_len must be at least 1")

    if name == "kuhn":
        if seat != 0:
            raise ValueError("the declared Kuhn agent is the first-to-act seat (0)")
        policy = _resolve_kuhn_policy(options.get("opponent", opponent_policy))
        return _kuhn_model(
            KUHN_DIMS.with_compatible(dims), policy=policy, beta=beta, policy_len=policy_len
        )

    if name == "blackjack":
        if seat != 0:
            raise ValueError("the blackjack model is declared for the single seat 0")
        shoe = _resolve_shoe(options.get("shoe"))
        return _blackjack_model(
            BLACKJACK_DIMS.with_compatible(dims), shoe=shoe, beta=beta, policy_len=policy_len
        )

    if name == "leduc":
        from gnn_cards.aif.derive_leduc import (
            LEDUC_DIMS,
            leduc_model,
            resolve_leduc_policy,
        )

        if seat != 0:
            raise ValueError("the declared Leduc agent is the first-to-act seat (0)")
        leduc_policy = resolve_leduc_policy(options.get("opponent", opponent_policy))
        return leduc_model(
            LEDUC_DIMS.with_compatible(dims),
            policy=leduc_policy,
            beta=beta,
            policy_len=policy_len,
        )

    if name == "baccarat":
        from gnn_cards.aif.derive_baccarat import (
            BACCARAT_DIMS,
            baccarat_model,
            resolve_baccarat_shoe,
        )

        if seat != 0:
            raise ValueError("the baccarat model is declared for the single seat 0")
        baccarat_shoe = resolve_baccarat_shoe(options.get("shoe"))
        return baccarat_model(
            BACCARAT_DIMS.with_compatible(dims),
            beta=beta,
            policy_len=policy_len,
            shoe=baccarat_shoe,
        )

    if name == "war":
        raise ValueError(WAR_NON_MODEL_REASON)

    raise ValueError(f"no derivation for game {name!r}")


def derive_ab(
    game: GameSpec,
    seat: int,
    abstraction: Mapping[str, Any],
    opponent_policy: Any = None,
    method: DerivationMethod = "exact",
    n_samples: int = 10**6,
) -> tuple[list[npt.NDArray[np.float64]], list[npt.NDArray[np.float64]]]:
    """Appendix B entry point: exact ``(A, B)`` for one seat.

    A named opponent policy (or a :class:`KuhnOpponentPolicy`) is passed through
    to the derivation; an arbitrary callable is rejected there rather than
    silently ignored, because a callable needs the Monte Carlo estimator.
    """

    options = dict(abstraction or {})
    if opponent_policy is not None and "opponent" not in options:
        options["opponent"] = opponent_policy
    model = derive_model(game, seat, options, method=method, n_samples=n_samples)
    return list(model.A), list(model.B)


_POLICY_NAMES: Final[dict[str, Callable[[], KuhnOpponentPolicy]]] = {
    "always_call": KuhnOpponentPolicy.always_call,
    "always_fold": KuhnOpponentPolicy.always_fold,
    "uniform": KuhnOpponentPolicy.uniform,
    "canonical_equilibrium": KuhnOpponentPolicy.canonical_equilibrium,
}


def _resolve_kuhn_policy(candidate: Any) -> KuhnOpponentPolicy:
    if candidate is None:
        return KuhnOpponentPolicy.always_call()
    if isinstance(candidate, KuhnOpponentPolicy):
        return candidate
    if isinstance(candidate, str):
        if candidate not in _POLICY_NAMES:
            raise ValueError(
                f"unknown opponent policy {candidate!r}; expected one of {sorted(_POLICY_NAMES)}"
            )
        return _POLICY_NAMES[candidate]()
    raise TypeError(
        "opponent policy must be a KuhnOpponentPolicy or one of "
        f"{sorted(_POLICY_NAMES)}; arbitrary callables need the Monte Carlo estimator"
    )


def _resolve_shoe(candidate: Any) -> BlackjackShoe:
    if candidate is None:
        return BlackjackShoe()
    if isinstance(candidate, BlackjackShoe):
        return candidate
    if isinstance(candidate, str):
        if candidate == "infinite":
            return BlackjackShoe()
        raise ValueError(f"unknown shoe {candidate!r}; expected 'infinite'")
    raise TypeError("shoe must be a BlackjackShoe or 'infinite'")
