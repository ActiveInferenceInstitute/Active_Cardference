"""Exact baccarat derivation: the classic analyzer expressed as a GNN agent.

Baccarat's *play* has no decisions (the drawing rules are fixed), so the model
derives what the game does have: a bet placed before the deal on a shoe whose
composition is known, and the settlement that the bet is paid from. The declared
factors are therefore the round outcome (banker, player or tie), the chosen bet,
and the settlement phase; one control factor is the bet, and the outcome
distribution is the exact enumeration of the eight-deck shoe under the standard
punto-banco drawing rules.

The model is the suite's observation-only control as well: the play cannot be
influenced, so with ``use_states_info_gain=False`` the policy ranking is exactly
the pragmatic edge ranking, which the handoff §11.5 requires the engine to
reproduce by exact enumeration (banker ~1.06%, player ~1.24%, tie ~14.4% house
edge; this derivation returns 1.0579%, 1.2351% and 14.3596%).

One honest consequence of encoding the observation as *the settlement of the
agent's own bet* (which is what makes the bet a decision at all): observables are
bet-specific, so the tie bet's settlement is a lower-entropy variable and its
information gain differs from the banker and player bets, whose entropies are
equal by symmetry. The full-EFE ranking still agrees with the edge ranking; the
difference between the banker and player bets is purely pragmatic.

Rules: eight decks, player and banker draw per the standard third-card rules
(player draws on 0-5, stands on 6-7; the banker's draw depends on the player's
third card), naturals 8 and 9 stand, banker bet pays 0.95:1, player bet 1:1,
tie bet 8:1, a tie returns the player and banker stakes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final, Literal

import numpy as np

from gnn_cards.aif.derive_ab import ModelDims
from gnn_cards.aif.model import DerivedModel, FloatArray

BACCARAT_OUTCOMES: Final[tuple[str, ...]] = ("banker", "player", "tie")
BACCARAT_BETS: Final[tuple[str, ...]] = ("banker", "player", "tie")
BACCARAT_PHASES: Final[tuple[str, ...]] = ("placed", "resolved")
BACCARAT_SETTLEMENT_LABELS: Final[tuple[str, ...]] = (
    "ongoing",
    "lose",
    "push",
    "banker_bet_pays",
    "player_bet_pays",
    "tie_bet_pays",
)
BACCARAT_SETTLEMENT_PAYOFFS: Final[tuple[float, ...]] = (0.0, -1.0, 0.0, 0.95, 1.0, 8.0)

BACCARAT_DIMS: Final[ModelDims] = ModelDims(
    factor_names=("s_f0", "s_f1", "s_f2"),
    factor_dims=(len(BACCARAT_OUTCOMES), len(BACCARAT_BETS), len(BACCARAT_PHASES)),
    modality_names=("o_m0",),
    modality_dims=(len(BACCARAT_SETTLEMENT_LABELS),),
    control_names=("u_c0", "u_c1", "u_c2"),
    control_dims=(1, len(BACCARAT_BETS), 1),
)

# Card values are totals modulo ten: 10, J, Q, K count as zero.
_CARD_VALUES: Final[tuple[int, ...]] = tuple(range(10))
_EIGHT_DECK_SHOE: Final[tuple[int, ...]] = (128,) + (32,) * 9
# Rank frequencies of a standard deck, drawn with replacement: four of every
# thirteen ranks count as zero, so the zero value carries weight 4 and each
# other value weight 1.
_INFINITE_SHOE: Final[tuple[int, ...]] = (4,) + (1,) * 9

_BANKER: Final = 0
_PLAYER: Final = 1
_TIE: Final = 2

_ONGOING: Final = 0
_LOSE: Final = 1
_PUSH: Final = 2
_BANKER_PAYS: Final = 3
_PLAYER_PAYS: Final = 4
_TIE_PAYS: Final = 5

_PLACED: Final = 0
_RESOLVED: Final = 1

ShoeKind = Literal["eight_deck", "infinite"]

Outcome = tuple[float, float, float]
Continuation = Callable[[tuple[int, ...], int], Outcome]


def _banker_draws(banker_total: int, player_third: int) -> bool:
    """Standard banker third-card rule, given the player drew ``player_third``."""

    if banker_total <= 2:
        return True
    if banker_total == 3:
        return player_third != 8
    if banker_total == 4:
        return 2 <= player_third <= 7
    if banker_total == 5:
        return 4 <= player_third <= 7
    if banker_total == 6:
        return player_third in (6, 7)
    return False


def _settle(player_total: int, banker_total: int) -> tuple[float, float, float]:
    if player_total > banker_total:
        return (0.0, 1.0, 0.0)
    if player_total < banker_total:
        return (1.0, 0.0, 0.0)
    return (0.0, 0.0, 1.0)


def _outcome_distribution(shoe: tuple[int, ...], *, replace: bool) -> FloatArray:
    """Exact (banker, player, tie) probabilities for ``shoe``.

    ``replace=False`` draws without replacement from the multiset (the real
    shoe); ``replace=True`` is the stationary infinite-shoe abstraction used as a
    documented simplification elsewhere in this package.
    """

    memo: dict[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]], Outcome] = {}

    def expected(counts: tuple[int, ...], continuation: Continuation) -> Outcome:
        remaining = sum(counts)
        acc = [0.0, 0.0, 0.0]
        for value in _CARD_VALUES:
            count = counts[value]
            if count == 0:
                continue
            probability = count / remaining
            next_counts = counts if replace else (*counts[:value], count - 1, *counts[value + 1:])
            child = continuation(next_counts, value)
            acc = [a + probability * c for a, c in zip(acc, child, strict=True)]
        return (acc[0], acc[1], acc[2])

    def deal(
        counts: tuple[int, ...],
        player_cards: tuple[int, ...],
        banker_cards: tuple[int, ...],
    ) -> Outcome:
        key = (counts, player_cards, banker_cards)
        cached = memo.get(key)
        if cached is not None:
            return cached
        result = _deal(counts, player_cards, banker_cards)
        memo[key] = result
        return result

    def _deal(
        counts: tuple[int, ...],
        player_cards: tuple[int, ...],
        banker_cards: tuple[int, ...],
    ) -> Outcome:
        if len(player_cards) < 2:
            return expected(
                counts,
                lambda next_counts, value: deal(next_counts, (*player_cards, value), banker_cards),
            )
        if len(banker_cards) < 2:
            return expected(
                counts,
                lambda next_counts, value: deal(next_counts, player_cards, (*banker_cards, value)),
            )
        player_total = sum(player_cards) % 10
        banker_total = sum(banker_cards) % 10
        if len(player_cards) == 3:
            # The player drew a third card; the banker's rule uses that card. The
            # natural rule belongs to the two-card totals only, so a player who
            # drew to 8 or 9 does not end the coup.
            third = player_cards[2]
            if _banker_draws(banker_total, third):
                return expected(
                    counts,
                    lambda next_counts, value: _settle(player_total, (banker_total + value) % 10),
                )
            return _settle(player_total, banker_total)
        if player_total >= 8 or banker_total >= 8:
            return _settle(player_total, banker_total)
        if player_total <= 5:
            return expected(
                counts,
                lambda next_counts, value: deal(next_counts, (*player_cards, value), banker_cards),
            )
        if banker_total <= 5:
            return expected(
                counts,
                lambda next_counts, value: _settle(player_total, (banker_total + value) % 10),
            )
        return _settle(player_total, banker_total)

    distribution = deal(shoe, (), ())
    return np.asarray(distribution, dtype=np.float64)


def baccarat_outcome_distribution(shoe: ShoeKind = "eight_deck") -> FloatArray:
    """Exact (banker, player, tie) probabilities for the declared shoe."""

    if shoe == "eight_deck":
        return _outcome_distribution(_EIGHT_DECK_SHOE, replace=False)
    if shoe == "infinite":
        return _outcome_distribution(_INFINITE_SHOE, replace=True)
    raise ValueError(f"unknown shoe {shoe!r}; expected 'eight_deck' or 'infinite'")


def baccarat_edges(distribution: FloatArray | None = None) -> dict[str, float]:
    """Expected profit per unit staked for each bet (negative house edge)."""

    probabilities = (
        baccarat_outcome_distribution() if distribution is None else np.asarray(distribution)
    )
    banker, player, tie = (float(value) for value in probabilities)
    return {
        "banker": 0.95 * banker - player,
        "player": player - banker,
        "tie": 8.0 * tie - (1.0 - tie),
    }


def _settlement_index(outcome: int, bet: int) -> int:
    """Settlement observation for an outcome and a bet."""

    if outcome == bet:
        return (_BANKER_PAYS, _PLAYER_PAYS, _TIE_PAYS)[outcome]
    return _PUSH if outcome == _TIE else _LOSE


def resolve_baccarat_shoe(candidate: object) -> ShoeKind:
    """Shoe kind from a name or ``None`` (defaults to the real eight-deck shoe)."""

    if candidate is None or candidate == "eight_deck":
        return "eight_deck"
    if candidate == "infinite":
        return "infinite"
    raise ValueError(f"unknown baccarat shoe {candidate!r}; expected 'eight_deck' or 'infinite'")


def baccarat_model(
    dims: ModelDims,
    *,
    beta: float,
    policy_len: int,
    shoe: ShoeKind = "eight_deck",
) -> DerivedModel:
    """Exact ``A``/``B``/``C``/``D``/``E`` for the declared baccarat agent file."""

    if (
        dims.factor_dims != BACCARAT_DIMS.factor_dims
        or dims.modality_dims != BACCARAT_DIMS.modality_dims
    ):
        raise ValueError(f"baccarat expects the declared dims {BACCARAT_DIMS}; got {dims}")

    outcome_dim, bet_dim, phase_dim = dims.factor_dims
    actions = dims.control_dims[1]
    if actions != len(BACCARAT_BETS):
        raise ValueError(f"the declared baccarat bet dimension must be 3, got {actions}")

    distribution = baccarat_outcome_distribution(shoe)

    # Settlement likelihood: "ongoing" while the bet is unresolved, then the
    # deterministic payout of the outcome under the chosen bet.
    a_settlement = np.zeros(
        (len(BACCARAT_SETTLEMENT_LABELS), outcome_dim, bet_dim, phase_dim), dtype=np.float64
    )
    for outcome in range(outcome_dim):
        for bet in range(bet_dim):
            a_settlement[_ONGOING, outcome, bet, _PLACED] = 1.0
            a_settlement[_settlement_index(outcome, bet), outcome, bet, _RESOLVED] = 1.0

    # The outcome of the round is fixed before the bet is placed, so the bet
    # control cannot move it; the bet factor is set by the control; the phase
    # resolves once and stays resolved.
    b_outcome = np.zeros((outcome_dim, outcome_dim, 1), dtype=np.float64)
    b_outcome[np.arange(outcome_dim), np.arange(outcome_dim), 0] = 1.0
    b_bet = np.zeros((bet_dim, bet_dim, bet_dim), dtype=np.float64)
    for action in range(bet_dim):
        b_bet[action, :, action] = 1.0
    b_phase = np.zeros((phase_dim, phase_dim, 1), dtype=np.float64)
    b_phase[_RESOLVED, _PLACED, 0] = 1.0
    b_phase[_RESOLVED, _RESOLVED, 0] = 1.0

    payoffs = np.asarray(BACCARAT_SETTLEMENT_PAYOFFS, dtype=np.float64)
    n_policies = int(actions**policy_len)
    return DerivedModel(
        name="baccarat_aif_p1",
        factor_names=dims.factor_names,
        factor_dims=dims.factor_dims,
        modality_names=dims.modality_names,
        modality_dims=dims.modality_dims,
        control_names=dims.control_names,
        control_dims=dims.control_dims,
        a_dependencies=((0, 1, 2),),
        b_dependencies=((0,), (1,), (2,)),
        A=(a_settlement,),
        B=(b_outcome, b_bet, b_phase),
        C=(beta * payoffs,),
        D=(
            distribution,
            np.full(bet_dim, 1.0 / bet_dim, dtype=np.float64),
            np.array([1.0, 0.0], dtype=np.float64),
        ),
        E=np.full(n_policies, 1.0 / n_policies, dtype=np.float64),
        policy_len=policy_len,
        metadata={
            "game": "baccarat",
            "seat": 0,
            "shoe": shoe,
            "outcome_labels": BACCARAT_OUTCOMES,
            "bet_labels": BACCARAT_BETS,
            "phase_labels": BACCARAT_PHASES,
            "settlement_labels": BACCARAT_SETTLEMENT_LABELS,
            "payoffs": BACCARAT_SETTLEMENT_PAYOFFS,
            "outcome_probabilities": tuple(float(value) for value in distribution),
            "edges": baccarat_edges(distribution),
            "rules": (
                "eight decks, naturals stand, player draws on 0-5, banker third-card rule "
                "on the player's card, banker 0.95:1, player 1:1, tie 8:1"
            ),
            "simplifications": (
                "play is fixed by rule, so the only decision is the bet; the shoe is "
                "stationary within a coup (no depletion within the round) and the bet is "
                "settled by the round outcome"
            ),
        },
        initial_prior=None,
    )
