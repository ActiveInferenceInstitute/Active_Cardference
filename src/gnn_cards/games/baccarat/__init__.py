"""Baccarat (Punto Banco): the third-card tableau, its settlement, and the AIF surface.

The rule core in :mod:`gnn_cards.games.baccarat.rules` is the fast path and the
counterpart of the exact analyzer in :mod:`gnn_cards.eval.baccarat_exact`;
:mod:`gnn_cards.games.baccarat.hooks` is the engine path and carries the AIF/GNN
binding. This module re-exports both.

The shoe is ``repeat(french52, 8)``: 416 cards in ten value classes, read through
:mod:`gnn_cards.decks.views` (ten and the face cards are worth 0, an ace is 1).
One episode is one coup: every seat bets banker, player or tie, the coup deals
player, banker, player, banker, and the tableau decides whether a third card
follows.
"""

from __future__ import annotations

from gnn_cards.games.baccarat.hooks import (
    ACTION_AXIS,
    BANKER_HAND,
    BET,
    BETS_PLACED,
    COUP,
    DEALT,
    DEFAULT_PLAYERS,
    HAND_ZONES,
    MAX_HAND_CARDS,
    MODALITY_DIMS,
    MODEL_ACTION_LABELS,
    MODEL_OBSERVATION_SPACE,
    PLAYER_HAND,
    SETTLEMENT_BANKER_PAYS,
    SETTLEMENT_LOSE,
    SETTLEMENT_ONGOING,
    SETTLEMENT_PLAYER_PAYS,
    SETTLEMENT_PUSH,
    SETTLEMENT_TIE_PAYS,
    SETTLEMENT_VALUES,
    SHOE,
    BaccaratHooks,
    action_map,
    build_hooks,
    model_observation_index,
    model_observation_indices,
    observation_encoder,
    phases,
    settlement_index,
    zones,
)
from gnn_cards.games.baccarat.rules import (
    BACCARAT_RULES,
    BANKER,
    BANKER_COMMISSION,
    BANKER_DRAWS_THROUGH,
    BETS,
    NATURAL_TOTAL,
    PLAYER,
    PLAYER_DRAWS_THROUGH,
    TIE,
    TIE_PAYOUT,
    Coup,
    banker_draws,
    hand_total,
    is_natural,
    outcome,
    payoff,
    player_draws,
    resolve_coup,
)

GAME_NAME = "baccarat"

__all__ = [
    "ACTION_AXIS",
    "BACCARAT_RULES",
    "BANKER",
    "BANKER_COMMISSION",
    "BANKER_DRAWS_THROUGH",
    "BANKER_HAND",
    "BET",
    "BETS",
    "BETS_PLACED",
    "COUP",
    "DEALT",
    "DEFAULT_PLAYERS",
    "GAME_NAME",
    "HAND_ZONES",
    "MAX_HAND_CARDS",
    "MODALITY_DIMS",
    "MODEL_ACTION_LABELS",
    "MODEL_OBSERVATION_SPACE",
    "NATURAL_TOTAL",
    "PLAYER",
    "PLAYER_DRAWS_THROUGH",
    "PLAYER_HAND",
    "SETTLEMENT_BANKER_PAYS",
    "SETTLEMENT_LOSE",
    "SETTLEMENT_ONGOING",
    "SETTLEMENT_PLAYER_PAYS",
    "SETTLEMENT_PUSH",
    "SETTLEMENT_TIE_PAYS",
    "SETTLEMENT_VALUES",
    "SHOE",
    "TIE",
    "TIE_PAYOUT",
    "BaccaratHooks",
    "Coup",
    "action_map",
    "banker_draws",
    "build_hooks",
    "hand_total",
    "is_natural",
    "model_observation_index",
    "model_observation_indices",
    "observation_encoder",
    "outcome",
    "payoff",
    "phases",
    "player_draws",
    "resolve_coup",
    "settlement_index",
    "zones",
]
