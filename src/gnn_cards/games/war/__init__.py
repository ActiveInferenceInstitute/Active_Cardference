"""War game module."""

from __future__ import annotations

from gnn_cards.games.war.hooks import (
    BATTLES,
    EMPTY_PILE_INDEX,
    OUTCOME,
    WARS,
    WarHooks,
    action_map,
    build_hooks,
    observation_encoder,
    phases,
    zones,
)
from gnn_cards.games.war.rules import (
    DEFAULT_MAX_BATTLES,
    RULES,
    WAR_FACE_DOWN,
    WarOutcome,
    card_faces,
    deal_piles,
    play_out,
    rank_keys,
)

__all__ = [
    "BATTLES",
    "DEFAULT_MAX_BATTLES",
    "EMPTY_PILE_INDEX",
    "OUTCOME",
    "RULES",
    "WARS",
    "WAR_FACE_DOWN",
    "WarHooks",
    "WarOutcome",
    "action_map",
    "build_hooks",
    "card_faces",
    "deal_piles",
    "observation_encoder",
    "phases",
    "play_out",
    "rank_keys",
    "zones",
]
