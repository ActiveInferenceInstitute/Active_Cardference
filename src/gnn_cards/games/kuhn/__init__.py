"""Kuhn poker constants shared with the GNN conformance test.

The GNN document ``specs/kuhn_aif_p1.gnn.md`` declares these values. Editing the
document or these constants alone must fail ``tests/test_gnn_spec.py``.

Kuhn uses three card types (J, Q, K), one copy each. The outcome observation
order in the GNN document is ``(ongoing, -2, -1, +1, +2)``; the rule core in
:mod:`gnn_cards.games.kuhn.rules` is the single source for the card labels and
that order, and this module re-exports them so the document binding keeps
working.

The game's rule exports also live here: the betting tree (``HISTORIES``,
``DECISIONS``, ``NEXT_NODE``), the payoffs, the per-decision action tables, and
the AIF surface (``observation_encoder``, ``action_map``).
"""

from __future__ import annotations

from gnn_cards.games.kuhn.hooks import (
    ACTION_AXIS,
    MODALITY_DIMS,
    NODE,
    KuhnHooks,
    action_map,
    build_hooks,
    observation_encoder,
    phases,
    zones,
)
from gnn_cards.games.kuhn.rules import (
    ANTE,
    BET,
    CARD_LABELS,
    DECISIONS,
    HISTORIES,
    HISTORY_INDEX,
    KUHN_RULES,
    NEXT_NODE,
    OUTCOME_ORDER,
    OUTCOME_VALUES,
    TERMINAL_NODES,
    Line,
    actions,
    actor,
    history,
    outcome_index,
    play_out,
    rank_keys,
    successor,
    terminal_payoffs,
)

GAME_NAME = "kuhn"
TYPE_PRIOR: tuple[float, ...] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

__all__ = [
    "ACTION_AXIS",
    "ANTE",
    "BET",
    "CARD_LABELS",
    "DECISIONS",
    "GAME_NAME",
    "HISTORIES",
    "HISTORY_INDEX",
    "KUHN_RULES",
    "MODALITY_DIMS",
    "NEXT_NODE",
    "NODE",
    "OUTCOME_ORDER",
    "OUTCOME_VALUES",
    "TERMINAL_NODES",
    "TYPE_PRIOR",
    "KuhnHooks",
    "Line",
    "action_map",
    "actions",
    "actor",
    "build_hooks",
    "history",
    "observation_encoder",
    "outcome_index",
    "phases",
    "play_out",
    "rank_keys",
    "successor",
    "terminal_payoffs",
    "zones",
]
