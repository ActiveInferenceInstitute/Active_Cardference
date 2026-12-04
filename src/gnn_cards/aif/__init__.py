"""L5 GNN binding, derived A/B tensors, and renderers.

Public surface:

- :mod:`gnn_cards.aif.derive_ab` — exact ``A``/``B``/``C``/``D``/``E`` for the
  supported games, with the model structure declared in GNN documents.
- :mod:`gnn_cards.aif.derive_leduc` — the Leduc public betting machine and its
  exact derivation.
- :mod:`gnn_cards.aif.derive_baccarat` — the exact eight-deck analyzer and the
  bet-choice agent.
- :mod:`gnn_cards.aif.model` — :class:`DerivedModel`, the renderer-independent
  container, and its validation.
- :mod:`gnn_cards.aif.render_numpy` — NumPy renderer that mirrors the pymdp
  1.0.x equations exactly.
- :mod:`gnn_cards.aif.render_pymdp` — pymdp renderer (requires the ``aif``
  extra) and :mod:`gnn_cards.aif.equivalence` — the cross-renderer comparison
  required by handoff §9.4.
- :mod:`gnn_cards.aif.gnn_binding` — ``load_gnn_model``/``load_gnn_agent`` and
  the Appendix B ``derive_ab`` signature.

The NumPy renderer is the reference implementation: it has no optional
dependencies and is tested against an independent exact expected-value
enumeration, and the pymdp renderer is tested against it.
"""

from __future__ import annotations

from gnn_cards.aif.decision_models import build_game_gnn_agent
from gnn_cards.aif.derive_ab import (
    BLACKJACK_ACTION_NAMES,
    BLACKJACK_DIMS,
    BLACKJACK_HAND_DIM,
    BLACKJACK_OUTCOMES,
    BLACKJACK_PAYOFFS,
    BLACKJACK_UPCARDS,
    KUHN_ACTION_NAMES,
    KUHN_CARD_LABELS,
    KUHN_DIMS,
    KUHN_OUTCOME_VALUES,
    WAR_NON_MODEL_REASON,
    BlackjackShoe,
    ModelDims,
    derive_ab,
    derive_model,
)
from gnn_cards.aif.derive_baccarat import (
    BACCARAT_BETS,
    BACCARAT_DIMS,
    BACCARAT_OUTCOMES,
    BACCARAT_SETTLEMENT_PAYOFFS,
    baccarat_edges,
    baccarat_model,
    baccarat_outcome_distribution,
    resolve_baccarat_shoe,
)
from gnn_cards.aif.derive_leduc import (
    LEDUC_ACTIONS,
    LEDUC_DIMS,
    LEDUC_NODE_NAMES,
    LEDUC_PAYOFFS,
    LEDUC_STATES,
    LeducOpponentPolicy,
    leduc_model,
    resolve_leduc_policy,
)
from gnn_cards.aif.equivalence import (
    DEFAULT_TOLERANCE,
    Difference,
    EquivalenceReport,
    assert_equivalent,
    compare_backends,
    compare_sequence,
)
from gnn_cards.aif.gnn_binding import (
    BACKENDS,
    Decision,
    GNNBindingError,
    GNNPOMDPAgent,
    load_gnn_agent,
    load_gnn_model,
)
from gnn_cards.aif.model import DerivedModel, ModelValidationError
from gnn_cards.aif.render_numpy import NumPyRenderer

__all__ = [
    "BACCARAT_BETS",
    "BACCARAT_DIMS",
    "BACCARAT_OUTCOMES",
    "BACCARAT_SETTLEMENT_PAYOFFS",
    "BACKENDS",
    "BLACKJACK_ACTION_NAMES",
    "BLACKJACK_DIMS",
    "BLACKJACK_HAND_DIM",
    "BLACKJACK_OUTCOMES",
    "BLACKJACK_PAYOFFS",
    "BLACKJACK_UPCARDS",
    "DEFAULT_TOLERANCE",
    "KUHN_ACTION_NAMES",
    "KUHN_CARD_LABELS",
    "KUHN_DIMS",
    "KUHN_OUTCOME_VALUES",
    "LEDUC_ACTIONS",
    "LEDUC_DIMS",
    "LEDUC_NODE_NAMES",
    "LEDUC_PAYOFFS",
    "LEDUC_STATES",
    "WAR_NON_MODEL_REASON",
    "BlackjackShoe",
    "Decision",
    "DerivedModel",
    "Difference",
    "EquivalenceReport",
    "GNNBindingError",
    "GNNPOMDPAgent",
    "LeducOpponentPolicy",
    "ModelDims",
    "ModelValidationError",
    "NumPyRenderer",
    "assert_equivalent",
    "baccarat_edges",
    "baccarat_model",
    "baccarat_outcome_distribution",
    "build_game_gnn_agent",
    "compare_backends",
    "compare_sequence",
    "derive_ab",
    "derive_model",
    "leduc_model",
    "load_gnn_agent",
    "load_gnn_model",
    "resolve_baccarat_shoe",
    "resolve_leduc_policy",
]
