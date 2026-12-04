"""GNN document binding: declared structure in, derived models out.

Public surface:

- :class:`CardGameBinding` — the ``CardGameBinding`` section of an agent file.
- :func:`structure_from_spec` / :func:`conformance_failures` — the declared
  factor, modality and control structure, and every way a derived model can
  disagree with it.
- :func:`model_from_spec` — derive the model a document declares.
- :func:`load_document` — read a document, optionally from a pinned commit.
- :func:`binding_receipt` — machine-readable record for reports and tests.

Documents are parsed with :func:`gnn_cards.spec.read_gnn`, re-exported here so a
caller of this layer needs a single import.

Agent-file templates live in ``templates/``: ``blackjack_aif_p1.gnn.md``,
``leduc_aif_p1.gnn.md`` and ``baccarat_aif_p1.gnn.md`` are this layer's anchors
and ``specs/kuhn_aif_p1.gnn.md`` is the Kuhn anchor. Seat-relative play documents
are indexed by ``PLAY_TEMPLATES`` and carry complete A/B/C/D/E parameters.
``templates/README.md`` records each document's scope. The pinned parser
conformance gate is ``scripts/validate_gnn_spec.py``.
"""

from __future__ import annotations

from pathlib import Path

from gnn_cards.gnn.binding import (
    REQUIRED_BINDINGS,
    TEMPLATE_DIR,
    BindingError,
    CardGameBinding,
    binding_receipt,
    conformance_failures,
    connection_failures,
    declared_beta,
    declared_horizon,
    load_document,
    model_from_spec,
    source_arguments,
    structure_from_spec,
)
from gnn_cards.gnn.play_documents import PLAY_TEMPLATES, play_document_hashes
from gnn_cards.spec import GNNSpec, read_gnn

BLACKJACK_TEMPLATE: Path = TEMPLATE_DIR / "blackjack_aif_p1.gnn.md"
LEDUC_TEMPLATE: Path = TEMPLATE_DIR / "leduc_aif_p1.gnn.md"
BACCARAT_TEMPLATE: Path = TEMPLATE_DIR / "baccarat_aif_p1.gnn.md"

#: Package-shipped agent files by game module name. Kuhn's agent file is the
#: repository-level ``specs/kuhn_aif_p1.gnn.md`` and is deliberately not here:
#: ``specs/`` is outside the installed package.
GAME_TEMPLATES: dict[str, Path] = {
    "blackjack": BLACKJACK_TEMPLATE,
    "leduc": LEDUC_TEMPLATE,
    "baccarat": BACCARAT_TEMPLATE,
}

__all__ = [
    "BACCARAT_TEMPLATE",
    "BLACKJACK_TEMPLATE",
    "GAME_TEMPLATES",
    "LEDUC_TEMPLATE",
    "PLAY_TEMPLATES",
    "REQUIRED_BINDINGS",
    "TEMPLATE_DIR",
    "BindingError",
    "CardGameBinding",
    "GNNSpec",
    "binding_receipt",
    "conformance_failures",
    "connection_failures",
    "declared_beta",
    "declared_horizon",
    "load_document",
    "model_from_spec",
    "play_document_hashes",
    "read_gnn",
    "source_arguments",
    "structure_from_spec",
]
