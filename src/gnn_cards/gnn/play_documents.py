"""Byte-locked, seat-relative GNN documents shipped for interactive play."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache

from gnn_cards.gnn.binding import TEMPLATE_DIR

PLAY_TEMPLATES = {
    game: TEMPLATE_DIR / f"{game}_play.gnn.md"
    for game in (
        "baccarat", "blackjack", "draw5", "hanabi", "hearts", "holdem",
        "klondike", "kuhn", "leduc", "uno",
    )
}
PLAY_MANIFEST = TEMPLATE_DIR / "play_documents.json"
_MAX_DOCUMENT_BYTES = 65_536


@lru_cache(maxsize=1)
def _manifest() -> tuple[tuple[str, str], ...]:
    with PLAY_MANIFEST.open("rb") as handle:
        content = handle.read(_MAX_DOCUMENT_BYTES + 1)
    if len(content) > _MAX_DOCUMENT_BYTES:
        raise ValueError("shipped GNN play-document manifest exceeds its size bound")
    document = json.loads(content)
    if not isinstance(document, dict) or document.keys() != PLAY_TEMPLATES.keys():
        raise ValueError("shipped GNN play-document manifest does not cover the play registry")
    if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
           for value in document.values()):
        raise ValueError("invalid GNN play-document manifest digest")
    return tuple(document.items())


def play_document_hashes() -> dict[str, str]:
    """Return the expected document SHA-256 values keyed by game."""

    return dict(_manifest())


def read_play_document(game: str) -> bytes:
    """Read and verify the exact shipped GNN document for a game."""

    path = PLAY_TEMPLATES[game]
    with path.open("rb") as handle:
        content = handle.read(_MAX_DOCUMENT_BYTES + 1)
    if (len(content) > _MAX_DOCUMENT_BYTES
            or hashlib.sha256(content).hexdigest() != play_document_hashes()[game]):
        raise ValueError(f"GNN play document failed its byte lock: {path.name}")
    return content
