"""Deck schemas and composition recipes.

Deck YAML files live beside this module. The L1 loader resolves built-in names
and composition expressions such as ``repeat(french52,6)``. Decks are data; the
loader must not embed game-specific knowledge.
"""

from __future__ import annotations

from pathlib import Path

DECK_DIR = Path(__file__).parent


def available_decks() -> tuple[str, ...]:
    """Return the stem names of the committed deck YAML files."""
    return tuple(sorted(path.stem for path in DECK_DIR.glob("*.yaml")))
