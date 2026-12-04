"""L3 game registry and loader.

Each game module supplies a GDL-Cards specification and hooks. The registry is
the stable lookup used by the orchestrator, the benchmark harness, and the GNN
conformance test. Games are thin rule modules; no game-specific logic belongs in
the engine core.

``load_game`` is the real loader: it reads the game's flat declaration, resolves
the deck, and builds the game's zones, phase records, and hook object.
"""

from __future__ import annotations

GAME_REGISTRY: dict[str, str] = {
    "war": "gnn_cards.games.war",
    "kuhn": "gnn_cards.games.kuhn",
    "leduc": "gnn_cards.games.leduc",
    "blackjack": "gnn_cards.games.blackjack",
    "baccarat": "gnn_cards.games.baccarat",
    "holdem": "gnn_cards.games.holdem",
    "draw5": "gnn_cards.games.draw5",
    "uno": "gnn_cards.games.uno",
    "hearts": "gnn_cards.games.hearts",
    "hanabi": "gnn_cards.games.hanabi",
    "klondike": "gnn_cards.games.klondike",
}


def available_games() -> tuple[str, ...]:
    """Return the registered game names in sorted order."""
    return tuple(sorted(GAME_REGISTRY))


from gnn_cards.games.loader import (  # noqa: E402  (registry must exist first)
    GameDeclaration,
    GameLoadError,
    GameScaffoldError,
    LoadedGame,
    UnknownGameError,
    load_game,
    read_declaration,
    read_game_declaration,
)

__all__ = [
    "GAME_REGISTRY",
    "GameDeclaration",
    "GameLoadError",
    "GameScaffoldError",
    "LoadedGame",
    "UnknownGameError",
    "available_games",
    "load_game",
    "read_declaration",
    "read_game_declaration",
]
