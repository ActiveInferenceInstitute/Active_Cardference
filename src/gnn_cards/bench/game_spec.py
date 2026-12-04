"""Read a game's declared metadata before a match is configured.

A match needs the game name, the seat count, the deck recipe and the hooks
module before its first episode. Each game declares that in
``src/gnn_cards/games/<name>/game.yaml``. The shared games loader resolves its
rules, hooks and supported seat counts. This module also provides a metadata
reader for callers that need only the declaration.

Nothing here decides rules. Choosing the deck, the seats and the hooks is the
game module's declaration; this module only carries it to the orchestrator and
the harness.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gnn_cards import games
from gnn_cards.games import GAME_REGISTRY, LoadedGame, available_games

__all__ = [
    "GameBinding",
    "GameMetadata",
    "GameMetadataError",
    "UnknownGameError",
    "load_game_spec",
    "read_game_binding",
    "read_game_metadata",
]


class GameMetadataError(ValueError):
    """A declared game specification cannot be read or is inconsistent."""


class UnknownGameError(KeyError):
    """The requested game is not in the games registry."""

    def __init__(self, game: str) -> None:
        available = ", ".join(available_games())
        super().__init__(f"unknown game {game!r}; registered games: {available}")
        self.game = game


@dataclass(frozen=True, slots=True)
class GameMetadata:
    """The static metadata one game declares.

    Satisfies :class:`gnn_cards.api.GameSpec`, so it can be handed to the
    orchestrator directly. ``params`` carries the declared keys that are not
    named fields, which keeps an unknown-but-harmless declaration visible
    instead of silently dropped.
    """

    name: str
    n_players: int
    deck: str
    hooks: str | None
    phases: tuple[str, ...]
    source: str
    digest: str
    params: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise GameMetadataError("game name must not be empty")
        if self.n_players <= 0:
            raise GameMetadataError("players must be positive")
        if not self.deck:
            raise GameMetadataError("deck must not be empty")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready mapping."""
        return {
            "name": self.name,
            "n_players": self.n_players,
            "deck": self.deck,
            "hooks": self.hooks,
            "phases": list(self.phases),
            "source": self.source,
            "digest": self.digest,
            "params": dict(self.params),
        }


def _game_module_dir(game: str) -> Path:
    """Return the directory of a registered game module."""
    module_name = _game_module_name(game)
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        raise GameMetadataError(f"game module {module_name!r} cannot be located")
    return Path(spec.origin).parent


def _metadata_path(game: str, games_root: Path | None) -> Path:
    if games_root is not None:
        return games_root / game / "game.yaml"
    return _game_module_dir(game) / "game.yaml"


def _parse_flat_keys(text: str, *, source: Path) -> dict[str, str]:
    """Parse the flat ``key: value`` subset, rejecting anything else."""
    declared: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        if raw[:1] in {" ", "\t"}:
            raise GameMetadataError(f"{source}:{number}: nested blocks are not part of the format")
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise GameMetadataError(f"{source}:{number}: expected 'key: value'")
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if not key:
            raise GameMetadataError(f"{source}:{number}: empty key")
        if value.startswith("[") and value != "[]":
            raise GameMetadataError(f"{source}:{number}: only the empty list '[]' is understood")
        declared[key] = value
    if not declared:
        raise GameMetadataError(f"{source}: no declarations found")
    return declared


def _require_int(declared: Mapping[str, str], key: str, *, source: Path) -> int:
    raw = declared.get(key)
    if raw is None:
        raise GameMetadataError(f"{source}: missing required key {key!r}")
    try:
        value = int(raw)
    except ValueError as exc:
        raise GameMetadataError(f"{source}: {key} must be an integer, found {raw!r}") from exc
    return value


@dataclass(frozen=True, slots=True)
class GameBinding:
    """The AIF binding hooks a game may export for GNN-rendered agents.

    A GNN document declares the model's structure; playing the game needs the
    game's own translation in both directions: ``observation_encoder(obs, legal)``
    maps a game observation and its legal actions onto the model's observation
    vector, and ``action_map(action_indices)`` maps the model's action indices
    back onto a game action. The games lane owns both, because only the game
    knows what its observations mean.

    This record names what was found, so a receipt can say whether an agent was
    rendered with a game encoder or without one, in a field rather than in prose.
    """

    game: str
    module: str
    observation_encoder: Callable[..., Any] | None
    action_map: Callable[..., Any] | None

    @property
    def complete(self) -> bool:
        """Whether both hooks are present, which is what ``act`` needs."""
        return self.observation_encoder is not None and self.action_map is not None

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready mapping."""
        return {
            "game": self.game,
            "module": self.module,
            "observation_encoder": _qualified(self.observation_encoder),
            "action_map": _qualified(self.action_map),
            "complete": self.complete,
        }


def _qualified(value: Any) -> str | None:
    if value is None:
        return None
    return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"


def read_game_binding(game: str) -> GameBinding:
    """Return the binding hooks a registered game exports, if it exports any.

    The hooks live in the game's ``hooks`` module under the names
    ``observation_encoder`` and ``action_map``. A game that has not written them
    yet yields ``None`` for each, which is a status rather than an error: the
    agent is still loadable and only fails when it is asked to act.
    """
    module_name = f"{_game_module_name(game)}.hooks"
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise GameMetadataError(f"{module_name} cannot be imported: {exc}") from exc
    encoder = getattr(module, "observation_encoder", None)
    action_map = getattr(module, "action_map", None)
    for name, value in (("observation_encoder", encoder), ("action_map", action_map)):
        if value is not None and not callable(value):
            raise GameMetadataError(f"{module_name}.{name} is not callable")
    return GameBinding(
        game=game,
        module=module_name,
        observation_encoder=encoder,
        action_map=action_map,
    )


def _game_module_name(game: str) -> str:
    try:
        return GAME_REGISTRY[game]
    except KeyError as exc:
        raise UnknownGameError(game) from exc


def read_game_metadata(game: str, *, games_root: Path | None = None) -> GameMetadata:
    """Read one game's declared metadata from its module directory.

    ``game`` must be a key of :data:`gnn_cards.games.GAME_REGISTRY`; an unknown
    name raises :class:`UnknownGameError` with the registered names. A malformed
    or self-inconsistent declaration raises :class:`GameMetadataError`: the
    declared ``game`` has to match the registry key, and ``players`` has to be a
    positive integer.
    """
    if not game:
        raise GameMetadataError("game must not be empty")
    path = _metadata_path(game, games_root)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise GameMetadataError(f"{path}: cannot be read ({exc.strerror})") from exc
    declared = _parse_flat_keys(raw_bytes.decode("utf-8"), source=path)

    declared_name = declared.get("game")
    if declared_name is None:
        raise GameMetadataError(f"{path}: missing required key 'game'")
    if declared_name != game:
        raise GameMetadataError(
            f"{path}: declares game {declared_name!r}, but the registry key is {game!r}"
        )
    deck = declared.get("deck")
    if not deck:
        raise GameMetadataError(f"{path}: missing required key 'deck'")
    n_players = _require_int(declared, "players", source=path)

    phases_raw = declared.get("phases", "[]")
    phases = () if phases_raw == "[]" else (phases_raw,)
    hooks = declared.get("hooks")
    known = {"game", "players", "deck", "hooks", "phases"}
    extra = {key: value for key, value in declared.items() if key not in known}
    return GameMetadata(
        name=declared_name,
        n_players=n_players,
        deck=deck,
        hooks=hooks,
        phases=phases,
        source=str(path),
        digest=hashlib.sha256(raw_bytes).hexdigest(),
        params=dict(sorted(extra.items())),
    )


def load_game_spec(
    game: str, *, games_root: Path | None = None, players: int | None = None,
) -> tuple[LoadedGame, dict[str, str]]:
    """Load a game and record the declaration provenance for its match receipt."""
    if not game:
        raise GameMetadataError("game must not be empty")
    spec = games.load_game(game, games_root=games_root, players=players)
    return spec, {
        "kind": "games-loader",
        "loader": "gnn_cards.games.load_game",
        "declaration": spec.source,
        "digest": spec.digest,
    }
