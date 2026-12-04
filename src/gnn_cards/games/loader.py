"""Load a game from its declaration and resolve its hooks.

Handoff §7.1-§7.2. A game is a directory under ``gnn_cards/games``: a flat
``game.yaml`` declaration, a ``hooks.py`` rule module, and a README. This is the
real loader the orchestrator, the harness, and the CLI use.

The declaration stays flat ``key: value`` on purpose. The benchmarking harness
reads the same file (and digests it) with a reader that rejects nested blocks, so
a game's *static metadata* is declared and its *rules* are code: the game module
builds the zones and the phase records, because it is the thing that knows the
rule set. The declared ``phases:`` names are checked against the module's phase
records so the two cannot drift apart.

The loader fails early and in the game's own words: an unknown name, a
declaration that disagrees with the module it names, a missing ``build_hooks``,
or a hook object that cannot satisfy the engine contract all raise
:class:`GameLoadError` before an episode is attempted.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gnn_cards.core.deck import DeckSpec, load_deck
from gnn_cards.core.zones import Zone
from gnn_cards.engine.hooks import HOOK_METHODS, GameHooks
from gnn_cards.engine.phases import Phase
from gnn_cards.games import GAME_REGISTRY, available_games

__all__ = [
    "GameDeclaration",
    "GameLoadError",
    "GameScaffoldError",
    "LoadedGame",
    "UnknownGameError",
    "load_game",
    "read_declaration",
    "read_game_declaration",
]

_RESERVED_KEYS = frozenset({
    "game", "deck", "players", "players_min", "players_max", "hooks", "phases",
})


class GameLoadError(ValueError):
    """A game declaration or its hook module cannot be loaded."""


class GameScaffoldError(GameLoadError):
    """A registered placeholder declares neither phases nor a hook builder."""


class UnknownGameError(KeyError):
    """The requested game is not in the games registry."""

    def __init__(self, game: str) -> None:
        available = ", ".join(available_games())
        super().__init__(f"unknown game {game!r}; registered games: {available}")
        self.game = game


@dataclass(frozen=True, slots=True)
class GameDeclaration:
    """A registered game declaration before its hooks or deck are constructed."""

    name: str
    module: str
    path: Path
    digest: str
    n_players: int
    deck: str
    phases: tuple[str, ...]
    phases_declared: bool
    params: Mapping[str, Any]
    player_range: tuple[int, int] | None = None

    @property
    def player_bounds(self) -> tuple[int, int]:
        """Declared selectable seats, or the single shipped seat count."""
        return self.player_range or (self.n_players, self.n_players)

    def load(self, *, players: int | None = None) -> LoadedGame:
        """Construct the game at a declared seat count."""
        seats = self.n_players if players is None else players
        minimum, maximum = self.player_bounds
        if type(seats) is not int or not minimum <= seats <= maximum:
            raise GameLoadError(
                f"{self.name}: players must be an integer from {minimum} to {maximum}"
            )
        return _load_declared_game(self, seats)


@dataclass(frozen=True, slots=True)
class LoadedGame:
    """One game with its hooks, zones, and phases resolved.

    Satisfies :class:`gnn_cards.api.GameSpec` and carries the extra declarations
    the orchestrator reads (``zones``, ``phases``, ``rules``). ``source`` and
    ``digest`` name the exact declaration revision, so a receipt can record what
    was played without re-reading the file.
    """

    name: str
    n_players: int
    deck: str
    spec: DeckSpec
    params: Mapping[str, Any]
    rules: Mapping[str, Any]
    zones: tuple[Zone, ...]
    phases: tuple[Phase, ...]
    hooks: GameHooks
    source: str
    digest: str

    def __post_init__(self) -> None:
        if not self.name:
            raise GameLoadError("game name must not be empty")
        if self.n_players < 1:
            raise GameLoadError(f"game {self.name!r} declares n_players={self.n_players}")
        if not self.deck:
            raise GameLoadError(f"game {self.name!r} declares no deck")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready declaration with its resolved surface."""
        return {
            "name": self.name,
            "n_players": self.n_players,
            "deck": self.deck,
            "params": dict(self.params),
            "rules": dict(self.rules),
            "zones": [zone.id for zone in self.zones],
            "phases": [phase.name for phase in self.phases],
            "hooks": type(self.hooks).__name__,
            "source": self.source,
            "digest": self.digest,
        }


def _parse_declaration(text: str, *, source: Path) -> dict[str, str]:
    """Parse the flat ``key: value`` declaration, rejecting anything else."""
    declared: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        if raw[:1] in {" ", "\t"}:
            raise GameLoadError(f"{source}:{number}: nested blocks are not part of the format")
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise GameLoadError(f"{source}:{number}: expected 'key: value'")
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if not key:
            raise GameLoadError(f"{source}:{number}: empty key")
        if value.startswith("[") and value != "[]":
            raise GameLoadError(f"{source}:{number}: only the empty list '[]' is understood")
        declared[key] = value
    if not declared:
        raise GameLoadError(f"{source}: no declarations found")
    return declared


def read_declaration(path: Path) -> dict[str, str]:
    """Read one ``game.yaml`` as flat declarations, with its lines named in errors."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise GameLoadError(f"{path}: cannot be read ({exc.strerror})") from exc
    return _parse_declaration(raw.decode("utf-8"), source=path)


def _coerce(value: str) -> Any:
    """Convert a declared scalar to the nearest scalar type."""
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            continue
    return text


def _require_positive_int(declared: Mapping[str, str], key: str, *, source: Path) -> int:
    raw = declared.get(key)
    if raw is None:
        raise GameLoadError(f"{source}: missing required key {key!r}")
    try:
        value = int(raw)
    except ValueError as exc:
        raise GameLoadError(f"{source}: {key} must be an integer, found {raw!r}") from exc
    if value < 1:
        raise GameLoadError(f"{source}: {key} must be positive, found {value}")
    return value


def _game_directory(module_name: str) -> Path:
    spec = importlib.util.find_spec(module_name)
    if spec is None or spec.origin is None:
        raise GameLoadError(f"game module {module_name!r} cannot be located")
    return Path(spec.origin).parent


def _require_builder(hooks_module: Any, *, module_name: str, scaffold: bool) -> Any:
    builder = getattr(hooks_module, "build_hooks", None)
    if not callable(builder):
        error = GameScaffoldError if scaffold else GameLoadError
        raise error(
            f"{module_name}: hooks module defines no build_hooks(params); a game module "
            "must expose the factory that turns declared params into a hook object"
        )
    return builder


def read_game_declaration(name: str, *, games_root: Path | None = None) -> GameDeclaration:
    """Read the packaged metadata for one registered game.

    ``games_root`` overrides the directory searched for ``<name>/game.yaml``; the
    hooks module still comes from the registry.
    """
    if not name:
        raise GameLoadError("game must not be empty")
    try:
        module_name = GAME_REGISTRY[name]
    except KeyError as exc:
        raise UnknownGameError(name) from exc
    directory = _game_directory(module_name)
    path = directory / "game.yaml" if games_root is None else games_root / name / "game.yaml"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise GameLoadError(f"{path}: cannot be read ({exc.strerror})") from exc
    declared = _parse_declaration(raw.decode("utf-8"), source=path)

    declared_name = declared.get("game")
    if declared_name is None:
        raise GameLoadError(f"{path}: missing required key 'game'")
    if declared_name != name:
        raise GameLoadError(
            f"{path}: declares game {declared_name!r}, but the registry key is {name!r}"
        )
    deck_recipe = declared.get("deck")
    if not deck_recipe:
        raise GameLoadError(f"{path}: missing required key 'deck'")
    n_players = _require_positive_int(declared, "players", source=path)
    player_range = None
    if {"players_min", "players_max"} & declared.keys():
        minimum = _require_positive_int(declared, "players_min", source=path)
        maximum = _require_positive_int(declared, "players_max", source=path)
        if not minimum <= n_players <= maximum:
            raise GameLoadError(f"{path}: player bounds must contain the default seat count")
        if "n_players" in declared:
            raise GameLoadError(f"{path}: n_players is supplied by the seat configuration")
        player_range = (minimum, maximum)
    params = {
        key: _coerce(value) for key, value in declared.items() if key not in _RESERVED_KEYS
    }
    phase_text = declared.get("phases", "")
    phases = () if phase_text == "[]" else tuple(
        part.strip() for part in phase_text.split(",") if part.strip()
    )
    return GameDeclaration(
        name=name,
        module=module_name,
        path=path,
        digest=hashlib.sha256(raw).hexdigest(),
        n_players=n_players,
        deck=deck_recipe,
        phases=phases,
        phases_declared=phase_text == "[]" or bool(phases),
        params=params,
        player_range=player_range,
    )


def load_game(
    name: str, *, games_root: Path | None = None, players: int | None = None
) -> LoadedGame:
    """Load one registered game, resolving its deck, zones, phases, and hooks."""
    return read_game_declaration(name, games_root=games_root).load(players=players)


def _load_declared_game(declaration: GameDeclaration, seats: int) -> LoadedGame:
    name = declaration.name
    path = declaration.path
    deck_spec = load_deck(declaration.deck)
    params = declaration.params
    if declaration.player_range is not None:
        params = {**params, "n_players": seats}
    hooks_name = f"{declaration.module}.hooks"
    hooks_module = importlib.import_module(hooks_name)
    builder = _require_builder(
        hooks_module, module_name=hooks_name, scaffold=not declaration.phases
    )
    hooks: GameHooks = builder(params)
    missing = [method for method in HOOK_METHODS if not callable(getattr(hooks, method, None))]
    if missing:
        raise GameLoadError(f"{path}: hooks {type(hooks).__name__} has no {missing}")
    hook_name = str(getattr(hooks, "name", ""))
    if hook_name != name:
        raise GameLoadError(f"{path}: hooks declare name {hook_name!r}, expected {name!r}")
    hook_players = int(getattr(hooks, "n_players", seats))
    if hook_players != seats:
        raise GameLoadError(
            f"{path}: hooks declare {hook_players} seats but the file declares "
            f"{seats}"
        )

    zones = _require_zones(hooks_module, deck=deck_spec, params=params, source=path)
    phases = _require_phases(hooks_module, params=params, source=path)
    declared_phases = declaration.phases
    if declaration.phases_declared and declared_phases != tuple(phase.name for phase in phases):
        raise GameLoadError(
            f"{path}: declares phases {declared_phases} but the module builds "
            f"{tuple(phase.name for phase in phases)}"
        )

    return LoadedGame(
        name=name,
        n_players=seats,
        deck=declaration.deck,
        spec=deck_spec,
        params=params,
        rules=dict(getattr(hooks, "rules", {}) or {}),
        zones=zones,
        phases=phases,
        hooks=hooks,
        source=str(path),
        digest=declaration.digest,
    )


def _require_zones(
    hooks_module: Any, *, deck: DeckSpec, params: Mapping[str, Any], source: Path
) -> tuple[Zone, ...]:
    builder = getattr(hooks_module, "zones", None)
    if not callable(builder):
        return ()
    zones = tuple(builder(deck, params))
    for zone in zones:
        if not isinstance(zone, Zone):
            raise GameLoadError(f"{source}: zones() returned {zone!r}, expected a Zone")
    return zones


def _require_phases(
    hooks_module: Any, *, params: Mapping[str, Any], source: Path
) -> tuple[Phase, ...]:
    builder = getattr(hooks_module, "phases", None)
    if not callable(builder):
        return ()
    phases = tuple(builder(params))
    for phase in phases:
        if not isinstance(phase, Phase):
            raise GameLoadError(f"{source}: phases() returned {phase!r}, expected a Phase")
    return phases
