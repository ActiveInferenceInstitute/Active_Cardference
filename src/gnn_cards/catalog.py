"""Structured deck and game inventory derived from the packaged declarations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from gnn_cards.core.deck import DeckLoadError, describe_deck_recipe, load_deck
from gnn_cards.decks import available_decks
from gnn_cards.games import (
    GameDeclaration,
    GameScaffoldError,
    available_games,
    read_game_declaration,
)

__all__ = ["Catalog", "DeckEntry", "GameEntry", "build_catalog"]

_PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True, slots=True)
class DeckEntry:
    """One materializable named deck or inline recipe used by a game."""

    recipe: str
    composition: str
    operation: str
    parents: tuple[str, ...]
    n_types: int
    n_instances: int
    attributes: dict[str, tuple[Any, ...]]
    source: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready fields, including ordered attribute domains."""
        return asdict(self) | {
            "parents": list(self.parents),
            "attributes": {name: list(domain) for name, domain in self.attributes.items()},
        }


@dataclass(frozen=True, slots=True)
class GameEntry:
    """One registered game, with bounds for its shipped engine configuration."""

    name: str
    label: str
    deck: str
    status: Literal["playable", "scaffold"]
    declared_players: int
    players_min: int | None
    players_max: int | None
    phases: tuple[str, ...]
    variant: str | None
    rules: dict[str, Any]
    source: str
    digest: str
    reason: str | None = None

    @property
    def playable(self) -> bool:
        """Whether the declaration resolves to an implemented engine game."""
        return self.status == "playable"

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready fields with the explicit playable flag."""
        return asdict(self) | {"phases": list(self.phases), "playable": self.playable}


@dataclass(frozen=True, slots=True)
class Catalog:
    """A deterministic inventory; each game's deck key joins to a deck recipe."""

    decks: tuple[DeckEntry, ...]
    games: tuple[GameEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return the shared serialization for dashboards and figures."""
        return {
            "decks": [entry.to_dict() for entry in self.decks],
            "games": [entry.to_dict() for entry in self.games],
        }


def build_catalog() -> Catalog:
    """Read the packaged deck recipes and load every registered engine game.

    A scaffold has no declared phases and no hook builder. Invalid decks or
    implemented declarations raise their normal loader errors. Playability
    describes resolved engine configurations at each declared seat count.
    """
    games = tuple(_game_entry(read_game_declaration(name)) for name in available_games())
    recipes = set(available_decks()) | {game.deck for game in games}
    decks = tuple(_deck_entry(recipe) for recipe in sorted(recipes))
    for deck in decks:
        unknown = set(deck.parents) - recipes
        if unknown:
            raise DeckLoadError(f"deck {deck.recipe!r} has unknown parents: {sorted(unknown)}")
    return Catalog(decks=decks, games=games)


def _deck_entry(recipe: str) -> DeckEntry:
    spec = load_deck(recipe)
    metadata = describe_deck_recipe(recipe)
    return DeckEntry(
        recipe=recipe,
        composition=metadata.composition,
        operation=metadata.operation,
        parents=metadata.parents,
        n_types=spec.n_types,
        n_instances=spec.n_instances,
        attributes=dict(spec.attributes),
        source=None if metadata.source is None else _source_path(metadata.source),
    )


def _game_entry(declaration: GameDeclaration) -> GameEntry:
    status: Literal["playable", "scaffold"]
    bounds: tuple[int | None, int | None]
    reason = None
    try:
        game = declaration.load()
    except GameScaffoldError as error:
        status = "scaffold"
        bounds = (None, None)
        phases = declaration.phases
        rules: dict[str, Any] = {}
        reason = str(error)
    else:
        status = "playable"
        minimum, maximum = declaration.player_bounds
        bounds = (minimum, maximum)
        for count in range(minimum, maximum + 1):
            if count != game.n_players:
                declaration.load(players=count)
        phases = tuple(phase.name for phase in game.phases)
        rules = dict(game.rules)
    label = declaration.params.get("label") or declaration.name.replace("_", " ").title()
    variant = declaration.params.get("variant")
    return GameEntry(
        name=declaration.name,
        label=str(label),
        deck=declaration.deck,
        status=status,
        declared_players=declaration.n_players,
        players_min=bounds[0],
        players_max=bounds[1],
        phases=phases,
        variant=None if variant is None else str(variant),
        rules=rules,
        source=_source_path(declaration.path),
        digest=declaration.digest,
        reason=reason,
    )


def _source_path(path: Path) -> str:
    return path.resolve().relative_to(_PACKAGE_DIR).as_posix()
