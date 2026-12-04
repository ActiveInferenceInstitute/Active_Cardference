"""The shared inventory follows packaged data and the real game loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gnn_cards.catalog import build_catalog
from gnn_cards.core.deck import describe_deck_recipe, load_deck
from gnn_cards.decks import available_decks
from gnn_cards.games import (
    GameLoadError,
    GameScaffoldError,
    available_games,
    load_game,
    read_game_declaration,
)


def test_catalog_resolves_named_and_game_deck_recipes() -> None:
    catalog = build_catalog()
    decks = {entry.recipe: entry for entry in catalog.decks}
    assert set(decks) == set(available_decks()) | {entry.deck for entry in catalog.games}
    for entry in decks.values():
        spec = load_deck(entry.recipe)
        assert (entry.n_types, entry.n_instances) == (spec.n_types, spec.n_instances)
        assert entry.attributes == spec.attributes
        assert set(entry.parents) <= decks.keys()
    for recipe in ("euchre24", "piquet32", "joker54"):
        assert decks[recipe].parents == ("french52",)
        assert decks[recipe].source == f"decks/{recipe}.yaml"
    assert not decks["tarot78"].parents  # a local product supplies its filter
    shoe = decks["repeat(french52,6)"]
    assert shoe.parents == ("french52",)
    assert shoe.operation == "repeat"
    assert shoe.source is None
    assert shoe.n_instances == 6 * decks["french52"].n_instances


def test_catalog_playability_and_player_bounds_use_the_real_loader() -> None:
    catalog = build_catalog()
    assert tuple(entry.name for entry in catalog.games) == available_games()
    for entry in catalog.games:
        declaration = read_game_declaration(entry.name)
        assert entry.declared_players == declaration.n_players
        assert entry.deck == declaration.deck
        assert entry.digest == declaration.digest
        assert entry.source == f"games/{entry.name}/game.yaml"
        if entry.playable:
            game = load_game(entry.name)
            assert entry.status == "playable"
            assert (entry.players_min, entry.players_max) == declaration.player_bounds
            assert game.n_players == entry.declared_players
            assert entry.rules == game.rules
            assert entry.phases == tuple(phase.name for phase in game.phases)
            minimum, maximum = declaration.player_bounds
            for count in range(minimum, maximum + 1):
                selected = load_game(entry.name, players=count)
                assert selected.n_players == selected.hooks.n_players == count
                assert selected.digest == game.digest
        else:
            assert entry.status == "scaffold"
            assert entry.players_min is entry.players_max is None
            assert entry.reason
            with pytest.raises(GameScaffoldError):
                load_game(entry.name)
    payload = json.loads(json.dumps(catalog.to_dict()))
    assert payload["games"][0]["playable"] == catalog.games[0].playable
    assert payload["decks"][0]["parents"] == list(catalog.decks[0].parents)


@pytest.mark.parametrize(
    "game,players",
    [("hanabi", 1), ("hanabi", 6), ("uno", 1), ("uno", 5), ("uno", True),
     ("uno", 2.0), ("kuhn", 3)],
)
def test_invalid_seat_selection_fails_early(game: str, players: int) -> None:
    with pytest.raises(GameLoadError, match="players must be an integer from"):
        load_game(game, players=players)


@pytest.mark.parametrize(
    "bounds,reason",
    [
        ("players_min: 2\n", "missing required key 'players_max'"),
        ("players_max: 4\n", "missing required key 'players_min'"),
        ("players_min: 3\nplayers_max: 4\n", "bounds must contain the default"),
        ("players_min: 2\nplayers_max: 1\n", "bounds must contain the default"),
        ("players_min: 2\nplayers_max: 4\nn_players: 2\n", "supplied by the seat configuration"),
    ],
)
def test_malformed_seat_declarations_fail_early(tmp_path: Path, bounds: str, reason: str) -> None:
    path = tmp_path / "uno" / "game.yaml"
    path.parent.mkdir()
    path.write_text("game: uno\ndeck: uno108\nplayers: 2\n" + bounds)
    with pytest.raises(GameLoadError, match=reason):
        read_game_declaration("uno", games_root=tmp_path)


def test_missing_hooks_distinguishes_declared_phases_from_scaffold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gnn_cards.games.uno import hooks

    monkeypatch.setattr(hooks, "build_hooks", None)
    path = tmp_path / "uno" / "game.yaml"
    path.parent.mkdir()
    declaration = "game: uno\ndeck: uno108\nplayers: 2\nhooks: hooks.py\n"
    path.write_text(declaration + "phases: deal, play\n")
    with pytest.raises(GameLoadError, match="no build_hooks") as failure:
        load_game("uno", games_root=tmp_path)
    assert not isinstance(failure.value, GameScaffoldError)
    path.write_text(declaration + "phases: []\n")
    with pytest.raises(GameScaffoldError, match="no build_hooks"):
        load_game("uno", games_root=tmp_path)


def test_explicitly_empty_phases_cannot_hide_an_engine_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "kuhn" / "game.yaml"
    path.parent.mkdir()
    path.write_text("game: kuhn\ndeck: kuhn3\nplayers: 2\nphases: []\nhooks: hooks.py\n")
    with pytest.raises(GameLoadError, match="declares phases"):
        load_game("kuhn", games_root=tmp_path)


def test_nested_recipe_lineage_ignores_predicate_and_local_attribute_terms() -> None:
    recipe = describe_deck_recipe("union(filter(french52, rank in 7..A),repeat(french52,2))")
    assert recipe.operation == "union"
    assert recipe.parents == ("french52",)
