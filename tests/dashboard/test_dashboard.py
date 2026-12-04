"""Exercise the shared episode runner and local seat-projected table."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from http.client import HTTPConnection
from threading import Thread
from typing import Any

import numpy as np
import pytest

from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.aif.render_numpy import NumPyRenderer
from gnn_cards.api import LegalActions, Observation
from gnn_cards.core.rng import SeedTree
from gnn_cards.dashboard.__main__ import TableServer
from gnn_cards.dashboard.model_inspection import inspect_model, load_inspected_model
from gnn_cards.dashboard.session import TableError, TableStore
from gnn_cards.dashboard.strategy import PokerHeuristic
from gnn_cards.engine import IllegalActionError, Orchestrator, state_digest
from gnn_cards.games import load_game
from gnn_cards.games.war.hooks import WarHooks

_GAME_STRATEGIES = {
    "baccarat": "baccarat-banker",
    "blackjack": "blackjack-basic",
    "draw5": "first-legal",
    "hanabi": "first-legal",
    "hearts": "first-legal",
    "holdem": "first-legal",
    "klondike": "none",
    "kuhn": "first-legal",
    "leduc": "first-legal",
    "uno": "first-legal",
    "war": "none",
}
_NONPUBLIC_KEYS = {
    "seed", "seed_tree", "deck_order", "private", "payload", "delta", "log", "events",
    "state", "zones", "stock", "card_ids", "history", "pile_faces", "partner_hands",
}


def _assert_safe_projection(value: Any) -> None:
    if isinstance(value, Mapping):
        assert _NONPUBLIC_KEYS.isdisjoint(value)
        for child in value.values():
            _assert_safe_projection(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _assert_safe_projection(child)


@pytest.mark.parametrize("game", ["draw5", "holdem", "war"])
def test_interactive_and_autonomous_episodes_have_identical_replay(game: str) -> None:
    loaded = load_game(game)
    automatic = game == "war"
    if automatic:
        loaded = replace(loaded, hooks=WarHooks(max_battles=16))

    def engine() -> Orchestrator:
        return Orchestrator(
            loaded,
            (FirstLegalAgent(), FirstLegalAgent()),
            SeedTree(root_seed=193),
        )

    expected, expected_state, expected_log = engine().run_episode(0)
    episode = engine().interactive_episode(0, seat=0, pause_automatic=automatic)
    turn = next(episode)
    paced = 0
    with pytest.raises(StopIteration) as stopped:
        while True:
            assert turn.observation.player == 0
            assert turn.automatic == automatic
            if automatic:
                assert turn.legal.actions == ("advance",)
                assert turn.observation.visible["battles"] == paced
                paced += 1
            turn = episode.send(turn.legal.enabled_actions()[0])
    actual, actual_state, actual_log = stopped.value.value
    assert actual.payoffs == expected.payoffs
    assert actual.metadata == expected.metadata
    assert state_digest(actual_state) == state_digest(expected_state)
    assert actual_log.to_json() == expected_log.to_json()
    if automatic:
        assert paced == actual.metadata["steps"]
        assert loaded.hooks.is_terminal(actual_state)


@pytest.mark.parametrize(("game", "strategy"), _GAME_STRATEGIES.items())
def test_every_catalog_game_starts_and_advances(game: str, strategy: str) -> None:
    store = TableStore(seed=20261102)
    table = store.start(game, strategy)
    if game == "blackjack":
        # A natural can settle a legitimate deal before the player is asked to act.
        for _ in range(7):
            if not table["finished"]:
                break
            table = store.start(game, strategy, replaces=table["id"])
    assert table["game"] == game
    assert table["revision"] == 0
    assert not table["finished"] and table["legal"]
    assert table["automatic"] == (game == "war")
    _assert_safe_projection(table)

    if game == "blackjack":
        dealer = next(panel for panel in table["panels"] if panel["title"] == "Dealer")
        assert len(dealer["cards"]) == dealer["hidden"] == 1
        assert dealer["detail"] == ""
    elif game == "klondike":
        columns = [panel for panel in table["panels"] if panel["title"].startswith("Tableau ")]
        assert [panel["hidden"] for panel in columns] == list(range(7))
        assert all(len(panel["cards"]) == 1 for panel in columns)
        assert not table["hand"]
    elif game == "hearts":
        assert table["phase"] == "pass"
        assert len(table["hand"]) == len(table["legal"]) == 13
        assert table["opponent"] == []

    updated = store.act(table["id"], table["revision"], table["legal"][0])
    assert updated["id"] == table["id"]
    assert updated["revision"] == 1
    assert updated["finished"] == (not updated["legal"])
    _assert_safe_projection(updated)


@pytest.mark.parametrize("game", ["baccarat", "blackjack", "hanabi", "hearts", "klondike", "uno"])
def test_specialized_tables_project_the_finished_state(game: str) -> None:
    store = TableStore(seed=91)
    table = store.start(game, _GAME_STRATEGIES[game])
    for _ in range(800):
        if table["finished"]:
            break
        table = store.act(table["id"], table["revision"], table["legal"][0])
    assert table["finished"]
    assert table["legal"] == []
    assert table["payoff"] is not None
    _assert_safe_projection(table)
    if game in {"hanabi", "hearts", "klondike", "uno"}:
        assert table["result_text"]


@pytest.mark.parametrize(
    ("game", "players"),
    [("uno", count) for count in range(2, 5)] + [("hanabi", count) for count in range(2, 6)],
)
def test_seat_ranges_and_mixed_rosters_preserve_seat_projection(game: str, players: int) -> None:
    store = TableStore(seed=81)
    seat = players - 1
    peers = ("first-legal", "last-legal", "first-legal", "first-legal")
    roster = (*peers[:seat], None)
    table = store.start(game, "first-legal", players=players, seat=seat, roster=roster)
    assert table["seat"] == seat
    assert table["players"] == players
    assert table["roster"] == roster
    assert table["legal"]
    assert set(map(str, table["legal"])) <= table["action_labels"].keys()
    if game == "hanabi":
        own = [panel for panel in table["panels"] if panel["title"].startswith("Your card ")]
        partners = [panel for panel in table["panels"] if panel["title"].startswith("Partner ")]
        assert table["hand"] == []
        assert len(own) == (5 if players <= 3 else 4)
        assert all(panel["hidden"] == 1 and panel["cards"] == [] for panel in own)
        assert len(partners) == seat
        assert all(panel["cards"] for panel in partners)
    else:
        label = f"Seat {seat + 1} · You"
        your_count = next(fact for fact in table["facts"] if fact["label"] == label)
        assert table["hand"] and your_count["value"] == f"{len(table['hand'])} cards"
        assert table["opponent"] == []
        assert [panel["title"] for panel in table["panels"]] == ["Discard pile"]
    _assert_safe_projection(table)
    updated = store.act(table["id"], 0, table["legal"][0])
    assert updated["seat"] == seat and updated["revision"] == 1
    _assert_safe_projection(updated)


def test_war_batch_pacing_matches_individual_advances() -> None:
    batched_store = TableStore(seed=61)
    stepped_store = TableStore(seed=61)
    batched = batched_store.start("war", "none", seat=1)
    stepped = stepped_store.start("war", "none", seat=1)
    assert batched["legal"] == ["advance"]
    with pytest.raises(TableError, match="automatic battles"):
        batched_store.act(batched["id"], 0, "advance", steps=33)
    batched = batched_store.act(batched["id"], 0, "advance", steps=3)
    for _ in range(3):
        if stepped["finished"]:
            break
        stepped = stepped_store.act(stepped["id"], stepped["revision"], "advance")
    assert batched["revision"] == 1
    fields = ("phase", "facts", "payoff", "finished", "automatic", "legal", "result_text")
    assert {key: batched[key] for key in fields} == {key: stepped[key] for key in fields}
    assert {fact["label"]: fact["value"] for fact in batched["facts"]}["Battles"] == "3"


def test_mutating_yielded_mask_cannot_enable_an_illegal_action(monkeypatch) -> None:
    game = load_game("kuhn")
    original = type(game.hooks).legal_actions

    def mask(hooks, state, seat):
        legal = original(hooks, state, seat)
        return LegalActions(legal.actions, np.array([True, False]))

    monkeypatch.setattr(type(game.hooks), "legal_actions", mask)
    engine = Orchestrator(game, (FirstLegalAgent(), FirstLegalAgent()), SeedTree(root_seed=9))
    episode = engine.interactive_episode(0, seat=0)
    legal = next(episode).legal
    assert legal.mask is not None
    legal.mask[1] = True
    with pytest.raises(IllegalActionError):
        episode.send(legal.actions[1])


def test_draw_discards_only_selected_cards_and_rejects_stale_actions() -> None:
    store = TableStore(seed=11)
    table = store.start("draw5", "first-legal")
    original = table["hand"]
    assert len(original) == 5
    assert table["opponent"] == []
    assert table["board"] == []
    assert {"seed", "payload", "log", "stock", "private"}.isdisjoint(table)
    with pytest.raises(TableError, match="unavailable"):
        store.act(table["id"], 0, True)
    draw = store.act(table["id"], 0, "check")
    assert draw["phase"] == "draw"
    with pytest.raises(TableError) as stale:
        store.act(table["id"], 0, "check")
    assert stale.value.status == 409
    assert stale.value.table == draw
    betting = store.act(table["id"], 1, 0b00101)
    assert betting["hand"][:3] == [original[1], original[3], original[4]]
    assert len(betting["hand"]) == 5
    assert not betting["opponent"]
    assert "You · Drew 2" in betting["timeline"]
    result = store.act(table["id"], 2, "check")
    assert result["finished"] and result["legal"] == []
    assert len(result["opponent"]) == 5


def test_live_prior_propagates_the_action_the_human_actually_took() -> None:
    store = TableStore(seed=11)
    table = store.start("draw5", "first-legal")
    first = table["analysis"]
    detail = inspect_model(first["model_id"])
    assert first["document_sha256"] == detail["document"]["sha256"]
    assert first["runtime_parser"] == detail["runtime_parser"]
    assert first["runtime_parser"]["version"] == detail["parser_pin"]["tag"].removeprefix("v")
    assert first["prior_source"] == "initial prior"
    assert {row["action"] for row in first["candidates"]} == set(table["legal"])
    draw = store.act(table["id"], 0, "check")
    decision = draw["analysis"]
    assert decision["decision"] == 2
    assert {row["action"] for row in decision["candidates"]} == set(draw["legal"])
    alternative = next(
        row for row in decision["candidates"] if row["policy"] != decision["selected_policy"]
    )
    next_turn = store.act(table["id"], 1, alternative["action"])
    expected = NumPyRenderer(load_inspected_model(first["model_id"])).empirical_prior(
        detail["policy_table"][alternative["policy"]][0],
        [np.asarray(row["posterior"]) for row in decision["factors"]],
    )
    actual = [row["prior"] for row in next_turn["analysis"]["factors"]]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert next_turn["analysis_choices"][-1]["policy"] == alternative["policy"]
    assert next_turn["analysis"]["prior_source"] == "previous action transition"


@pytest.mark.parametrize("game", sorted(_GAME_STRATEGIES.keys() - {"war", "klondike"}))
def test_gnn_peers_can_be_composed_in_later_seats(game: str) -> None:
    store = TableStore(seed=31)
    table = store.start(game, "gnn", seat=0)
    assert table["roster"] == (None,) + ("gnn",) * (table["players"] - 1)
    if table["finished"]:
        assert game == "blackjack"
        return
    action = table["analysis"]["selected_action"]
    assert action in table["legal"]
    updated = store.act(table["id"], table["revision"], action)
    assert updated["revision"] == 1
    _assert_safe_projection(updated)


def test_local_gnn_learning_resumes_only_matching_completed_deals() -> None:
    store = TableStore(seed=31)

    def finish(table: dict[str, Any]) -> dict[int, dict[str, Any]]:
        finished = store.act(table["id"], table["revision"], table["legal"][0])
        assert finished["finished"]
        assert finished["advisor_training_deals"] == table["advisor_training_deals"] + 1
        assert "checkpoint" not in json.dumps(finished)
        return store._sessions[table["id"]].completed_checkpoints()

    peer, advisor = "gnn-learn-b", "gnn-learn-ab"
    first = store.start("baccarat", peer, seat=0, advisor=advisor)
    assert first["advisor"] == advisor and first["roster"] == (None, peer)
    assert first["advisor_training_deals"] == 0
    assert first["advisor_parameter_change"] == {"a": 0.0, "b": 0.0}
    assert not store._sessions[first["id"]].completed_checkpoints()
    first_fit = finish(first)
    assert {seat: checkpoint["episodes"] for seat, checkpoint in first_fit.items()} == {0: 1, 1: 1}
    second = store.start("baccarat", peer, first["id"], seat=0, advisor=advisor)
    assert second["advisor_training_deals"] == 1
    # The carried checkpoint is the fitted model, so its distance from the
    # declared arrays survives the new deal; the joint fit moves B here.
    assert second["advisor_parameter_change"]["b"] > 0
    second_fit = finish(second)
    assert {seat: checkpoint["episodes"] for seat, checkpoint in second_fit.items()} == {0: 2, 1: 2}
    changed = store.start("baccarat", peer, second["id"], seat=1, advisor=advisor)
    assert {seat: checkpoint["episodes"] for seat, checkpoint in finish(changed).items()} == {
        0: 1, 1: 1,
    }
    abandoned = store.start("baccarat", peer, seat=0, advisor=advisor)
    fresh = store.start("baccarat", peer, abandoned["id"], seat=0, advisor=advisor)
    assert {seat: checkpoint["episodes"] for seat, checkpoint in finish(fresh).items()} == {
        0: 1, 1: 1,
    }


def test_holdem_hides_opponent_until_showdown() -> None:
    store = TableStore(seed=12)
    table = store.start("holdem", "first-legal")
    assert table["phase"] == "preflop"
    assert len(table["hand"]) == 2
    assert table["board"] == table["opponent"] == []
    phases = []
    for _ in range(12):
        if table["finished"]:
            break
        phases.append(table["phase"])
        assert table["opponent"] == []
        action = "check" if "check" in table["legal"] else "call"
        table = store.act(table["id"], table["revision"], action)
    assert table["finished"]
    assert set(phases) == {"preflop", "flop", "turn", "river"}
    assert len(table["board"]) == 5
    assert len(table["opponent"]) == 2


def test_holdem_fold_does_not_reveal_opponent_cards() -> None:
    store = TableStore(seed=27)
    table = store.start("holdem", "first-legal")
    folded = store.act(table["id"], table["revision"], "fold")
    assert folded["finished"] and folded["opponent"] == []


def test_uno_opening_discard_is_not_reported_as_a_player_move() -> None:
    store = TableStore(seed=31)
    table = store.start("uno", "first-legal")
    assert not any("Played" in row for row in table["timeline"])


def test_klondike_public_history_uses_the_move_label() -> None:
    store = TableStore(seed=31)
    table = store.start("klondike", "none")
    action = table["legal"][0]
    label = table["action_labels"][str(action)]
    result = store.act(table["id"], table["revision"], action)
    assert f"You · {label}" in result["timeline"]


def test_hearts_public_history_names_the_played_card() -> None:
    store = TableStore(seed=21)
    table = store.start("hearts", "first-legal")
    for _ in range(3):
        table = store.act(table["id"], table["revision"], table["legal"][0])
    assert table["phase"] == "play"
    action = table["legal"][0]
    card = load_game("hearts").spec.card_attributes(action)
    result = store.act(table["id"], table["revision"], action)
    assert f"You · Played {card['rank']}{card['suit']}" in result["timeline"]


def test_toy_poker_public_history_uses_named_actions() -> None:
    store = TableStore(seed=21)
    table = store.start("kuhn", "first-legal")
    result = store.act(table["id"], table["revision"], "pass")
    assert "Pass" in result["timeline"]


def test_draw_heuristic_keeps_its_pair_and_respects_the_mask() -> None:
    cards = [
        {"rank": rank, "suit": suit}
        for rank, suit in (("A", "s"), ("2", "h"), ("7", "c"), ("A", "d"), ("9", "s"))
    ]
    observation = Observation(1, {"phase": "draw"}, {"hand": cards})
    agent = PokerHeuristic()
    assert agent.act(observation, LegalActions(tuple(range(32)))) == 0b10110
    masked = LegalActions((0b10110, 0), np.array([False, True]))
    assert agent.act(observation, masked) == 0


def test_loopback_server_serves_assets_and_requires_same_origin() -> None:
    with TableServer(0, TableStore(seed=31)) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        port = server.server_port
        host = f"127.0.0.1:{port}"
        try:
            connection = HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("GET", "/")
            response = connection.getresponse()
            assert response.status == 200
            assert b"Play table" in response.read()
            assert "frame-ancestors 'none'" in response.getheader("Content-Security-Policy", "")
            for asset in ("/table.css", "/table.js", "/lab.css", "/lab.js"):
                connection.request("GET", asset)
                response = connection.getresponse()
                assert response.status == 200
                assert response.read()
            connection.request("GET", "/api/catalog")
            response = connection.getresponse()
            metadata = json.loads(response.read())
            games = {entry["name"]: entry for entry in metadata["games"]}
            assert games.keys() == _GAME_STRATEGIES.keys()
            assert all(entry["interactive"] and entry["playable"] for entry in games.values())
            assert games["holdem"]["deck"] == games["draw5"]["deck"] == "french52"
            assert "heuristic" in games["draw5"]["strategies"]
            assert (games["uno"]["players_min"], games["uno"]["players_max"]) == (2, 4)
            assert (games["hanabi"]["players_min"], games["hanabi"]["players_max"]) == (2, 5)
            variants = {"gnn-learn-a", "gnn-learn-b", "gnn-learn-ab"}
            assert games["war"]["advisors"] == []
            assert all(set(games[game]["advisors"]) == variants | {"gnn"}
                       for game in games.keys() - {"war"})
            assert all(variants <= set(games[game]["strategies"])
                       for game in games.keys() - {"war", "klondike"})

            connection.request("GET", "/api/models")
            response = connection.getresponse()
            assert response.status == 200
            models = json.loads(response.read())["models"]
            assert {model["game"] for model in models if model["profile"] == "play"} == (
                games.keys() - {"war"}
            )
            model_url = f"/api/models/{models[0]['id']}"
            connection.request("GET", model_url)
            response = connection.getresponse()
            assert response.status == 200
            tensor = json.loads(response.read())["tensors"][0]
            connection.request("GET", f"{model_url}/tensors/{tensor['id']}")
            response = connection.getresponse()
            assert response.status == 200
            assert "values" in json.loads(response.read())

            for path in (
                "/api/models/unknown", f"{model_url}/tensors/unknown", "/api/models/%2e%2e",
            ):
                connection.request("GET", path)
                response = connection.getresponse()
                assert response.status == 404
                assert "error" in json.loads(response.read())

            connection.request("GET", "/api/evidence")
            response = connection.getresponse()
            assert response.status == 200
            reports = json.loads(response.read())["reports"]
            assert reports and all(report["source"]["sha256"] for report in reports)

            headers = {"Content-Type": "application/json", "Origin": "http://other.example"}
            start = {"game": "holdem", "strategy": "first-legal"}
            connection.request("POST", "/api/start", body=json.dumps(start), headers=headers)
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            connection.request("GET", "/api/catalog", headers={"Host": "other.example"})
            response = connection.getresponse()
            assert response.status == 403
            response.read()
            headers["Origin"] = f"http://{host}"

            for overrides in (
                {"players": True}, {"players": "2"}, {"players": 3}, {"seat": False},
                {"seat": 2}, {"roster": "first-legal"}, {"roster": [None, True]},
                {"roster": [None]}, {"roster": [None, None]},
                {"roster": ["first-legal", None]}, {"roster": [None, "blackjack-basic"]},
                {"strategy": "blackjack-basic"}, {"seed": 31}, {"advisor": True},
                {"advisor": "neural-rl"},
            ):
                bad_start = json.dumps(start | overrides)
                connection.request("POST", "/api/start", body=bad_start, headers=headers)
                response = connection.getresponse()
                assert response.status == 400, overrides
                error = json.loads(response.read())
                assert set(error) == {"error"}

            connection.request("POST", "/api/start", body=json.dumps(start), headers=headers)
            response = connection.getresponse()
            assert response.status == 201
            table = json.loads(response.read())
            assert table["legal"] and not table["opponent"]
            _assert_safe_projection(table)
            move = {"id": table["id"], "revision": table["revision"], "action": "call"}
            for overrides in (
                {"revision": False}, {"revision": -1}, {"revision": "0"}, {"action": True},
                {"action": 1.0}, {"action": "unavailable"}, {"steps": False}, {"steps": 0},
                {"steps": 2}, {"private": True},
            ):
                connection.request(
                    "POST", "/api/act", body=json.dumps(move | overrides), headers=headers
                )
                response = connection.getresponse()
                assert response.status == 400, overrides
                assert set(json.loads(response.read())) == {"error"}

            connection.request("POST", "/api/act", body=json.dumps(move), headers=headers)
            response = connection.getresponse()
            assert response.status == 200
            advanced = json.loads(response.read())
            assert advanced["revision"] == table["revision"] + 1
            _assert_safe_projection(advanced)

            connection.request("POST", "/api/act", body=json.dumps(move), headers=headers)
            response = connection.getresponse()
            assert response.status == 409
            assert json.loads(response.read())["table"] == advanced

            roster = ["first-legal", "last-legal", None]
            mixed = {"game": "hanabi", "strategy": "first-legal", "players": 3,
                     "seat": 2, "roster": roster, "advisor": "gnn-learn-a"}
            connection.request("POST", "/api/start", body=json.dumps(mixed), headers=headers)
            response = connection.getresponse()
            assert response.status == 201
            composed = json.loads(response.read())
            assert (composed["players"], composed["seat"], composed["roster"]) == (3, 2, roster)
            assert composed["advisor"] == "gnn-learn-a"
            assert composed["hand"] == [] and composed["legal"]
            _assert_safe_projection(composed)
            connection.close()
        finally:
            server.shutdown()
            worker.join(timeout=5)


def test_parameter_change_is_reported_only_for_fitted_families() -> None:
    store = TableStore(seed=37)
    fixed = store.start("kuhn", "gnn-learn-b", seat=0, advisor="gnn")
    assert fixed["advisor_parameter_change"] is None
    a_only = store.start("kuhn", "gnn-learn-b", seat=0, advisor="gnn-learn-a")
    assert a_only["advisor_parameter_change"] == {"a": 0.0, "b": None}
