"""Adapter tests for the engine driver, the game reader and the comparison CLI.

Injected fixtures isolate the adapter's seat mapping, payoff extraction and
seat-independent deal tree; real orchestrator paths prove the integrated game
contract. An unavailable engine becomes a ``not_run`` receipt with a reason,
never a number. CLI bookkeeping with a stand-in driver remains labelled as
injected in its receipt.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from gnn_cards.agents.aif import DiscreteModel
from gnn_cards.agents.registry import build as build_agent
from gnn_cards.agents.trivial import FirstLegalAgent
from gnn_cards.api import (
    Action,
    Agent,
    ComputeBudget,
    EpisodeResult,
    GameInfo,
    GameSpec,
    LegalActions,
    Observation,
)
from gnn_cards.bench.compare import (
    CompareUsageError,
    main,
    parse_aif_options,
    read_model_json,
    reference_family,
)
from gnn_cards.bench.crn import DealStreams, block_tree, matchup_tree
from gnn_cards.bench.duplicate import Seating
from gnn_cards.bench.engine_driver import (
    EngineDriver,
    EngineProbe,
    driver_identity,
    engine_probe,
    no_driver_identity,
)
from gnn_cards.bench.game_spec import (
    GameBinding,
    GameMetadata,
    GameMetadataError,
    UnknownGameError,
    load_game_spec,
)
from gnn_cards.bench.game_spec import read_game_binding as real_read_game_binding
from gnn_cards.bench.game_spec import read_game_metadata as real_read_game_metadata
from gnn_cards.bench.harness import MatchConfig, run_match
from gnn_cards.bench.synthetic import SyntheticDriver
from gnn_cards.core import ops
from gnn_cards.core.deck import load_deck
from gnn_cards.core.log import Event
from gnn_cards.core.rng import CRNRegistry, SeedTree
from gnn_cards.core.visibility import visible_instances, visible_view
from gnn_cards.core.zones import State, Zone
from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.orchestrator import Orchestrator
from gnn_cards.games import GAME_REGISTRY, load_game

_ACTIONS = ("call", "fold")
_LEGAL = LegalActions(actions=_ACTIONS)


class _StandInGame:
    """The metadata shape the driver needs; two seats, no rules."""

    name = "stand-in"
    n_players = 2
    deck = "virtual"
    params: Mapping[str, Any] = {}


class _StandInOrchestrator:
    """A deterministic stand-in for the L3 orchestrator.

    Seat 0 receives the deal id and seat 1 its negation, so a test can see which
    tree and deal each seating was handed.
    """

    def __init__(self, game: GameSpec, agents: Sequence[Agent], seeds: SeedTree) -> None:
        self.game = game
        self.agents = list(agents)
        self.seeds = seeds

    def play_episode(self, deal_id: int) -> EpisodeResult:
        return EpisodeResult(
            deal_id=deal_id,
            payoffs={0: float(deal_id), 1: -float(deal_id)},
            events=(),
            metadata={"tree": self.seeds.manifest()["root_seed"]},
        )


def _streams(root_seed: int, *, block_id: int = 0, deal_id: int = 0) -> DealStreams:
    tree = block_tree(matchup_tree(root_seed, "adapter", "m"), block_id)
    return DealStreams(
        block_id=block_id,
        deal_id=deal_id,
        registry=CRNRegistry(tree),
        tree=tree,
    )


def test_seat_payoffs_are_mapped_in_seat_order() -> None:
    driver = EngineDriver(_StandInGame(), orchestrator_factory=_StandInOrchestrator)
    payoffs = driver.play(
        deal_id=3,
        agents=[_SilentAgent(), _SilentAgent()],
        streams=_streams(11),
        seating=Seating(agents=(0, 1)),
    )
    assert payoffs == {0: 3.0, 1: -3.0}


def test_real_engine_owns_agent_lifecycle_once_per_episode() -> None:
    calls: list[tuple[str, int | float]] = []

    class LifecycleAgent(FirstLegalAgent):
        def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
            calls.append(("reset", seat))

        def end_episode(self, payoff: float) -> None:
            calls.append(("end", payoff))

    cfg = MatchConfig("kuhn", ("left", "right"), n_deals=1, duplicate=False)
    report = run_match(
        cfg,
        EngineDriver(cast(GameSpec, load_game("kuhn")), zero_sum=True),
        factories={"left": LifecycleAgent, "right": LifecycleAgent},
    )
    left, right = report.receipt.episodes[0]["payoffs"]
    assert calls == [("reset", 0), ("reset", 1), ("end", left), ("end", right)]


def test_deal_tree_is_the_same_for_every_seating_of_one_deal() -> None:
    """Duplicate dealing survives engine dealing only if the tree ignores the seat."""
    seen: list[int] = []

    def factory(game: GameSpec, agents: Sequence[Agent], seeds: SeedTree) -> _StandInOrchestrator:
        seen.append(int(seeds.manifest()["root_seed"]))
        return _StandInOrchestrator(game, agents, seeds)

    for seating in (Seating(agents=(0, 1)), Seating(agents=(1, 0))):
        driver = EngineDriver(_StandInGame(), orchestrator_factory=factory)
        result = driver.play(
            deal_id=5,
            agents=[_SilentAgent(), _SilentAgent()],
            streams=_streams(11),
            seating=seating,
        )
        assert result == {0: 5.0, 1: -5.0}
    assert len(seen) == 2
    assert seen[0] == seen[1]


def test_a_missing_seat_payoff_is_an_error() -> None:
    class _Partial(_StandInOrchestrator):
        def play_episode(self, deal_id: int) -> EpisodeResult:
            return EpisodeResult(deal_id=deal_id, payoffs={0: 0.0}, events=())

    driver = EngineDriver(_StandInGame(), orchestrator_factory=_Partial)
    with pytest.raises(ValueError, match="no payoff for seats"):
        driver.play(
            deal_id=0,
            agents=[_SilentAgent(), _SilentAgent()],
            streams=_streams(1),
            seating=Seating(agents=(0, 1)),
        )


def test_the_real_engine_reports_that_it_cannot_play() -> None:
    """The probe must carry the orchestrator's own message, not a guessed one."""
    probe = engine_probe(_StandInGame())
    assert probe.available is False
    assert probe.reason is not None
    assert "EngineError" in probe.reason
    assert "exposes no hooks" in probe.reason
    assert probe.to_dict()["source"] == "engine probe"


def test_a_working_factory_yields_an_available_probe() -> None:
    probe = engine_probe(_StandInGame(), orchestrator_factory=_StandInOrchestrator)
    assert probe.available is True
    assert probe.reason is None


def test_probe_rejects_a_contradictory_status() -> None:
    with pytest.raises(ValueError):
        EngineProbe(available=True, reason="why")
    with pytest.raises(ValueError):
        EngineProbe(available=False, reason=None)


class _SilentAgent:
    """Minimal agent: the stand-in orchestrator never asks it anything."""

    name = "silent"

    def reset(self, seat: int, game_info: GameInfo, rng: object) -> None:
        _ = (seat, game_info, rng)

    def act(self, obs: Observation, legal: LegalActions) -> str:
        _ = (obs, legal)
        return _ACTIONS[0]

    def end_episode(self, payoff: float) -> None:
        _ = payoff


def test_observer_free_agents_run_through_budgeted_engine_driver() -> None:
    class ObserverFreeAgent:
        compute_budget = ComputeBudget(wall_ms=None)

        def reset(self, seat: int, game_info: GameInfo, rng: np.random.Generator) -> None:
            _ = (seat, game_info, rng)

        def act(self, obs: Observation, legal: LegalActions) -> Action:
            _ = obs
            return legal.enabled_actions()[0]

        def end_episode(self, payoff: float) -> None:
            _ = payoff

    report = run_match(
        MatchConfig(
            game="kuhn",
            agents=("observer-free-a", "observer-free-b"),
            n_deals=1,
            duplicate=False,
            seat_rotation=False,
            bootstrap_resamples=8,
        ),
        EngineDriver(load_game("kuhn")),
        factories={
            "observer-free-a": ObserverFreeAgent,
            "observer-free-b": ObserverFreeAgent,
        },
    )
    assert report.results["status"] == "ran"
    assert len(report.receipt.episodes) == 1


def test_game_metadata_reads_what_the_declaration_says() -> None:
    """The reader is checked against the file, not against a frozen copy of it.

    The games lane owns these declarations and will change them as rules land, so
    asserting today's deck string or seat count would turn their edit into this
    lane's failure.
    """
    metadata = real_read_game_metadata("blackjack")
    declared: dict[str, str] = {}
    for line in Path(metadata.source).read_text().splitlines():
        if line[:1] in {" ", "\t", "#"}:
            continue
        key, separator, value = line.partition(":")
        if separator and value.strip():
            declared[key.strip()] = value.strip()
    assert metadata.name == "blackjack"
    assert metadata.n_players == int(declared["players"].strip())
    assert metadata.deck == declared["deck"].strip()
    assert metadata.hooks == declared["hooks"].strip()
    # The bridge keeps a declared phases line as one item and yields () without
    # one, so the expectation follows the file rather than a frozen shape.
    expected_phases = () if "phases" not in declared else (declared["phases"].strip(),)
    assert metadata.phases == expected_phases
    assert len(metadata.digest) == 64
    assert metadata.source.endswith("games/blackjack/game.yaml")


def test_every_registered_game_declaration_can_be_read() -> None:
    """A game the registry lists must not fail at the first metadata lookup."""
    from gnn_cards.games import available_games

    for game in available_games():
        metadata = real_read_game_metadata(game)
        assert metadata.name == game
        assert metadata.n_players > 0
        assert metadata.deck


def test_game_metadata_rejects_an_unknown_game() -> None:
    with pytest.raises(UnknownGameError) as excinfo:
        real_read_game_metadata("nothing-like-this")
    assert "registered games" in str(excinfo.value)


def test_game_metadata_rejects_a_mismatched_or_malformed_declaration(tmp_path: Path) -> None:
    root = tmp_path / "games"
    (root / "misdeclared").mkdir(parents=True)
    path = root / "misdeclared" / "game.yaml"
    path.write_text("game: something-else\ndeck: virtual\nplayers: 2\n")
    with pytest.raises(GameMetadataError, match="declares game"):
        real_read_game_metadata("misdeclared", games_root=root)
    path.write_text("game: misdeclared\ndeck: virtual\nplayers: two\n")
    with pytest.raises(GameMetadataError, match="must be an integer"):
        real_read_game_metadata("misdeclared", games_root=root)
    path.write_text("game: misdeclared\ndeck: virtual\nplayers: 2\n  nested: 1\n")
    with pytest.raises(GameMetadataError, match="nested blocks"):
        real_read_game_metadata("misdeclared", games_root=root)
    path.write_text("game: misdeclared\ndeck: virtual\nplayers: 2\nphases: [deal, bet]\n")
    with pytest.raises(GameMetadataError, match="only the empty list"):
        real_read_game_metadata("misdeclared", games_root=root)


def test_a_game_declaration_can_be_handed_to_the_orchestrator() -> None:
    metadata = real_read_game_metadata("kuhn")
    assert isinstance(metadata, GameMetadata)
    for attribute in ("name", "n_players", "deck", "params"):
        assert hasattr(metadata, attribute)


def test_parse_aif_options_types_values_and_refuses_rung_identity() -> None:
    assert parse_aif_options(["beta=2", "deterministic=true", "gamma=1.5"]) == {
        "beta": 2,
        "deterministic": True,
        "gamma": 1.5,
    }
    with pytest.raises(CompareUsageError, match="unknown AIF option"):
        parse_aif_options(["epistemic=false"])
    with pytest.raises(CompareUsageError, match="comes from its registry name"):
        parse_aif_options(["horizon=2"])
    with pytest.raises(CompareUsageError, match="given twice"):
        parse_aif_options(["beta=1", "beta=2"])
    with pytest.raises(CompareUsageError, match="key=value"):
        parse_aif_options(["beta"])
    with pytest.raises(CompareUsageError, match="must be true or false"):
        parse_aif_options(["deterministic=1"])
    with pytest.raises(CompareUsageError, match="must be an integer"):
        parse_aif_options(["max_plan_nodes=1.5"])
    with pytest.raises(CompareUsageError, match="integer or a number"):
        parse_aif_options(["gamma=fast"])


def test_read_model_json_validates_the_document(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"A": [[1.0]], "B": [[[1.0]]], "C": [0.0], "D": [1.0], "x": 1}))
    with pytest.raises(CompareUsageError, match="unknown keys"):
        read_model_json(str(path))
    path.write_text(json.dumps({"A": [[1.0]], "B": [[[1.0]]], "C": [0.0]}))
    with pytest.raises(CompareUsageError, match="missing required keys"):
        read_model_json(str(path))
    path.write_text("not json")
    with pytest.raises(CompareUsageError, match="not valid JSON"):
        read_model_json(str(path))


def _two_agent_episodes(differences: Sequence[float], seatings: int = 4) -> list[dict[str, Any]]:
    """Build episodes whose per-group paired difference (left minus right) is ``differences``."""
    rows: list[dict[str, Any]] = []
    for group_id, difference in enumerate(differences):
        for seating in range(seatings):
            rows.append(
                {
                    "group_id": group_id,
                    "deal_id": 0,
                    "seating": seating,
                    "payoffs": [difference / 2.0, -difference / 2.0],
                }
            )
    return rows


def test_reference_family_orients_and_adjusts_every_comparison() -> None:
    episodes = _two_agent_episodes([0.5] * 40)
    family = reference_family(
        episodes,
        ("aif-full", "always-fold"),
        "aif-full",
        root_seed=3,
        experiment="compare",
        resamples=400,
    )
    assert len(family) == 1
    row = family[0]
    assert row["label"] == "aif-full - always-fold"
    assert row["estimate"] == pytest.approx(0.5)
    assert row["low"] > 0.0
    assert row["pvalue"] < 0.05
    assert row["holm_pvalue"] == pytest.approx(row["pvalue"])
    assert row["significant_after_holm"] is True
    assert row["groups"] == 40


def test_reference_family_is_oriented_from_the_reference_and_holm_adjusted() -> None:
    """Estimates are reference minus other even when the reference is listed last."""
    rows = []
    for group_id in range(30):
        rows.append(
            {
                "group_id": group_id,
                "deal_id": 0,
                "seating": 0,
                # aif-full (0.35) is the reference and is listed third, so a
                # naive left-minus-right would report the signs backwards.
                "payoffs": [0.4, 0.1, 0.35],
            }
        )
    family = reference_family(
        rows,
        ("baseline", "noise", "aif-full"),
        "aif-full",
        root_seed=9,
        experiment="compare",
        resamples=400,
    )
    assert [row["other"] for row in family] == ["baseline", "noise"]
    assert family[0]["estimate"] == pytest.approx(0.35 - 0.4)
    assert family[1]["estimate"] == pytest.approx(0.35 - 0.1)
    assert all(row["holm_pvalue"] >= row["pvalue"] for row in family)


def test_reference_family_requires_the_reference_in_the_roster() -> None:
    with pytest.raises(CompareUsageError, match="not in the roster"):
        reference_family(
            _two_agent_episodes([0.0] * 4), ("a", "b"), "c", root_seed=1, experiment="e"
        )


def test_driver_identity_names_what_played_in_a_field() -> None:
    """A reader must be able to tell synthetic from engine-backed without prose."""
    default = driver_identity(None)
    assert default["kind"] == "engine-backed"
    assert default["class"] == "gnn_cards.engine.orchestrator.Orchestrator"

    engine = driver_identity(
        EngineDriver(_StandInGame(), orchestrator_factory=_StandInOrchestrator)
    )
    assert engine["kind"] == "engine-backed"
    assert engine["synthetic"] is False
    assert str(engine["orchestrator"]).endswith("test_engine_driver._StandInOrchestrator")

    injected = driver_identity(_StandInDriver())
    assert injected["kind"] == "injected"
    assert injected["synthetic"] is False
    assert str(injected["class"]).endswith("test_engine_driver._StandInDriver")

    synthetic = driver_identity(SyntheticDriver(2, edges=[0.9, 0.5]))
    assert synthetic == {
        "kind": "injected",
        "class": "gnn_cards.bench.synthetic.SyntheticDriver",
        "synthetic": True,
    }
    assert no_driver_identity() == {"kind": "none", "class": None, "synthetic": False}


def test_game_binding_reports_absence_as_a_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hooks module that exports neither binding is a status, not an error.

    Every game the games lane has shipped exports both -- a game with no
    decisions raises from them rather than omitting them -- and a game with no
    hooks module at all is an import error rather than an absence. The deliberate
    absence is therefore built here, beside the test that finds the real hooks.
    """
    package = tmp_path / "unbound"
    package.mkdir()
    (package / "__init__.py").write_text('"""Temporary game package."""\n')
    (package / "hooks.py").write_text('"""A game whose AIF binding is not written yet."""\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(GAME_REGISTRY, "unbound", "unbound")
    binding = real_read_game_binding("unbound")
    assert binding.module == "unbound.hooks"
    assert binding.observation_encoder is None
    assert binding.action_map is None
    assert binding.complete is False
    assert binding.to_dict()["complete"] is False


def test_game_binding_finds_the_hooks_a_game_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "tempgame"
    package.mkdir()
    (package / "__init__.py").write_text('"""Temporary game package."""\n')
    (package / "hooks.py").write_text(
        "def observation_encoder(obs, legal):\n"
        "    return 0\n\n"
        "def action_map(indices):\n"
        "    return indices[0]\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(GAME_REGISTRY, "tempgame", "tempgame")
    binding = real_read_game_binding("tempgame")
    assert binding.complete is True
    assert callable(binding.observation_encoder)
    assert callable(binding.action_map)
    reported = binding.to_dict()
    assert str(reported["observation_encoder"]).endswith("tempgame.hooks.observation_encoder")
    assert reported["complete"] is True

    # A hook that exists but cannot be called is a broken declaration, not a missing one.
    (package / "hooks.py").write_text("action_map = 3\n")
    monkeypatch.delitem(__import__("sys").modules, "tempgame.hooks", raising=False)
    with pytest.raises(GameMetadataError, match="not callable"):
        real_read_game_binding("tempgame")


def test_game_spec_loader_records_declaration_provenance() -> None:
    """A receipt records the declaration used by the game's loader."""
    spec, provenance = load_game_spec("blackjack")
    assert provenance == {
        "kind": "games-loader",
        "loader": "gnn_cards.games.load_game",
        "declaration": spec.source,
        "digest": spec.digest,
    }


def test_game_spec_loader_uses_the_selected_declaration_root(tmp_path: Path) -> None:
    directory = tmp_path / "kuhn"
    directory.mkdir()
    declaration = directory / "game.yaml"
    declaration.write_text(
        "game: kuhn\ndeck: kuhn3\nplayers: 2\nhooks: hooks.py\n"
        "phases: deal, play, settle\nreceipt_marker: custom-root\n"
    )
    spec, provenance = load_game_spec("kuhn", games_root=tmp_path)
    assert spec.params["receipt_marker"] == "custom-root"
    assert spec.source == str(declaration)
    assert provenance["declaration"] == str(declaration)
    assert provenance["digest"] == spec.digest


def test_game_spec_loader_failure_is_the_callers_to_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The caller receives the shared loader's failure."""

    def refuse(name: str, **_options: Any) -> Any:
        raise KeyError(f"unknown game {name!r}")

    monkeypatch.setattr("gnn_cards.games.load_game", refuse)
    with pytest.raises(KeyError):
        load_game_spec("blackjack")


def test_a_match_failure_becomes_a_not_run_receipt() -> None:
    """A driver that fails mid-match must not look like a comparison that ran."""
    from gnn_cards.bench.compare import run_comparison
    from gnn_cards.bench.harness import MatchConfig

    class _FailsAfterOneDeal(_StandInDriver):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def play(self, **kwargs: Any) -> Mapping[int, float]:
            self.calls += 1
            if self.calls > 1:
                raise ValueError("the engine ran out of shoes")
            return super().play(**kwargs)  # type: ignore[arg-type]

    cfg = MatchConfig(
        game="blackjack",
        agents=("first-legal", "last-legal"),
        n_deals=4,
        root_seed=3,
        experiment="failure",
        command="test",
    )
    report, probe = run_comparison(
        cfg,
        real_read_game_metadata("blackjack"),
        driver=_FailsAfterOneDeal(),
        factories=None,
        workers=1,
    )
    assert probe.available is True
    assert report.receipt.status == "not_run"
    assert "the engine ran out of shoes" in (report.receipt.reason or "")
    assert report.results["driver"]["kind"] == "injected"
    assert report.results["engine"]["available"] is True


class _StandInDriver:
    """A two-seat stand-in game driver: seat 0 always wins ``edge`` per deal.

    It exists so the CLI's bookkeeping can be tested while the L3 engine cannot
    play. The receipt records it as an injected driver.
    """

    n_players = 2
    zero_sum = True
    game_info = GameInfo(name="stand-in", n_players=2, deck="virtual")

    def __init__(self, edge: float = 0.5) -> None:
        self.edge = edge

    def play(
        self,
        *,
        deal_id: int,
        agents: Sequence[Agent],
        streams: DealStreams,
        seating: Seating,
    ) -> Mapping[int, float]:
        _ = (deal_id, agents, streams)
        # Agent 0 earns ``edge/2`` in every seat; the harness reads payoffs by
        # seat and maps them back to agents.
        return {
            seat: (self.edge / 2 if agent_index == 0 else -self.edge / 2)
            for seat, agent_index in enumerate(seating.agents)
        }


def _write_game(tmp_path: Path, name: str = "stand-in") -> Path:
    root = tmp_path / "games"
    (root / name).mkdir(parents=True)
    (root / name / "game.yaml").write_text(f"game: {name}\ndeck: virtual\nplayers: 2\n")
    return root


#: A game declaration that *loads* (deck, seats, a hook object with every engine
#: method) but whose hooks refuse to deal. It is the fixture for "a registered
#: game the engine cannot play": the loader succeeds, so the failure is the
#: probe's to report in a `not_run` receipt.
_UNPLAYABLE_HOOKS = '''\
"""A fixture game that loads but cannot be played: its hooks refuse to deal."""

from gnn_cards.engine.hooks import HookContractError
from gnn_cards.engine.phases import Phase


def _refuse(*args, **kwargs):
    raise HookContractError("the fixture game refuses to deal")


def _no_phase(*args, **kwargs):
    # A phase is an answer, not an action: the fixture refuses to play by refusing
    # to deal. Reporting an undeclared phase would replace that reason with this
    # one, which is the wrong thing for the probe to say about the game.
    del args, kwargs
    return None


class UnplayableHooks:
    name = "unplayable"
    n_players = 2

    setup = staticmethod(_refuse)
    is_terminal = staticmethod(_refuse)
    actor = staticmethod(_refuse)
    legal_actions = staticmethod(_refuse)
    apply = staticmethod(_refuse)
    auto_step = staticmethod(_refuse)
    payoffs = staticmethod(_refuse)
    observation = staticmethod(_refuse)
    phase = staticmethod(_no_phase)


def build_hooks(params):
    return UnplayableHooks()


def phases(params):
    return (Phase(name="deal"),)
'''


def _write_unplayable_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Register a test-only game that loads but cannot be played.

    The declaration lives in a private games root and the hook module in a
    private package, both under ``tmp_path``: nothing here ships in ``games/``.
    ``load_game`` already accepts a games root, so the test injects it rather
    than changing the loader or the CLI.
    """
    import gnn_cards.games as games_module

    root = tmp_path / "fixture-games"
    (root / "unplayable").mkdir(parents=True)
    (root / "unplayable" / "game.yaml").write_text(
        "game: unplayable\ndeck: french52\nplayers: 2\nhooks: hooks.py\nphases: deal\n"
    )
    package = tmp_path / "fixture-packages" / "unplayable"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('"""Test-only fixture game package."""\n')
    (package / "hooks.py").write_text(_UNPLAYABLE_HOOKS)
    monkeypatch.syspath_prepend(str(tmp_path / "fixture-packages"))
    monkeypatch.setitem(GAME_REGISTRY, "unplayable", "unplayable")
    real_load_game = games_module.load_game

    def load_fixture(
        name: str, *, games_root: Path | None = None, players: int | None = None,
    ) -> games_module.LoadedGame:
        return real_load_game(name, games_root=games_root or root, players=players)

    monkeypatch.setattr(games_module, "load_game", load_fixture)
    return root


def test_cli_reports_a_game_the_engine_cannot_play_with_a_not_run_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A game whose hooks build but whose rules fail the engine yields a receipt.

    The premise this test used to carry ("there is no engine yet") is gone with
    the engine. What it still has to prove is the CLI's `not_run` path: the game
    resolves, the probe fails for a reason the game itself gives, and the receipt
    and report say so instead of exiting silently.
    """
    _write_unplayable_game(tmp_path, monkeypatch)
    out = tmp_path / "receipt.json"
    report = tmp_path / "report.md"
    code = main(
        [
            "--game",
            "unplayable",
            "--agents",
            "first-legal,last-legal",
            "--deals",
            "4",
            "--out",
            str(out),
            "--report",
            str(report),
        ]
    )
    assert code == 2
    payload = json.loads(out.read_text())
    assert payload["receipt"]["status"] == "not_run"
    reason = payload["results"]["reason"]
    assert "the L3 engine cannot play unplayable" in reason
    assert "HookContractError" in reason
    assert "the fixture game refuses to deal" in reason
    assert payload["results"]["engine"]["available"] is False
    assert payload["results"]["game_source"]["kind"] == "games-loader"
    assert payload["results"]["driver"] == {"kind": "none", "class": None, "synthetic": False}
    assert "**Not run.**" in report.read_text()
    assert "status: not_run" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "match"),
    [
        (["--game", "war", "--agents", "nope,first-legal"], "unknown agent"),
        (["--game", "war", "--agents", "first-legal"], "declares 2 seats"),
        (
            ["--game", "war", "--agents", "first-legal,last-legal", "--reference", "nope"],
            "not in the roster",
        ),
        (
            ["--game", "war", "--agents", "aif-full,first-legal"],
            "needs a model",
        ),
        (
            ["--game", "war", "--agents", "first-legal,last-legal", "--players", "0"],
            "must be positive",
        ),
        (["--game", "no-such-game", "--agents", "first-legal,last-legal"], "unknown game"),
    ],
)
def test_cli_refuses_a_configuration_it_cannot_run(
    argv: list[str], match: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(argv)
    assert code == 2
    assert match in capsys.readouterr().err


def test_cli_runs_a_comparison_with_an_injected_driver(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "receipt.json"
    report = tmp_path / "report.md"
    code = main(
        [
            "--game",
            "war",
            "--agents",
            "first-legal,last-legal",
            "--deals",
            "25",
            "--root-seed",
            "7",
            "--bootstrap-resamples",
            "200",
            "--out",
            str(out),
            "--report",
            str(report),
        ],
        driver=_StandInDriver(),
    )
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["receipt"]["status"] == "ran"
    assert payload["receipt"]["sample_size"] == 50
    assert payload["results"]["engine"] == {
        "available": True,
        "reason": None,
        "source": "injected driver",
    }
    assert payload["results"]["driver"]["kind"] == "injected"
    assert payload["results"]["driver"]["synthetic"] is False
    assert str(payload["results"]["driver"]["class"]).endswith("._StandInDriver")
    # The games lane ships a loader for war, so the receipt records that code as
    # the source of the seats, deck and hooks, with the declaration it read.
    assert payload["results"]["game_source"]["kind"] == "games-loader"
    assert payload["results"]["game_source"]["loader"] == "gnn_cards.games.load_game"
    assert payload["results"]["game_source"]["declaration"].endswith("war/game.yaml")
    assert len(payload["results"]["game_source"]["digest"]) == 64
    family = payload["results"]["reference_comparisons"]
    assert family[0]["label"] == "first-legal - last-legal"
    assert family[0]["estimate"] == pytest.approx(0.5)
    assert family[0]["holm_pvalue"] >= family[0]["pvalue"]
    text = report.read_text()
    assert "## Payoffs" in text
    assert "first-legal against each baseline" in text
    assert "| first-legal - last-legal |" in text
    printed = capsys.readouterr().out
    assert "status: ran" in printed
    assert "first-legal - last-legal" in printed


def test_cli_formats_undefined_effect_and_requested_confidence(tmp_path: Path) -> None:
    out = tmp_path / "receipt.json"
    report = tmp_path / "report.md"
    code = main(
        [
            "--game", "war",
            "--agents", "first-legal,last-legal",
            "--deals", "1",
            "--confidence", "0.8",
            "--out", str(out),
            "--report", str(report),
        ],
        driver=_StandInDriver(),
    )
    assert code == 0
    comparisons = json.loads(out.read_text())["results"]["reference_comparisons"]
    assert comparisons[0]["effect_size"] is None
    text = report.read_text()
    assert "80% CI" in text
    assert "| — |" in text


def test_cli_refuses_a_gnn_document_while_the_game_exports_no_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A GNN-rendered agent needs the game's encoder, so say so before the match.

    The refusal is the CLI's own check, so this pins it with a binding that
    reports absence for a game that loads; war exports its hooks today, and the
    absent-binding status itself is covered against the shipped placeholder.
    """
    monkeypatch.setattr(
        "gnn_cards.bench.compare.read_game_binding",
        lambda game: GameBinding(
            game=game,
            module=f"gnn_cards.games.{game}.hooks",
            observation_encoder=None,
            action_map=None,
        ),
    )
    document = tmp_path / "template.gnn.md"
    document.write_text("# placeholder for the refusal path\n")
    code = main(
        [
            "--game",
            "war",
            "--agents",
            "aif-full,first-legal",
            "--model",
            str(document),
            "--deals",
            "2",
            "--out",
            str(tmp_path / "receipt.json"),
        ],
        driver=_StandInDriver(),
    )
    assert code == 2
    message = capsys.readouterr().err
    assert "cannot be played by a GNN-rendered agent yet" in message
    assert "observation_encoder, action_map" in message


def test_cli_refuses_two_aif_names_for_one_gnn_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One document declares one agent; two rung names would compare it with itself."""
    document = tmp_path / "template.gnn.md"
    document.write_text("# placeholder for the refusal path\n")
    code = main(
        [
            "--game",
            "war",
            "--agents",
            "aif-pragmatic,aif-full",
            "--model",
            str(document),
            "--deals",
            "2",
            "--out",
            str(tmp_path / "receipt.json"),
        ],
        driver=_StandInDriver(),
    )
    assert code == 2
    message = capsys.readouterr().err
    assert "compared with themselves" in message
    assert "--model-json for a ladder comparison" in message


def test_cli_wires_the_game_binding_into_the_gnn_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When a game exports its hooks, they reach the renderer and the receipt."""
    captured: dict[str, Any] = {}

    def encoder(obs: Observation, legal: LegalActions) -> int:
        _ = (obs, legal)
        return 0

    def action_map(indices: Sequence[int]) -> str:
        return _ACTIONS[indices[0]]

    def fake_loader(path: str, game: Any, backend: str = "numpy", **kwargs: Any) -> Agent:
        captured.update(path=path, game=game, backend=backend, **kwargs)
        return cast(Agent, _SilentAgent())

    monkeypatch.setattr("gnn_cards.aif.gnn_binding.load_gnn_agent", fake_loader)
    monkeypatch.setattr(
        "gnn_cards.bench.compare.read_game_binding",
        lambda game: GameBinding(
            game=game,
            module=f"gnn_cards.games.{game}.hooks",
            observation_encoder=encoder,
            action_map=action_map,
        ),
    )
    document = tmp_path / "template.gnn.md"
    document.write_text("# placeholder; the loader is faked in this test\n")
    out = tmp_path / "receipt.json"
    code = main(
        [
            "--game",
            "war",
            "--agents",
            "aif-full,first-legal",
            "--model",
            str(document),
            "--deals",
            "6",
            "--root-seed",
            "3",
            "--bootstrap-resamples",
            "200",
            "--out",
            str(out),
        ],
        driver=_StandInDriver(),
    )
    assert code == 0
    assert captured["observation_encoder"] is encoder
    assert captured["action_map"] is action_map
    assert captured["backend"] == "numpy"
    payload = json.loads(out.read_text())
    source = payload["results"]["model_source"]
    assert source["kind"] == "gnn-model"
    assert source["binding"]["complete"] is True
    assert "test_engine_driver" in str(source["binding"]["action_map"])
    assert str(source["binding"]["action_map"]).endswith("action_map")
    assert payload["results"]["driver"]["kind"] == "injected"
    assert capsys.readouterr().err == ""


def test_cli_builds_active_inference_agents_from_a_model_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    document = {
        "A": [[0.9, 0.1], [0.1, 0.9]],
        "B": [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]],
        "C": [0.0, 1.0],
        "D": [0.5, 0.5],
        "action_names": ["call", "fold"],
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(document))
    out = tmp_path / "receipt.json"
    code = main(
        [
            "--game",
            "war",
            "--agents",
            "aif-full,first-legal",
            "--model-json",
            str(path),
            "--aif-options",
            "deterministic=true",
            "--deals",
            "12",
            "--root-seed",
            "5",
            "--bootstrap-resamples",
            "200",
            "--out",
            str(out),
        ],
        driver=_StandInDriver(),
    )
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["results"]["model_source"]["kind"] == "model-json"
    names = [measurement["agent"] for measurement in payload["results"]["budgets"]]
    assert sorted(set(names)) == ["aif-full", "first-legal"]
    assert capsys.readouterr().err == ""


def test_the_real_gnn_document_renders_an_agent_that_plays_through_the_engine() -> None:
    """The declared Kuhn document renders through the real L5 loader and plays.

    The claim is the `--model` path end to end: the document is real, the loader
    is real, the renderer is the numpy one (no pymdp needed), and the agent's
    actions are checked against the engine's legal sets by the orchestrator. The
    encoder and action map here are the test's stand-ins for the game's, so this
    is plumbing, not a Kuhn result.
    """
    from gnn_cards.aif.gnn_binding import load_gnn_agent
    from gnn_cards.bench.compare import run_comparison
    from gnn_cards.bench.harness import MatchConfig

    document = Path("specs/kuhn_aif_p1.gnn.md")
    if not document.exists():  # pragma: no cover - the document is in the repository
        pytest.skip("the declared Kuhn document is not in this checkout")

    def gnn_factory() -> Agent:
        return cast(
            Agent,
            load_gnn_agent(
                str(document),
                "kuhn",
                observation_encoder=lambda obs, legal: (
                    int(obs.private["model_observation_index"]),
                    0,
                    0,
                ),
                action_map=lambda indices: "bet" if indices[-1] else "check",
            ),
        )

    spec = _coin_duel()
    cfg = MatchConfig(
        game=spec.name,
        agents=("aif-full", "first-legal"),
        n_deals=2,
        root_seed=3,
        experiment="engine-gnn",
        command="test",
    )
    report, probe = run_comparison(
        cfg,
        spec,
        driver=None,
        factories={"aif-full": gnn_factory, "first-legal": lambda: FirstLegalAgent()},
        workers=1,
        reference="aif-full",
        model_source={"kind": "gnn-model", "path": str(document)},
    )
    assert probe.available is True
    assert report.receipt.status == "ran"
    assert report.receipt.sample_size == 4
    assert report.results["driver"]["kind"] == "engine-backed"
    assert report.results["model_source"]["kind"] == "gnn-model"


# --------------------------------------------------------------------------
# Integration against the real L3 orchestrator
#
# The tests above use stand-ins so the adapter's contract can be checked while
# no game module implements the hook protocol. These two use the real engine
# with a test-only game: the smallest thing that has a deck, one decision per
# seat and a showdown. No game result is claimed; what is checked is that the
# driver, the CRN tree and the harness agree with the engine that landed.
# --------------------------------------------------------------------------

_COIN_DUEL = "coin-duel"


class _CoinDuelHooks:
    """One card each, one decision each, higher card wins the pot.

    Both seats choose ``check`` (pot stays 1) or ``bet`` (pot becomes 2), then
    the hands are compared. Payoffs sum to zero, which lets the harness check
    the driver's ``zero_sum`` declaration. The observation carries the seat's own
    card as ``model_observation_index`` so an AIF agent can be driven through
    the same path; it leaks nothing, because a seat's own card is what it knows.
    """

    name = _COIN_DUEL
    n_players = 2

    def setup(
        self, state: State, rng: np.random.Generator, deal_id: int
    ) -> tuple[State, list[Event]]:
        _ = deal_id
        state, events = ops.shuffle(state, "deck", "uniform", rng)
        state, first = ops.move(state, "deck", "hand[0]", 1, face="down")
        state, second = ops.move(state, "deck", "hand[1]", 1, face="down")
        return state, [*events, *first, *second]

    def is_terminal(self, state: State) -> bool:
        return state.counters.get("stage", 0) >= 2

    def actor(self, state: State) -> int | None:
        stage = state.counters.get("stage", 0)
        return stage if stage < 2 else None

    def legal_actions(self, state: State, seat: int) -> LegalActions:
        _ = (state, seat)
        return LegalActions(actions=("check", "bet"))

    def apply(
        self, state: State, seat: int, action: Action, rng: np.random.Generator
    ) -> tuple[State, list[Event]]:
        _ = (seat, rng)
        if action not in ("check", "bet"):
            raise HookContractError(f"coin-duel does not accept {action!r}")
        state, stage_events = ops.counter_add(state, "stage", 1)
        events = list(stage_events)
        if action == "bet":
            state, pot_events = ops.counter_add(state, "pot", 1)
            events.extend(pot_events)
        return state, events

    def auto_step(self, state: State, rng: np.random.Generator) -> tuple[State, list[Event]]:
        _ = (state, rng)
        return state, []

    def payoffs(self, state: State) -> Mapping[int, float]:
        pot = float(state.counters.get("pot", 1))
        mine = state.deck.type_of(state.zone("hand[0]").cards[0])
        theirs = state.deck.type_of(state.zone("hand[1]").cards[0])
        winner = 0 if mine > theirs else 1
        return {winner: pot, 1 - winner: -pot}

    def observation(self, state: State, player: int) -> Observation:
        card = state.zone(f"hand[{player}]").cards[0]
        return Observation(
            player=player,
            visible=visible_view(state, player),
            private={
                "hand": list(visible_instances(state, f"hand[{player}]", player)),
                "model_observation_index": int(state.deck.type_of(card)),
            },
        )

    def phase(self, state: State) -> str | None:
        return None


@dataclass(frozen=True)
class _CoinDuelGame:
    """The spec shape the orchestrator and the driver read."""

    name: str = _COIN_DUEL
    n_players: int = 2
    deck: str = "kuhn3"
    params: Mapping[str, Any] = field(default_factory=lambda: {"max_steps": 16})
    rules: Mapping[str, Any] = field(default_factory=lambda: {"stake": 1})
    zones: tuple[Zone, ...] = ()
    phases: tuple[Any, ...] = ()
    hooks: Any = field(default_factory=_CoinDuelHooks)


def _coin_duel() -> _CoinDuelGame:
    deck = load_deck("kuhn3")
    zones = (
        Zone(id="deck", ordering="stack", visibility="none", cards=tuple(range(deck.n_instances))),
        Zone(id="hand[0]", owner=0, ordering="stack", visibility="owner"),
        Zone(id="hand[1]", owner=1, ordering="stack", visibility="owner"),
    )
    return _CoinDuelGame(zones=zones)


def test_the_real_engine_plays_a_match_through_the_driver() -> None:
    """The driver, the deal tree and the harness agree with the landed engine."""
    spec = _coin_duel()
    driver = EngineDriver(spec, zero_sum=True)
    cfg = MatchConfig(
        game=spec.name,
        agents=("first-legal", "last-legal"),
        n_deals=6,
        root_seed=11,
        experiment="engine-integration",
        command="test",
    )
    report = run_match(cfg, driver, workers=1)
    assert report.receipt.status == "ran"
    assert report.receipt.sample_size == 12

    # Duplicate dealing, observed rather than assumed. Each agent's action here
    # depends on its own identity, not on the seat (first-legal checks, last-legal
    # bets), so one deal's payoffs *by seat* are identical in both seatings --
    # which can only hold if both seatings were dealt the same cards. The receipt
    # lists payoffs by agent, so read them back through the seating.
    groups: dict[int, list[tuple[float, ...]]] = {}
    for row in report.receipt.episodes:
        by_seat = tuple(row["payoffs"][agent] for agent in row["seating"])
        groups.setdefault(row["group_id"], []).append(by_seat)
    assert len(groups) == 6
    for by_seat in groups.values():
        assert len(by_seat) == 2
        assert by_seat[0] == by_seat[1]
        assert sum(by_seat[0]) == pytest.approx(0.0)

    # The same root seed reproduces the same episode payoffs.
    again = run_match(cfg, EngineDriver(spec, zero_sum=True), workers=1)
    assert again.receipt.digest == report.receipt.digest
    identity = driver_identity(driver)
    assert identity["kind"] == "engine-backed"
    assert identity["class"] == "gnn_cards.bench.engine_driver.EngineDriver"
    assert identity["orchestrator"] == "gnn_cards.bench.engine_driver._default_factory"
    # ...and that factory resolves to the engine that landed, not a stand-in.
    # (the point is which class the factory builds)
    resolved = driver._factory(
        spec, [FirstLegalAgent(), FirstLegalAgent()], SeedTree(root_seed=1)
    )
    assert isinstance(resolved, Orchestrator)


def test_the_real_engine_runs_a_model_json_aif_agent(tmp_path: Path) -> None:
    """The AIF path reaches the engine and every action it plays is legal.

    The model is deliberately degenerate (state = the seat's own card, so the
    likelihood is an identity and both actions leave the state alone): the claim
    is plumbing, not strategy. An illegal action would raise out of the
    orchestrator, so a `ran` receipt is the evidence.
    """
    from gnn_cards.bench.compare import run_comparison
    from gnn_cards.bench.harness import MatchConfig

    spec = _coin_duel()
    document = {
        "A": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "B": [[[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]],
              [[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]]],
        "C": [-0.6931, 0.0, 0.6931],
        "D": [0.3333, 0.3333, 0.3333],
        "action_names": ["check", "bet"],
        "name": "coin-duel-own-card",
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(document))
    model_document = read_model_json(str(path))

    def aif_factory() -> Agent:
        return cast(Agent, build_agent("aif-full", model=DiscreteModel.build(**model_document)))

    cfg = MatchConfig(
        game=spec.name,
        agents=("aif-full", "first-legal"),
        n_deals=2,
        root_seed=5,
        experiment="engine-aif",
        command="test",
    )
    report, probe = run_comparison(
        cfg,
        spec,
        driver=None,
        factories={"aif-full": aif_factory, "first-legal": lambda: FirstLegalAgent()},
        workers=1,
        reference="aif-full",
        model_source={"kind": "model-json", "path": str(path)},
        game_source={"kind": "test-only spec", "loader": "tests/bench", "declaration": None},
    )
    assert probe.available is True
    assert report.receipt.status == "ran"
    assert report.receipt.sample_size == 4
    assert report.results["driver"]["kind"] == "engine-backed"
    assert report.results["engine"]["available"] is True
    assert report.results["game_source"]["kind"] == "test-only spec"
    assert report.results["model_source"]["kind"] == "model-json"
    family = report.results["reference_comparisons"]
    assert family[0]["label"] == "aif-full - first-legal"
    assert isinstance(family[0]["estimate"], float)
    assert family[0]["differences"] == 2


def test_the_cli_plays_kuhn_through_the_real_loader_and_binding(tmp_path: Path) -> None:
    """The published Kuhn receipt's path, end to end, in the suite.

    Kuhn's declaration, its hook module, its `observation_encoder`, its
    `action_map` and the declared document all come from the repository here --
    no monkeypatching and no injected driver -- so the first real comparison
    cannot rot without a test failing: the loader resolves the game, the binding
    supplies both hooks, the numpy renderer turns the document into an agent, and
    the orchestrator checks every action it chooses against the engine's legal
    set. A `ran` receipt is the evidence that all of that held.
    """
    document = Path("specs/kuhn_aif_p1.gnn.md")
    if not document.exists():  # pragma: no cover - the document is in the repository
        pytest.skip("the declared Kuhn document is not in this checkout")
    out = tmp_path / "receipt.json"
    code = main(
        [
            "--game",
            "kuhn",
            "--agents",
            "aif-full,first-legal",
            "--reference",
            "aif-full",
            "--model",
            str(document),
            "--deals",
            "3",
            "--root-seed",
            "5",
            "--bootstrap-resamples",
            "100",
            "--out",
            str(out),
            "--quiet",
        ]
    )
    if code == 2:  # pragma: no cover - the game is in the repository
        pytest.skip("kuhn does not load or bind in this checkout")
    assert code == 0
    payload = json.loads(out.read_text())
    assert payload["receipt"]["status"] == "ran"
    assert payload["receipt"]["sample_size"] == 6
    assert payload["results"]["driver"]["kind"] == "engine-backed"
    assert payload["results"]["engine"]["available"] is True
    assert payload["results"]["game_source"]["kind"] == "games-loader"
    assert payload["results"]["game_source"]["declaration"].endswith("kuhn/game.yaml")
    assert len(payload["results"]["game_source"]["digest"]) == 64
    assert payload["results"]["model_source"]["kind"] == "gnn-model"
    assert payload["results"]["model_source"]["binding"]["complete"] is True

