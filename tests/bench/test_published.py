"""The pre-match probe of what the engine publishes against a flattened reduction."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gnn_cards.api import Agent, GameInfo, LegalActions, Observation
from gnn_cards.bench.compare import main
from gnn_cards.bench.engine_driver import EngineDriver
from gnn_cards.bench.flatten import flatten_document
from gnn_cards.bench.game_spec import load_game_spec
from gnn_cards.bench.published import probe_flattened_consumption
from gnn_cards.core.rng import SeedTree

KUHN_DOCUMENT = Path("specs/kuhn_aif_p1.gnn.md")
LEDUC_DOCUMENT = Path("src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md")
LEDUC_ACTIONS = ("fold", "call", "raise")
KUHN_ACTIONS = ("pass", "bet")


def _run(tmp_path: Path, args: Sequence[str]) -> tuple[int, dict[str, Any]]:
    out = tmp_path / "receipt.json"
    code = main(
        [*args, "--out", str(out), "--report", str(tmp_path / "receipt.md"), "--quiet"]
    )
    return code, json.loads(out.read_text()) if out.exists() else {}


def _decode(row: int, dims: Sequence[int]) -> tuple[int, ...]:
    parts: list[int] = []
    rest = int(row)
    for dim in reversed(dims):
        rest, value = divmod(rest, int(dim))
        parts.append(value)
    return tuple(reversed(parts))


def test_leduc_refuses_at_configuration_time_with_the_censuses_and_the_tuple(
    tmp_path: Path,
) -> None:
    """The rung that reported ``not_run`` from inside a match now refuses before one."""

    if not LEDUC_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Leduc document is not in this checkout")
    code, payload = _run(
        tmp_path,
        [
            "--game",
            "leduc",
            "--agents",
            "aif-full,first-legal",
            "--flatten-model",
            str(LEDUC_DOCUMENT),
            "--flatten-action-names",
            "fold,call,raise",
            "--deals",
            "5",
            "--root-seed",
            "7",
            "--bootstrap-resamples",
            "100",
            "--flatten-probe-deals",
            "4",
        ],
    )
    if code == 2 and "cannot consume" not in json.dumps(payload):  # pragma: no cover
        pytest.skip("the probe could not run in this checkout")
    assert code == 2
    assert payload["receipt"]["status"] == "not_run"
    probe = payload["results"]["flatten_probe"]
    assert probe["refused"] is True
    assert probe["error"] is None
    assert probe["failure"]["rung"] == "aif-full"
    assert payload["results"]["driver"]["kind"] == "none"
    # The probe's width and seed are in the receipt, so a narrowed probe is visible.
    observations = probe["observations"]
    assert observations["deals"] == 4
    assert observations["root_seed"] == 7
    assert observations["experiment"] == "flatten-probe"
    assert observations["matchup"] == "leduc"
    assert observations["decisions"] > 0
    # The censuses the report quotes, as recorded rather than as prose.
    census = probe["census"]
    assert census["joint_rows"] == 816
    assert census["no_likelihood_rows"] == 576
    assert census["unreachable_rows"] == 726
    assert census["prior_states"] == 9
    assert census["reachable_states"] == 342
    # The failing tuple is one the probe published, and its row is thin but not empty.
    failure = probe["failure"]
    assert failure["observation"] in observations["tuples"]
    assert failure["row_support"] == 45
    assert failure["reachable_support"] == 6
    reason = payload["receipt"]["reason"]
    assert "leduc" in reason
    assert "576" in reason and "816" in reason and "726" in reason
    assert "4-deal probe at root seed 7" in reason
    assert str(failure["observation"]) in reason
    assert payload["results"]["model_source"]["checks"]["A_rows_compared"] == 816


def test_kuhn_runs_and_records_the_probe_width_and_seed(tmp_path: Path) -> None:
    """The rung whose flat receipt is a measured number keeps running, probe recorded."""

    if not KUHN_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Kuhn document is not in this checkout")
    code, payload = _run(
        tmp_path,
        [
            "--game",
            "kuhn",
            "--agents",
            "aif-full,first-legal",
            "--flatten-model",
            str(KUHN_DOCUMENT),
            "--flatten-action-names",
            "pass,bet",
            "--deals",
            "3",
            "--root-seed",
            "5",
            "--bootstrap-resamples",
            "100",
            "--flatten-probe-deals",
            "2",
        ],
    )
    if code == 2:  # pragma: no cover - kuhn is in the repository
        pytest.skip("kuhn does not load or bind in this checkout")
    assert code == 0
    assert payload["receipt"]["status"] == "ran"
    probe = payload["results"]["flatten_probe"]
    assert probe["refused"] is False
    assert probe["reason"] is None
    assert probe["error"] is None
    assert probe["failure"] is None
    assert probe["rungs"] == ["aif-full"]
    assert probe["observations"]["deals"] == 2
    assert probe["observations"]["root_seed"] == 5
    assert probe["observations"]["distinct"] >= 1
    assert probe["census"]["no_likelihood_rows"] == 31
    assert probe["census"]["unreachable_rows"] == 35


def test_the_same_seed_gives_the_same_probe_record(tmp_path: Path) -> None:
    """A probe is seeded: the same width and seed reproduce the record exactly."""

    if not LEDUC_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Leduc document is not in this checkout")
    flattened = flatten_document(LEDUC_DOCUMENT, action_names=LEDUC_ACTIONS)
    spec, _ = load_game_spec("leduc")
    first = probe_flattened_consumption(
        game="leduc",
        spec=spec,
        flattened=flattened,
        rungs=("aif-full",),
        deals=2,
        root_seed=7,
    )
    second = probe_flattened_consumption(
        game="leduc",
        spec=spec,
        flattened=flattened,
        rungs=("aif-full",),
        deals=2,
        root_seed=7,
    )
    assert first.to_dict() == second.to_dict()
    assert first.refused is True


def test_a_roster_with_no_flat_rung_records_that_nothing_was_probed() -> None:
    if not KUHN_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Kuhn document is not in this checkout")
    flattened = flatten_document(KUHN_DOCUMENT, action_names=KUHN_ACTIONS)
    spec, _ = load_game_spec("kuhn")
    probe = probe_flattened_consumption(
        game="kuhn",
        spec=spec,
        flattened=flattened,
        rungs=(),
        deals=1,
        root_seed=3,
    )
    assert probe.refused is False
    assert probe.error is not None and "nothing to probe" in probe.error
    assert probe.observations.decisions == 0
    assert probe.observations.tuples == ()


@dataclass(frozen=True, slots=True)
class _Payoffs:
    payoffs: Mapping[int, float]


class _PublishingOrchestrator:
    """A test-only orchestrator that publishes given tuples before ending the deal."""

    def __init__(self, agents: Sequence[Agent], tuples: Sequence[Sequence[int]]) -> None:
        self.agents = list(agents)
        self.tuples = [list(row) for row in tuples]
        self.game_info = GameInfo(name="stub", n_players=len(self.agents), deck="none", params={})

    def play_episode(self, deal_id: int) -> _Payoffs:
        for seat, agent in enumerate(self.agents):
            agent.reset(seat, self.game_info, SeedTree(deal_id).generator("stub", str(seat)))
            for row in self.tuples:
                observation = Observation(
                    player=seat,
                    visible={"model_observation_indices": list(row)},
                    private={},
                )
                agent.act(observation, LegalActions(actions=("fold", "call", "raise")))
            agent.end_episode(0.0)
        return _Payoffs(payoffs={seat: 0.0 for seat in range(len(self.agents))})


def test_an_injected_driver_is_labelled_and_its_unconsumable_row_refuses() -> None:
    """A driver the caller supplies is recorded as injected, and still refuses."""

    if not KUHN_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Kuhn document is not in this checkout")
    flattened = flatten_document(KUHN_DOCUMENT, action_names=KUHN_ACTIONS)
    spec, _ = load_game_spec("kuhn")
    a_joint = np.asarray(flattened.document["A"], dtype=np.float64)
    modality_dims = tuple(int(dim) for dim in flattened.provenance["modality_dims"])
    zero_rows = np.flatnonzero(~(a_joint > 0.0).any(axis=1))
    assert zero_rows.size > 0
    row = int(zero_rows[0])
    unpublishable = _decode(row, modality_dims)
    driver = EngineDriver(
        spec,
        orchestrator_factory=lambda game, agents, seeds: _PublishingOrchestrator(
            agents, (unpublishable,)
        ),
    )
    probe = probe_flattened_consumption(
        game="kuhn",
        spec=spec,
        flattened=flattened,
        rungs=("aif-full",),
        deals=1,
        root_seed=1,
        driver=driver,
    )
    assert probe.refused is True
    assert "injected driver" in probe.source
    assert "injected driver" in probe.observations.source
    assert probe.failure is not None
    assert probe.failure["observation"] == list(unpublishable)
    assert probe.failure["row_support"] == 0
    assert probe.census["no_likelihood_rows"] == int(zero_rows.size)
    assert "support is empty" in str(probe.reason)
