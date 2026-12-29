"""Conformance tests binding the committed GNN document to the code constants.

The installed parser must see the model the document declares. The Kuhn
constants in ``gnn_cards.games.kuhn`` must match its card labels, type prior,
and outcome order. The explicit local reader remains available as an
independent conformance reference.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gnn.parsers.markdown_parser import MarkdownGNNParser

from gnn_cards import spec as gnn_spec_module
from gnn_cards.agents.aif import ActiveInferenceAgent
from gnn_cards.games.kuhn import CARD_LABELS, GAME_NAME, OUTCOME_ORDER, TYPE_PRIOR
from gnn_cards.spec import (
    Connection,
    GNNSpec,
    TimeSpecification,
    parameters_agree,
    parse_gnn,
    read_gnn,
    read_gnn_local,
    spec_from_upstream,
    upstream_payload,
)

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "specs" / "kuhn_aif_p1.gnn.md"
PIN_PATH = ROOT / "specs" / "gnn-pin.json"

MODEL_NAME = "Kuhn Poker Active Inference Agent (first to act)"

DECLARED_VARIABLES: dict[str, tuple[tuple[object, ...], str]] = {
    "s_f0": ((3, 1), "int"),
    "s_f1": ((3, 1), "int"),
    "s_f2": ((6, 1), "int"),
    "o_m0": ((3, 1), "int"),
    "o_m1": ((3, 1), "int"),
    "o_m2": ((5, 1), "int"),
    "u_c2": ((2, 1), "int"),
    "A_m0": ((3, 3, 3, 6), "float"),
    "A_m1": ((3, 3, 3, 6), "float"),
    "A_m2": ((5, 3, 3, 6), "float"),
    "B_f2": ((6, 6, 2), "float"),
    "C_m2": ((5,), "float"),
    "D_f0": ((3,), "float"),
    "D_f1": ((3,), "float"),
    "D_f2": ((6,), "float"),
    "G": ((8,), "float"),
    "t": ((1,), "int"),
}

DECLARED_CONNECTIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("D_f0", "s_f0"),
        ("D_f1", "s_f1"),
        ("D_f2", "s_f2"),
        ("s_f0", "A_m0"),
        ("s_f1", "A_m2"),
        ("s_f2", "A_m1"),
        ("s_f2", "A_m2"),
        ("A_m0", "o_m0"),
        ("A_m1", "o_m1"),
        ("A_m2", "o_m2"),
        ("s_f2", "B_f2"),
        ("t", "s_f2"),
        ("u_c2", "B_f2"),
        ("C_m2", "G"),
        ("G", "u_c2"),
    }
)

DECLARED_BINDINGS: dict[str, str] = {
    "cards:game": "kuhn",
    "cards:deck": "explicit(J,Q,K)",
    "cards:focal_seat": "0",
    "cards:A_source": "derived",
    "cards:B_source": "derived(opponent=learned_dirichlet(alpha=1.0))",
    "cards:C_source": "payoff_to_logpref(beta=1.0)",
}


@pytest.fixture(scope="module")
def spec() -> GNNSpec:
    return read_gnn(SPEC_PATH)


def test_spec_declares_every_required_section(spec: GNNSpec) -> None:
    assert spec.missing_required_sections == ()
    assert "CardGameBinding" in spec.section_names
    assert spec.model_name == MODEL_NAME
    assert spec.time == TimeSpecification("Dynamic", "DiscreteTime", 3)


def test_default_reader_is_the_verified_pinned_parser(spec: GNNSpec) -> None:
    assert spec.runtime_parser is not None
    pin = _pin_payload()
    assert spec.runtime_parser.to_json() == {
        "distribution": "generalized-notation-notation",
        "version": pin["tag"].removeprefix("v"),
        "commit": pin["commit"],
    }
    assert replace(spec, runtime_parser=None) == read_gnn_local(SPEC_PATH)


def test_installed_parse_uses_the_given_bytes_and_upstream_values(tmp_path, monkeypatch) -> None:
    original = MarkdownGNNParser.parse_string
    seen = []
    text = "## ModelName\nSiège 1\n## StateSpaceBlock\nC_m0[2]\n"
    text += "## InitialParameterization\nC_m0={(0, 1)}\n"
    content = text.replace("\n", "\r\n").encode("utf-8")
    path = tmp_path / "document.gnn.md"
    path.write_text("## ModelName\nA different file on disk\n", encoding="utf-8")

    def parsed(self, source):
        seen.append(source)
        result = original(self, source)
        result.model.parameters[0].value = [[1, 0]]
        return result

    def local_parameters_are_not_needed(_block):
        pytest.fail("the production reader invoked local parameter parsing")

    monkeypatch.setattr(MarkdownGNNParser, "parse_string", parsed)
    monkeypatch.setattr(gnn_spec_module, "parse_parameters", local_parameters_are_not_needed)
    spec = parse_gnn(content, path=path, commit="a" * 40)
    assert seen == [text]
    assert spec.model_name == "Siège 1"
    assert spec.parameter("C_m0") == (1, 0)
    assert (spec.path, spec.sha256, spec.commit) == (
        path, hashlib.sha256(content).hexdigest(), "a" * 40,
    )


@pytest.mark.parametrize(("text", "error"), [
    ("## ModelName\nA\n## ModelName\nB\n", "duplicate GNN section"),
    ("## StateSpaceBlock\nX[2]\nX[3]\n", "duplicate StateSpaceBlock variable"),
    ("## InitialParameterization\nX={(0,1)}\nX={(0,1)}\n", "duplicate InitialParameterization"),
    ("## Time\nModelTimeHorizon=2\nModelTimeHorizon=1\n", "duplicate Time declaration"),
    ("## Time\nModelTimeHorizon=-1\n", "positive integer"),
    ("## Time\nModelTimeHorizon=T\n", "positive integer"),
    ("## StateSpaceBlock\nX[2,type=unknown]\n", "unsupported or repeated data type"),
    ("## StateSpaceBlock\nX[0]\n", "invalid dimension"),
    ("## StateSpaceBlock\nX[2]\n## InitialParameterization\nX={(0,1,2)}\n", "has shape"),
    ("## StateSpaceBlock\nX[2,2]\n## InitialParameterization\nX={((0,1),(1))}\n", "ragged"),
    ("## StateSpaceBlock\nX[2,type=int]\n## InitialParameterization\nX={(0,0.1)}\n", "match type"),
    ("## StateSpaceBlock\nX[2]\n## InitialParameterization\nX={(0,true)}\n", "match type"),
    ("## StateSpaceBlock\nX[2]\nY[2]\n## Connections\nX > Y:weight=0.5\n", "behavioral.*weight"),
    ("## StateSpaceBlock\nX[2]\nY[2]\n## Connections\nX < Y:weight=0.5\n", "behavioral.*weight"),
    ("## StateSpaceBlock\nX[2]\nY[2]\n## Connections\nX < Y [weight=0.5]\n", "behavioral.*weight"),
])
def test_installed_reader_rejects_ambiguous_or_unsupported_declarations(text, error) -> None:
    with pytest.raises(ValueError, match=error):
        parse_gnn(text.encode(), path=Path("document.gnn.md"))


def test_reader_consumes_upstream_edges_and_preserves_reverse_arrow() -> None:
    text = "## StateSpaceBlock\nX[2]\nY[2]\nZ[2]\n"
    text += "## Connections\nX -> Y:informative label\nZ < X:off-policy\nY-Z\n"
    spec = parse_gnn(text.encode(), path=Path("document.gnn.md"))
    assert spec.connections == (
        Connection("X", "Y", ">"), Connection("Z", "X", "<"), Connection("Y", "Z", "-"),
    )


def test_adapter_rejects_a_behavioral_weight_exposed_in_the_upstream_ast() -> None:
    text = "## StateSpaceBlock\nX[2]\nY[2]\n## Connections\nX > Y\n"
    parsed = MarkdownGNNParser().parse_string(text)
    parsed.model.connections[0].weight = 0.4
    with pytest.raises(ValueError, match="unsupported behavioral connection weight"):
        spec_from_upstream(text.encode(), path=Path("document.gnn.md"),
                           payload=upstream_payload(parsed))


def test_reader_rejects_an_upstream_horizon_that_disagrees_with_source(monkeypatch) -> None:
    original = MarkdownGNNParser.parse_string

    def parsed(self, source):
        result = original(self, source)
        result.model.time_specification.horizon = 1
        return result

    monkeypatch.setattr(MarkdownGNNParser, "parse_string", parsed)
    with pytest.raises(ValueError, match="upstream ModelTimeHorizon disagrees with source"):
        parse_gnn(b"## Time\nModelTimeHorizon=3\n", path=Path("document.gnn.md"))


def test_installed_parser_validates_its_hashes_before_parsing(monkeypatch) -> None:
    pin = _pin_payload()
    pin["parser_files"]["src/gnn/parsers/markdown_parser.py"] = "0" * 64
    gnn_spec_module._verified_parser.cache_clear()
    try:
        monkeypatch.setattr(gnn_spec_module, "_parser_pin", lambda: pin)
        with pytest.raises(ValueError, match="parser SHA-256 mismatch"):
            read_gnn(SPEC_PATH)
        assert read_gnn_local(SPEC_PATH).model_name == MODEL_NAME
    finally:
        gnn_spec_module._verified_parser.cache_clear()


def test_partial_document_supplies_first_c_and_d_to_the_agent(tmp_path) -> None:
    path = tmp_path / "partial.gnn.md"
    path.write_text(
        "## InitialParameterization\nC_2={(-0.5,1)}\nC_0={(3,4)}\n"
        "D_2={(0.25,0.75)}\nD_0={(0.8,0.2)}\n"
        "## CardGameBinding\ncards:C_source=payoff_to_logpref(beta=2.0)\n",
        encoding="utf-8",
    )
    spec = read_gnn(path)
    assert tuple(spec.parameters) == ("C_2", "C_0", "D_2", "D_0")
    assert spec.time is None
    agent = ActiveInferenceAgent.from_gnn(
        str(path), A=np.eye(2), B=np.stack((np.eye(2), np.eye(2)), axis=-1),
        action_names=("pass", "bet"), beta=1.0,
    )
    np.testing.assert_allclose(agent.model.C, [-0.5, 1])
    np.testing.assert_allclose(agent.model.D, [0.25, 0.75])
    assert agent.beta == 2.0


@pytest.mark.parametrize(
    ("binding", "argument", "expected"),
    [
        ("cards:C_source=payoff_to_logpref(beta=2.0)", 4.0, 2.0),
        ("cards:C_source=payoff_to_logpref(beta=2.0)", None, 2.0),
        ("cards:C_source=payoff_to_logpref(beta = 2.0)", 4.0, 2.0),
        (
            "cards:A_source=derived(beta=9.0)\ncards:C_source=payoff_to_logpref(beta=2.0)",
            4.0,
            2.0,
        ),
        ("cards:B_source=derived(beta=9.0)", 4.0, 4.0),
        ("cards:C_source=derived(opponent=learned(beta=9.0))", None, 1.0),
        ("cards:C_source=derived", 4.0, 4.0),
        ("cards:C_source=derived", None, 1.0),
    ],
)
def test_from_gnn_beta_precedence(
    tmp_path: Path, binding: str, argument: float | None, expected: float
) -> None:
    path = tmp_path / "preferences.gnn.md"
    path.write_text(
        "## InitialParameterization\nC_0={(-1,1)}\nD_0={(0.5,0.5)}\n"
        f"## CardGameBinding\n{binding}\n",
        encoding="utf-8",
    )
    agent = ActiveInferenceAgent.from_gnn(
        str(path),
        A=np.eye(2),
        B=np.stack((np.eye(2), np.eye(2)), axis=-1),
        action_names=("pass", "bet"),
        beta=argument,
    )
    assert agent.beta == expected


def test_declared_variables_match_the_reader(spec: GNNSpec) -> None:
    observed = {
        name: (tuple(variable.dimensions), variable.data_type)
        for name, variable in spec.variables.items()
    }
    assert observed == DECLARED_VARIABLES


def test_connections_match_the_reader(spec: GNNSpec) -> None:
    assert frozenset((item.source, item.target) for item in spec.connections) == (
        DECLARED_CONNECTIONS
    )


def test_card_game_bindings_match_the_kuhn_constants(spec: GNNSpec) -> None:
    assert dict(spec.bindings) == DECLARED_BINDINGS
    assert spec.binding("cards:game") == GAME_NAME
    assert spec.binding("cards:deck") == f"explicit({','.join(CARD_LABELS)})"


def test_type_priors_match_the_kuhn_constants(spec: GNNSpec) -> None:
    for name in ("D_f0", "D_f1"):
        prior = spec.parameter(name)
        assert parameters_agree(prior, TYPE_PRIOR, abs_tol=1e-4)
        assert sum(float(value) for value in prior) == pytest.approx(1.0, abs=1e-3)
    assert TYPE_PRIOR == (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)


def test_outcome_preferences_match_the_kuhn_constants(spec: GNNSpec) -> None:
    expected = tuple(0.0 if not isinstance(item, int) else float(item) for item in OUTCOME_ORDER)
    assert spec.parameter("C_m2") == expected
    assert spec.variable("o_m2").dimensions == (len(OUTCOME_ORDER), 1)


def _pin_payload() -> dict[str, Any]:
    """Read the committed pin record.

    The pin *shape* has one owner: ``gnn.importers.read_pin``, which the gate's
    ``gnn`` arm runs against this repository. These tests read the committed
    bytes to hold this repository to the upstream identity it adopted.
    """
    payload: dict[str, Any] = json.loads(PIN_PATH.read_text(encoding="utf-8"))
    return payload


def test_pin_records_the_canonical_gnn_revision() -> None:
    pin = _pin_payload()
    assert pin["schema"] == "gnn-importer-pin/v1"
    assert pin["tag"] == "v6.0.0"
    assert pin["commit"] == "fe5f9cc0d717e71e3855e0029843da4cc98ef3d4"
    assert str(pin["repository"]).endswith("/Generalized_Notation_Notation")
    assert len(pin["parser_files"]) == 5


def test_spec_rejects_ambiguous_bindings(tmp_path: Path) -> None:
    text = SPEC_PATH.read_text(encoding="utf-8")
    path = tmp_path / SPEC_PATH.name
    path.write_text(text.replace("cards:game=kuhn", "cards:game=kuhn\ncards:game=war"), "utf-8")
    with pytest.raises(ValueError, match="duplicate CardGameBinding key"):
        read_gnn(path)


def test_pin_digests_match_the_installed_distribution() -> None:
    pin = _pin_payload()
    distribution = metadata.distribution("generalized-notation-notation")
    assert distribution.version == pin["tag"].removeprefix("v")
    for relative, expected in pin["parser_files"].items():
        installed = Path(distribution.locate_file(relative.removeprefix("src/")))
        assert hashlib.sha256(installed.read_bytes()).hexdigest() == expected, relative


def test_policy_dimension_matches_the_declared_controls_and_horizon(spec: GNNSpec) -> None:
    # G bounds the policy posterior, so it is the control product repeated over
    # the declared planning horizon: 2 actions over 3 steps is 8 policies.
    actions = spec.variable("u_c2").dimensions[0]
    horizon = spec.time.horizon
    assert actions == 2
    assert horizon == 3
    expected = [int(actions) ** int(horizon)]
    parsed = MarkdownGNNParser().parse_string(SPEC_PATH.read_text(encoding="utf-8"))
    policy = next(variable for variable in parsed.model.variables if variable.name == "G")
    assert policy.dimensions == expected
    assert "dimension_references" not in policy.constraints
    assert spec.variable("G").dimensions == tuple(expected)


def test_validator_reports_an_unavailable_runtime_as_exit_2(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment.pop("GNN_ROOT", None)
    environment.pop("GNN_RUNTIME_PYTHON", None)
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "validate_gnn_spec.py"),
            "--gnn-runtime",
            str(tmp_path / "unavailable-python"),
            "--receipt",
            str(tmp_path / "receipt.json"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )
    assert completed.returncode == 2
    assert "not run" in completed.stderr


@pytest.mark.gnn_runtime
def test_pinned_parser_validates_the_committed_spec(tmp_path: Path) -> None:
    receipt = tmp_path / "gnn-receipt.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "validate_gnn_spec.py"),
        "--gnn-runtime",
        sys.executable,
        "--receipt",
        str(receipt),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["spec_sha256"] == hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest()
    assert payload["failures"] == []
    assert payload["gnn_version"] == str(_pin_payload()["tag"]).removeprefix("v")
    assert payload["semantic_valid"] is True
    assert payload["consistency_score"] == 1.0
