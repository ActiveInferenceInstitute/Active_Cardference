"""Agent-file coverage: every modelled catalog game binds, war is a non-model.

This file is the coverage gate for the multi-game extension: one entry per
committed game with an agent file, each one bound to its derivation, plus the
documented refusal for war and the pinned-parser conformance runs for the
templates this lane added.

Kuhn's agent file lives in ``specs/`` and belongs to the core lane; it is read
here, never edited.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scripts.validate_gnn_spec import declaration_failures, verify_execution

from gnn_cards.aif import derive_model
from gnn_cards.aif.derive_ab import WAR_NON_MODEL_REASON
from gnn_cards.aif.derive_baccarat import BACCARAT_DIMS
from gnn_cards.aif.derive_leduc import LEDUC_DIMS
from gnn_cards.aif.render_numpy import NumPyRenderer
from gnn_cards.games import available_games
from gnn_cards.gnn import (
    BACCARAT_TEMPLATE,
    GAME_TEMPLATES,
    LEDUC_TEMPLATE,
    PLAY_TEMPLATES,
    TEMPLATE_DIR,
    binding_receipt,
    declared_horizon,
    load_document,
    model_from_spec,
    structure_from_spec,
)
from gnn_cards.spec import parse_gnn_local

ROOT = Path(__file__).resolve().parents[2]
KUHN_SPEC = ROOT / "specs" / "kuhn_aif_p1.gnn.md"
BLACKJACK_TEMPLATE = TEMPLATE_DIR / "blackjack_aif_p1.gnn.md"

# game -> (document, factor dims, modality dims, control dims, policies)
GAMES = {
    "kuhn": (KUHN_SPEC, (3, 3, 6), (3, 3, 5), (1, 1, 2), 8),
    "leduc": (
        LEDUC_TEMPLATE,
        LEDUC_DIMS.factor_dims,
        LEDUC_DIMS.modality_dims,
        LEDUC_DIMS.control_dims,
        27,
    ),
    "blackjack": (BLACKJACK_TEMPLATE, (30, 10, 8, 3), (30, 10, 5), (2, 1, 2, 2), 64),
    "baccarat": (
        BACCARAT_TEMPLATE,
        BACCARAT_DIMS.factor_dims,
        BACCARAT_DIMS.modality_dims,
        BACCARAT_DIMS.control_dims,
        3,
    ),
}


# Every shipped agent file, discovered rather than listed, so a new document
# joins the consumption-contract test without anyone remembering to add it. The
# guard test below names the count and fails if the set moves in either
# direction.
SPEC_DIR = ROOT / "specs"
AGENT_FILES = sorted(
    [*SPEC_DIR.glob("*_aif_*.gnn.md"), *TEMPLATE_DIR.glob("*.gnn.md")]
)
EXPECTED_AGENT_FILES = 14


@pytest.mark.parametrize("game", sorted(GAMES))
def test_agent_file_binds_without_conformance_failures(game: str) -> None:
    """The declared structure and the derived model agree for every agent file."""

    document, factors, modalities, controls, policies = GAMES[game]
    spec = load_document(document)
    model = model_from_spec(spec)
    assert model.factor_dims == factors
    assert model.modality_dims == modalities
    assert model.control_dims == controls
    assert model.n_policies() == policies
    failures = binding_receipt(spec, model)["conformance_failures"]
    assert failures == []


def test_every_shipped_agent_file_is_examined() -> None:
    """The consumption test discovers the research and playable documents."""

    names = [path.name for path in AGENT_FILES]
    assert len(names) == EXPECTED_AGENT_FILES, (
        f"the consumption-contract test examines {len(names)} shipped agent "
        f"files, expected {EXPECTED_AGENT_FILES}: {names}"
    )
    assert set(PLAY_TEMPLATES) == set(available_games()) - {"war"}
    tabled = {document for document, *_ in GAMES.values()} | set(PLAY_TEMPLATES.values())
    assert set(AGENT_FILES) == tabled, (
        "the binding table and the discovered agent files disagree: discovered "
        f"{sorted(path.name for path in AGENT_FILES)}, tabled "
        f"{sorted(path.name for path in tabled)}"
    )
    print(f"examined {len(names)} shipped agent files: {', '.join(names)}")


@pytest.mark.parametrize(
    "document", AGENT_FILES, ids=lambda path: path.name.removesuffix(".gnn.md")
)
def test_renderer_consumes_exactly_the_declared_structure(document: Path) -> None:
    """Every shipped document's declaration is what the renderer consumes.

    Two instances of one class are on record: blackjack published a provisional
    four-axis encoding against three declared modalities, and Leduc published
    three observation indices against four declared modalities of another count.
    Both were only caught when something tried to consume them. This check
    compares the document field with the derivation and with the renderer for
    every shipped agent file, and names the game, the field and both numbers
    when they differ (``blackjack: o_m2 declares 5, the derivation has 4``).
    """

    spec = load_document(document)
    model = model_from_spec(spec)
    declared = structure_from_spec(spec)
    game = binding_receipt(spec, model)["binding"]["game"]
    renderer = NumPyRenderer(model)

    assert len(model.modality_dims) == len(declared.modality_dims), (
        f"{game}: the document declares {len(declared.modality_dims)} modalities, "
        f"the derivation has {len(model.modality_dims)}"
    )
    for m, (name, size) in enumerate(
        zip(declared.modality_names, declared.modality_dims, strict=True)
    ):
        derived = int(model.A[m].shape[0])
        assert derived == size, f"{game}: {name} declares {size}, the derivation has {derived}"

    # The renderer takes one entry per declared modality and returns one
    # posterior per declared factor, each at the declared size.
    posteriors = renderer.infer_states([0] * len(declared.modality_dims))
    assert len(posteriors) == len(declared.factor_dims), (
        f"{game}: the document declares {len(declared.factor_dims)} factors, "
        f"the renderer returned {len(posteriors)}"
    )
    for f, (name, size) in enumerate(
        zip(declared.factor_names, declared.factor_dims, strict=True)
    ):
        assert posteriors[f].shape == (size,), (
            f"{game}: {name} declares {size}, the renderer returned "
            f"{posteriors[f].shape}"
        )

    # The policy table is the declared controls at the declared horizon.
    horizon = declared_horizon(spec)
    expected = int(np.prod(np.asarray(declared.control_dims))) ** horizon
    assert renderer.policies.shape == (expected, horizon, len(declared.factor_dims)), (
        f"{game}: the declared controls and horizon give {expected} policies at "
        f"horizon {horizon}, the renderer has shape {renderer.policies.shape}"
    )

    # A wrong-length encoding is refused, and the refusal names both counts.
    declared_count = len(declared.modality_dims)
    with pytest.raises(ValueError) as refusal:
        renderer.infer_states([0] * (declared_count + 1))
    text = str(refusal.value)
    assert str(declared_count) in text and str(declared_count + 1) in text, (
        f"{game}: the document declares {declared_count} modalities; the refusal "
        f"for {declared_count + 1} entries was {text!r}, which does not name "
        f"both counts"
    )


@pytest.mark.parametrize("game", sorted(GAMES))
def test_binding_receipt_names_the_document_and_section(game: str) -> None:
    document = GAMES[game][0]
    spec = load_document(document)
    receipt = binding_receipt(spec, model_from_spec(spec))
    assert receipt["binding"]["game"] == game
    assert receipt["binding"]["focal_seat"] == 0
    assert receipt["binding"]["c_source"] == "payoff_to_logpref(beta=1.0)"
    assert receipt["gnn_section"]
    assert receipt["structure"]["factors"]
    assert receipt["structure"]["controls"]
    assert receipt["derived"]["n_policies"] == GAMES[game][4]


def test_package_templates_cover_the_modelled_games() -> None:
    assert set(GAME_TEMPLATES) == {"blackjack", "leduc", "baccarat"}
    for path in GAME_TEMPLATES.values():
        assert path.is_file()
    # Kuhn's agent file is repository-level and stays that way.
    assert KUHN_SPEC.is_file() and KUHN_SPEC.parent.name == "specs"


def test_war_is_a_documented_non_model() -> None:
    """War is refused with its reason, and the reason points at the coverage table."""

    with pytest.raises(ValueError, match="no decisions"):
        derive_model("war", 0)
    assert "templates/README.md" in WAR_NON_MODEL_REASON
    readme = (TEMPLATE_DIR / "README.md").read_text(encoding="utf-8")
    for game in ("War", "Kuhn", "Leduc", "Blackjack", "Baccarat"):
        assert game in readme
    assert "non-model" in readme
    assert "war" not in GAME_TEMPLATES
    assert not (TEMPLATE_DIR / "war_aif_p1.gnn.md").exists()


def test_unknown_game_still_reports_its_own_error() -> None:
    with pytest.raises(ValueError, match="no derivation for game"):
        derive_model("cribbage", 0)


def _pinned_runtime_python() -> str | None:
    runtime = os.environ.get("GNN_RUNTIME_PYTHON")
    if runtime and Path(runtime).is_file():
        return runtime
    root = os.environ.get("GNN_ROOT")
    if root:
        candidate = Path(root) / ".venv" / "bin" / "python"
        if candidate.is_file():
            return str(candidate)
    return None


@pytest.mark.gnn_runtime
@pytest.mark.parametrize(
    "document",
    AGENT_FILES,
    ids=lambda path: Path(path).stem,
)
def test_pinned_parser_validates_every_agent_file(document: Path, tmp_path: Path) -> None:
    """Every committed agent file passes pinned parsing, binding, and inference."""

    runtime = _pinned_runtime_python()
    if runtime is None:
        pytest.skip(
            "no pinned GNN runtime: set GNN_RUNTIME_PYTHON to an interpreter with the pinned "
            "distribution, or GNN_ROOT to a checkout that has one"
        )
    receipt = tmp_path / f"{Path(document).stem}-receipt.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "validate_gnn_spec.py"),
        "--spec",
        str(document),
        "--receipt",
        str(receipt),
    ]
    if os.environ.get("GNN_ROOT"):
        command += ["--gnn-root", os.environ["GNN_ROOT"], "--python", runtime]
    else:
        command += ["--gnn-runtime", runtime]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["failures"] == []
    assert payload["semantic_valid"] is True
    assert payload["consistency_score"] == 1.0
    spec = load_document(document)
    assert payload["spec_sha256"] == spec.sha256
    execution = payload["execution"]
    assert execution["backend"] == "numpy"
    assert execution["exact_match"] is True
    assert execution["production_parse_exact_match"] is True
    assert spec.runtime_parser is not None
    assert execution["production_parser"] == spec.runtime_parser.to_json()
    assert execution["policy_horizon"] == declared_horizon(spec)
    assert execution["upstream_parameter_names"] == sorted(spec.parameters)
    if document in PLAY_TEMPLATES.values():
        assert execution["model_source"] == "literal_play"
        assert execution["tensor_counts"] == {"A": 2, "B": 2, "C": 2, "D": 2, "E": 1}
    else:
        assert execution["model_source"] == "analytical_derivation"
    assert len(execution["steps"]) == 2


def test_execution_gate_checks_literal_parser_values() -> None:
    path = PLAY_TEMPLATES["kuhn"]
    spec = parse_gnn_local(path.read_bytes(), path=path)
    parsed = load_document(path)
    parameters = dict(parsed.parameters)
    values = [list(row) for row in parameters["A_m0"]]
    # The candidate keeps this column normalized but changes its binding.
    values[0][0] -= 1e-8
    values[1][0] += 1e-8
    parameters["A_m0"] = tuple(tuple(row) for row in values)
    with pytest.raises(ValueError, match=r"bound A\[0\] differs"):
        verify_execution(spec, replace(parsed, parameters=parameters))


def test_conformance_checks_the_parsed_horizon() -> None:
    path = PLAY_TEMPLATES["kuhn"]
    spec = parse_gnn_local(path.read_bytes(), path=path)
    parsed = load_document(path)
    assert parsed.time is not None
    changed = replace(parsed, time=replace(parsed.time, horizon=2))
    assert declaration_failures(spec, changed) == ["Time horizon differs from the reference reader"]
