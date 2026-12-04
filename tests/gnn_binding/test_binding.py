"""GNN document binding tests: declared structure in, derived model out.

Two documents are exercised: the committed Kuhn specification
(``specs/kuhn_aif_p1.gnn.md``, owned by the core engine lane) and the blackjack
agent file this lane adds (``src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md``).
The pinned-parser conformance check also runs against the installed distribution.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from gnn_cards.gnn import (
    BLACKJACK_TEMPLATE,
    REQUIRED_BINDINGS,
    TEMPLATE_DIR,
    BindingError,
    CardGameBinding,
    binding_receipt,
    conformance_failures,
    connection_failures,
    declared_beta,
    declared_horizon,
    load_document,
    model_from_spec,
    read_gnn,
    source_arguments,
    structure_from_spec,
)
from gnn_cards.spec import GNNSpec, TimeSpecification

ROOT = Path(__file__).resolve().parents[2]
KUHN_SPEC = ROOT / "specs" / "kuhn_aif_p1.gnn.md"


@pytest.fixture(scope="module")
def blackjack_spec():
    return read_gnn(BLACKJACK_TEMPLATE)


@pytest.fixture(scope="module")
def kuhn_spec():
    return read_gnn(KUHN_SPEC)


def test_blackjack_template_lives_in_the_package() -> None:
    assert BLACKJACK_TEMPLATE.parent == TEMPLATE_DIR
    assert BLACKJACK_TEMPLATE.is_file()


def test_card_game_binding_is_read_from_the_document(blackjack_spec) -> None:
    binding = CardGameBinding.from_spec(blackjack_spec)
    assert binding.game == "blackjack"
    assert binding.deck == "french52"
    assert binding.focal_seat == 0
    assert binding.a_source == "derived(shoe=infinite)"
    assert binding.b_source == "derived(shoe=infinite,dealer=S17)"
    assert binding.c_source == "payoff_to_logpref(beta=1.0)"
    payload = binding.to_json()
    assert payload["game"] == "blackjack"
    assert payload["focal_seat"] == 0
    assert payload["extra"] == {}
    assert set(payload) >= {"game", "deck", "focal_seat", "a_source", "b_source", "c_source"}


def test_missing_bindings_are_rejected(tmp_path: Path) -> None:
    text = BLACKJACK_TEMPLATE.read_text(encoding="utf-8")
    for key in REQUIRED_BINDINGS:
        damaged = tmp_path / f"missing-{key.replace(':', '-')}.gnn.md"
        damaged.write_text(
            "\n".join(line for line in text.splitlines() if not line.startswith(key)),
            encoding="utf-8",
        )
        with pytest.raises(BindingError, match=key.replace(":", r"\:")):
            CardGameBinding.from_spec(read_gnn(damaged))


def test_structure_matches_the_derived_model(blackjack_spec, kuhn_spec) -> None:
    blackjack = structure_from_spec(blackjack_spec)
    assert blackjack.factor_dims == (30, 10, 8, 3)
    assert blackjack.modality_dims == (30, 10, 5)
    assert blackjack.control_dims == (2, 1, 2, 2)
    assert blackjack.factor_names == ("s_f0", "s_f1", "s_f2", "s_f3")

    kuhn = structure_from_spec(kuhn_spec)
    assert kuhn.factor_dims == (3, 3, 6)
    assert kuhn.modality_dims == (3, 3, 5)
    # The committed document declares only u_c2; the uncontrollable factors get
    # a synthesised single-control dimension.
    assert kuhn.control_dims == (1, 1, 2)


def test_declared_parameters_come_from_the_document(blackjack_spec, kuhn_spec) -> None:
    assert declared_beta(blackjack_spec) == pytest.approx(1.0)
    assert declared_horizon(blackjack_spec) == 2
    assert declared_horizon(kuhn_spec) == 3


def test_binding_uses_structured_horizon_and_accepts_old_constructor(blackjack_spec) -> None:
    assert blackjack_spec.time == TimeSpecification("Dynamic", "DiscreteTime", 2)
    one_step = replace(blackjack_spec, time=replace(blackjack_spec.time, horizon=1))
    assert model_from_spec(one_step).policy_len == 1

    original = GNNSpec(
        blackjack_spec.path, blackjack_spec.sections, blackjack_spec.variables,
        blackjack_spec.parameters, blackjack_spec.connections, blackjack_spec.bindings,
        blackjack_spec.model_name, blackjack_spec.sha256, blackjack_spec.commit,
    )
    assert model_from_spec(original).policy_len == 2


def test_source_arguments_parse_key_value_tokens() -> None:
    assert source_arguments("derived(shoe=infinite,dealer=S17)") == {
        "shoe": "infinite",
        "dealer": "S17",
    }
    assert source_arguments("payoff_to_logpref(beta=2.5)") == {"beta": "2.5"}
    assert source_arguments("derived(opponent=learned_dirichlet(alpha=1.0))") == {
        "opponent": "learned_dirichlet"
    }
    assert source_arguments("derived()") == {}


def test_model_from_spec_uses_the_declared_parameters(blackjack_spec, kuhn_spec) -> None:
    model = model_from_spec(blackjack_spec)
    assert model.name == "blackjack_aif_p1"
    assert model.policy_len == 2
    assert model.factor_dims == (30, 10, 8, 3)
    assert model.a_dependencies == ((0,), (1,), (0, 2))
    assert model.b_dependencies == ((0, 3), (1,), (2, 1), (3,))
    assert model.A[2].shape == (5, 30, 8)
    assert conformance_failures(blackjack_spec, model) == []

    kuhn = model_from_spec(kuhn_spec, abstraction={"opponent": "canonical_equilibrium"})
    assert kuhn.name == "kuhn_aif_p1"
    assert kuhn.policy_len == 3
    assert conformance_failures(kuhn_spec, kuhn) == []


def test_abstraction_overrides_the_declared_parameters(blackjack_spec) -> None:
    model = model_from_spec(blackjack_spec, abstraction={"beta": 2.0, "policy_len": 1})
    assert model.policy_len == 1
    assert model.n_policies() == 8
    reference = model_from_spec(blackjack_spec)
    assert not np.allclose(model.C[2], reference.C[2])
    assert np.allclose(model.C[2], 2.0 * np.asarray(reference.metadata["payoffs"]))


def test_conformance_failures_detect_a_wrong_declared_dimension(
    blackjack_spec, tmp_path: Path
) -> None:
    text = BLACKJACK_TEMPLATE.read_text(encoding="utf-8")
    damaged = tmp_path / "wrong-dim.gnn.md"
    damaged.write_text(text.replace("s_f0[30,1", "s_f0[29,1", 1), encoding="utf-8")
    assert "s_f0[29" in damaged.read_text(encoding="utf-8")  # the damage landed
    spec = read_gnn(damaged)
    model = model_from_spec(blackjack_spec)
    failures = conformance_failures(spec, model)
    assert any("s_f0" in item and "29" in item for item in failures), failures
    with pytest.raises(BindingError, match="does not conform"):
        model_from_spec(spec)


def test_connection_failures_detect_a_contradicted_edge(blackjack_spec, tmp_path: Path) -> None:
    model = model_from_spec(blackjack_spec)
    assert connection_failures(blackjack_spec, model) == []

    text = BLACKJACK_TEMPLATE.read_text(encoding="utf-8")
    extra = tmp_path / "extra-edge.gnn.md"
    extra.write_text(text.replace("s_f0-A_m0", "s_f0-A_m0\ns_f2-A_m0", 1), encoding="utf-8")
    failures = connection_failures(read_gnn(extra), model)
    assert any("s_f2" in item and "A_m0" in item for item in failures), failures
    with pytest.raises(BindingError, match="does not conform"):
        model_from_spec(read_gnn(extra))

    # Under-declaration is allowed: the document may stay silent about a
    # dependency the derivation still needs.
    sparse = tmp_path / "sparse-edge.gnn.md"
    sparse.write_text(text.replace("s_f2-A_m0\n", "", 1), encoding="utf-8")
    assert connection_failures(read_gnn(sparse), model) == []


def test_connection_failures_respect_reverse_arrows(blackjack_spec, tmp_path) -> None:
    model = model_from_spec(blackjack_spec)
    source = BLACKJACK_TEMPLATE.read_text(encoding="utf-8")
    path = tmp_path / "reverse-edge.gnn.md"
    path.write_text(source.replace("s_f0-A_m0", "A_m0 < s_f0", 1), encoding="utf-8")
    assert connection_failures(read_gnn(path), model) == []
    path.write_text(source.replace("s_f0-A_m0", "A_m0 < s_f2", 1), encoding="utf-8")
    assert connection_failures(read_gnn(path), model) == [
        "declared s_f2-A_m0 but A_m0 depends on factors (0,)"
    ]


def test_binding_receipt_is_machine_readable(blackjack_spec) -> None:
    model = model_from_spec(blackjack_spec)
    receipt = binding_receipt(blackjack_spec, model)
    assert receipt["document"] == str(BLACKJACK_TEMPLATE)
    assert receipt["document_sha256"] == hashlib.sha256(BLACKJACK_TEMPLATE.read_bytes()).hexdigest()
    assert receipt["document_commit"] is None
    assert receipt["runtime_parser"] == blackjack_spec.runtime_parser.to_json()
    assert receipt["gnn_section"] == "BlackjackAIF_P1"
    assert receipt["binding"]["game"] == "blackjack"
    assert receipt["conformance_failures"] == []
    assert receipt["derived"]["n_policies"] == model.n_policies()
    assert receipt["structure"]["a_dependencies"] == [[0], [1], [0, 2]]
    json.dumps(receipt)  # the receipt must be JSON-serialisable


def _git_head() -> str | None:
    """``HEAD`` of the checkout holding the tests, or ``None`` outside a repository."""

    completed = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    return completed.stdout.strip() if completed.returncode == 0 else None


def test_load_document_reads_a_pinned_commit() -> None:
    """``pin`` reads the document from a commit of its own repository."""

    head = _git_head()
    if head is None:
        pytest.skip("the tests are not running inside a git checkout")
    pinned = load_document(KUHN_SPEC, pin=head)
    assert pinned.path == KUHN_SPEC
    assert pinned.commit == head
    assert pinned.bindings["cards:game"] == "kuhn"
    working = read_gnn(KUHN_SPEC)
    assert pinned.variables == working.variables
    assert model_from_spec(pinned, abstraction={"opponent": "uniform"}).factor_dims == (3, 3, 6)


def test_load_document_rejects_a_bad_pin() -> None:
    with pytest.raises(BindingError, match="40-hex"):
        load_document(KUHN_SPEC, pin="not-a-commit")
    if _git_head() is None:
        pytest.skip("the tests are not running inside a git checkout")
    with pytest.raises(BindingError, match="does not contain"):
        load_document(KUHN_SPEC, pin="0" * 40)


def test_unknown_game_is_reported_as_a_binding_error(tmp_path: Path) -> None:
    text = BLACKJACK_TEMPLATE.read_text(encoding="utf-8")
    damaged = tmp_path / "unknown-game.gnn.md"
    damaged.write_text(text.replace("cards:game=blackjack", "cards:game=cribbage"), "utf-8")
    with pytest.raises(ValueError, match="no derivation for game"):
        model_from_spec(read_gnn(damaged))


@pytest.mark.gnn_runtime
def test_pinned_parser_validates_the_blackjack_template(tmp_path: Path) -> None:
    receipt = tmp_path / "blackjack-receipt.json"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "validate_gnn_spec.py"),
        "--gnn-runtime",
        sys.executable,
        "--spec",
        str(BLACKJACK_TEMPLATE),
        "--receipt",
        str(receipt),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["failures"] == []
    assert payload["semantic_valid"] is True
    assert payload["consistency_score"] == 1.0
