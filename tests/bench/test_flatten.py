"""The flattened single-factor equivalent of a declared multi-factor model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import gnn_cards.bench.flatten as flatten_module
from gnn_cards.agents.aif import ActiveInferenceAgent, DiscreteModel
from gnn_cards.aif import DerivedModel
from gnn_cards.api import LegalActions, Observation
from gnn_cards.bench.compare import main
from gnn_cards.bench.flatten import (
    DEFAULT_TOLERANCE,
    LEARNING_NOTE,
    FlatteningNotEquivalent,
    _assemble_joint_tensors,
    _verify_reduction,
    flatten_document,
    flatten_model,
    joint_index,
)

KUHN_DOCUMENT = Path("specs/kuhn_aif_p1.gnn.md")
LEDUC_DOCUMENT = Path("src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md")


def _reachable(a: np.ndarray, b: np.ndarray, d: np.ndarray) -> np.ndarray:
    """States the flat model can hold belief on, closing its prior support under its own B."""
    live = d > 0.0
    for _ in range(int(a.shape[1]) + 1):
        grown = live | b[:, live, :].any(axis=(1, 2))
        if grown.sum() == live.sum():
            break
        live = grown
    return live


def _two_factor_model() -> DerivedModel:
    """A two-factor, two-modality model whose joint is exactly a product."""
    return DerivedModel(
        name="two-factor-product",
        factor_names=("s0", "s1"),
        factor_dims=(2, 2),
        modality_names=("o0", "o1"),
        modality_dims=(2, 2),
        control_names=("c0", "c1"),
        control_dims=(1, 1),
        a_dependencies=((0,), (1,)),
        b_dependencies=((0,), (1,)),
        A=(
            np.array([[0.9, 0.1], [0.1, 0.9]]),
            np.array([[0.8, 0.2], [0.2, 0.8]]),
        ),
        B=(
            np.array([[[1.0], [0.0]], [[0.0], [1.0]]]),
            np.array([[[0.0], [1.0]], [[1.0], [0.0]]]),
        ),
        C=(np.zeros(2), np.zeros(2)),
        D=(np.array([0.5, 0.5]), np.array([0.5, 0.5])),
        E=np.array([1.0]),
    )


def test_joint_index_varies_the_rightmost_dimension_fastest() -> None:
    dims = (2, 3, 4)
    order = [joint_index(parts, dims, what="test") for parts in np.ndindex(*dims)]
    assert order == list(range(24))
    assert joint_index((1, 0, 0), dims, what="test") == 12
    with pytest.raises(ValueError, match="outside dimension"):
        joint_index((0, 0, 4), dims, what="test")


def test_positional_actions_and_an_action_encoder_are_mutually_exclusive() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        DiscreteModel.build(
            A=[[0.5, 0.5], [0.5, 0.5]],
            B=np.full((2, 2, 2), 0.5),
            C=[0.0, 0.0],
            D=[0.5, 0.5],
            E=[0.5, 0.5],
            action_names=("left", "right"),
            action_encoder=lambda action: int(action == "right"),
            positional_actions=True,
        )


def test_a_positional_model_reads_the_action_by_its_position() -> None:
    model = DiscreteModel.build(
        A=[[1.0, 0.0], [0.0, 1.0]],
        B=np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]]),
        C=[0.0, 5.0],
        D=[0.5, 0.5],
        E=[0.5, 0.5],
        action_names=("pass", "bet"),  # labels only: the axis is positional
        positional_actions=True,
        observation_encoder=lambda observation: int(observation.private["o"]),
    )
    agent = ActiveInferenceAgent(model, deterministic=True)
    agent.reset(0, None, np.random.default_rng(0))  # type: ignore[arg-type]
    observation = Observation(player=0, visible={}, private={"o": 0})
    # The game offers actions this model never named; position is what counts.
    chosen = agent.act(observation, LegalActions(actions=("fold", "call")))
    assert chosen == "call"


def test_kuhn_flattens_to_an_exact_single_factor_equivalent() -> None:
    if not KUHN_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Kuhn document is not in this checkout")
    flattened = flatten_document(KUHN_DOCUMENT, action_names=("pass", "bet"))
    model = flattened.model
    provenance = flattened.to_dict()
    assert provenance["kind"] == "flattened-equivalent"
    assert provenance["factor_dims"] == [3, 3, 6]
    assert provenance["modality_dims"] == [3, 3, 5]
    assert provenance["control_dims"] == [1, 1, 2]
    assert provenance["learning"] == LEARNING_NOTE
    assert provenance["positional_actions"] is True
    assert provenance["ordering"]["observation"].endswith("rightmost modality fastest")
    assert model.A.shape == (45, 54)
    assert model.B.shape == (54, 54, 2)
    assert model.positional_actions is True
    assert model.n_actions == 2
    # The reduction is checked against numpy's own C-order view, on every row and
    # not on marginals alone, and the declared priors are one vector up to
    # normalisation (14 of the 45 observations constrain them), so this is exact
    # rather than approximate.
    checks = provenance["checks"]
    assert checks["A_marginals_max_deviation"] == 0.0
    assert checks["B_marginals_max_deviation"] == 0.0
    assert checks["C_max_deviation"] == 0.0
    assert checks["A_rows_compared"] == 45
    assert checks["A_mismatched_rows"] == 0
    assert checks["A_max_row_deviation"] == 0.0
    assert checks["A_sample_mismatched_row"] is None
    assert checks["B_columns_compared"] == 54 * 2
    assert checks["B_mismatched_columns"] == 0
    assert checks["B_max_column_deviation"] == 0.0
    assert checks["B_sample_mismatched_column"] is None
    assert checks["C_rows_compared"] == 45
    assert checks["C_mismatched_rows"] == 0
    # The declaration's own joint does not cover the axis product of its modality
    # dims: 31 of the 45 rows carry no likelihood at all, and 35 are unreachable
    # from the declaration's own prior under its own transitions. Those are
    # structural censuses, not defects of the reduction (see the module docstring).
    a = np.asarray(flattened.document["A"], dtype=np.float64)
    b = np.asarray(flattened.document["B"], dtype=np.float64)
    d = np.asarray(flattened.document["D"], dtype=np.float64)
    support = a > 0.0
    live = _reachable(a, b, d)
    assert int((~support.any(axis=1)).sum()) == 31
    assert int((~(support & live).any(axis=1)).sum()) == 35
    assert int((d > 0.0).sum()) == 6
    assert int(live.sum()) == 30
    prior = provenance["prior"]
    assert prior["probes"] == 14
    assert prior["max_deviation"] == 0.0
    assert prior["covered_states"] == prior["total_states"] == 54
    assert len(provenance["flat_model_digest"]) == 64


def test_leduc_is_exact_on_every_row_and_its_joint_support_is_a_census() -> None:
    """816 joint rows, all of them compared, 576 impossible and 726 unreachable."""

    if not LEDUC_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Leduc document is not in this checkout")
    flattened = flatten_document(LEDUC_DOCUMENT, action_names=("fold", "call", "raise"))
    checks = flattened.provenance["checks"]
    assert flattened.model.A.shape == (816, 1836)
    assert flattened.model.B.shape == (1836, 1836, 3)
    assert checks["A_rows_compared"] == 816
    assert checks["A_mismatched_rows"] == 0
    assert checks["A_max_row_deviation"] == 0.0
    assert checks["B_columns_compared"] == 1836 * 3
    assert checks["B_mismatched_columns"] == 0
    assert checks["C_rows_compared"] == 816
    assert checks["C_mismatched_rows"] == 0
    a = np.asarray(flattened.document["A"], dtype=np.float64)
    b = np.asarray(flattened.document["B"], dtype=np.float64)
    d = np.asarray(flattened.document["D"], dtype=np.float64)
    support = a > 0.0
    live = _reachable(a, b, d)
    # Structural censuses of the declaration's own joint, recorded so the report's
    # figures are reproducible: the joint observation space is the axis product of
    # four modality dims (3 * 4 * 4 * 17), and the declaration's own joint leaves
    # most of it impossible. Neither count is a refusal trigger: a criterion that
    # refuses on them refuses Kuhn's flat rungs as well (31 of 45, 35 of 45).
    assert int((~support.any(axis=1)).sum()) == 576
    assert int((~(support & live).any(axis=1)).sum()) == 726
    assert int((d > 0.0).sum()) == 9
    assert int(live.sum()) == 342


def test_a_synthetic_product_that_is_the_joint_passes_every_row() -> None:
    """A declared model whose joint is exactly a product is exact on every row."""

    model = _two_factor_model()
    flattened = flatten_model(model)
    checks = flattened.provenance["checks"]
    assert checks["A_rows_compared"] == 4
    assert checks["A_mismatched_rows"] == 0
    assert checks["B_columns_compared"] == 4
    assert checks["B_mismatched_columns"] == 0
    assert checks["C_rows_compared"] == 4
    assert checks["C_mismatched_rows"] == 0
    a = np.asarray(flattened.document["A"], dtype=np.float64).reshape(2, 2, 2, 2)
    declared = (
        np.asarray(model.A[0], dtype=np.float64),
        np.asarray(model.A[1], dtype=np.float64),
    )
    for o0 in range(2):
        for o1 in range(2):
            for s0 in range(2):
                for s1 in range(2):
                    product = float(declared[0][o0, s0]) * float(declared[1][o1, s1])
                    assert a[o0, o1, s0, s1] == pytest.approx(product)


def test_a_row_level_defect_that_keeps_every_marginal_exact_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A coupling term that cancels in both marginals is still caught on the rows."""

    model = _two_factor_model()
    a_joint, b_joint, preferences = _assemble_joint_tensors(model)
    # Every modality's marginal sums this away -- the signed term cancels across
    # the other modality's values -- while each row is wrong by 1e-3.
    sign = np.array([[-1.0, 1.0], [1.0, -1.0]]).reshape(4, 1)
    perturbed = a_joint + 1e-3 * sign
    checks = _verify_reduction(
        model, perturbed, b_joint, preferences, tolerance=DEFAULT_TOLERANCE
    )
    assert checks["A_marginals_max_deviation"] < DEFAULT_TOLERANCE
    assert checks["A_mismatched_rows"] == 4
    assert checks["A_max_row_deviation"] == pytest.approx(1e-3)
    assert checks["A_sample_mismatched_row"] is not None
    monkeypatch.setattr(
        flatten_module,
        "_assemble_joint_tensors",
        lambda _model: (perturbed, b_joint, preferences),
    )
    with pytest.raises(FlatteningNotEquivalent, match="4 of 4 observation rows"):
        flatten_model(model)


def test_a_conditioned_prior_with_no_static_equivalent_is_refused() -> None:
    """Two observations that see the same state must agree, or the rung is not run."""

    def inconsistent(observations: object) -> tuple[np.ndarray, np.ndarray]:
        # The same state is reachable from both probes, and the hook disagrees
        # about its mass, so no single prior vector can reproduce it.
        first = int(np.argmax(np.asarray(observations, dtype=object)[0]))
        return (np.array([1.0, 0.0]) if first == 0 else np.array([0.0, 1.0]),
                np.array([1.0, 0.0]))

    model = DerivedModel(
        name="two-factor",
        factor_names=("s0", "s1"),
        factor_dims=(2, 2),
        modality_names=("o0", "o1"),
        modality_dims=(2, 2),
        control_names=("c0", "c1"),
        control_dims=(1, 1),
        a_dependencies=((0,), (1,)),
        b_dependencies=((0,), (1,)),
        A=(
            np.array([[0.9, 0.1], [0.1, 0.9]]),
            np.array([[0.9, 0.1], [0.1, 0.9]]),
        ),
        B=(
            np.array([[[1.0], [0.0]], [[0.0], [1.0]]]),
            np.array([[[0.0], [1.0]], [[1.0], [0.0]]]),
        ),
        C=(np.zeros(2), np.zeros(2)),
        D=(np.array([0.5, 0.5]), np.array([0.5, 0.5])),
        E=np.array([1.0]),
        initial_prior=inconsistent,
    )
    with pytest.raises(FlatteningNotEquivalent, match="not one vector up to normalisation"):
        flatten_model(model)


def test_the_cli_runs_a_rung_on_the_flattened_equivalent(tmp_path: Path) -> None:
    if not KUHN_DOCUMENT.exists():  # pragma: no cover - the document is committed
        pytest.skip("the declared Kuhn document is not in this checkout")
    out = tmp_path / "flat-rung.json"
    document = tmp_path / "flat-model.json"
    code = main(
        [
            "--game",
            "kuhn",
            "--agents",
            "aif-full,first-legal",
            "--reference",
            "aif-full",
            "--flatten-model",
            str(KUHN_DOCUMENT),
            "--flatten-action-names",
            "pass,bet",
            "--flatten-out",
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
    if code == 2:  # pragma: no cover - kuhn is in the repository
        pytest.skip("kuhn does not load or bind in this checkout")
    assert code == 0
    payload = json.loads(out.read_text())
    source = payload["results"]["model_source"]
    assert payload["receipt"]["status"] == "ran"
    assert source["kind"] == "flattened-equivalent"
    assert source["learning"] == LEARNING_NOTE
    assert source["document"].endswith("kuhn_aif_p1.gnn.md")
    assert source["prior"]["max_deviation"] == 0.0
    assert payload["results"]["game_source"]["kind"] == "games-loader"
    written = json.loads(document.read_text())
    assert written["positional_actions"] is True
    assert len(written["D"]) == 54
