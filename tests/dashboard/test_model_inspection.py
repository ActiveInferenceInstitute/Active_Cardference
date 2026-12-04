"""The model lab returns the actual bound tensors and refuses unpinned bytes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from gnn_cards.aif.render_numpy import NumPyRenderer
from gnn_cards.dashboard import model_inspection
from gnn_cards.dashboard.model_inspection import (
    ModelInspectionError,
    UnknownModelError,
    UnknownTensorError,
    inspect_model,
    inspect_tensor,
    list_models,
)
from gnn_cards.games import available_games
from gnn_cards.gnn import model_from_spec, read_gnn

ROOT = Path(__file__).resolve().parents[2]
PLAY_IDS = tuple(f"{game}-play" for game in available_games() if game != "war")
MODEL_IDS = (*PLAY_IDS,
    "kuhn_aif_p1",
    "blackjack_aif_p1",
    "leduc_aif_p1",
    "baccarat_aif_p1",
)


def test_catalog_covers_the_committed_documents_and_records_their_exact_bytes() -> None:
    files = {
        path.relative_to(ROOT).as_posix()
        for parent in (ROOT / "specs", ROOT / "src" / "gnn_cards" / "gnn" / "templates")
        for path in parent.glob("*.gnn.md")
    }
    catalog = list_models()
    assert {item["id"] for item in catalog} == set(MODEL_IDS)
    assert {item["id"] for item in catalog if item["profile"] == "play"} == set(PLAY_IDS)
    assert {item["document"]["path"] for item in catalog} == files
    pin = json.loads((ROOT / "specs" / "gnn-pin.json").read_text(encoding="utf-8"))
    for item in catalog:
        path = ROOT / item["document"]["path"]
        assert item["document"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert set(item["document"]) == {"path", "sha256", "source"}
        assert item["runtime_parser"]["commit"] == pin["commit"]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_tensor_entries_axes_and_policy_order_match_the_bound_renderer(model_id: str) -> None:
    document = inspect_model(model_id)
    model = model_from_spec(read_gnn(ROOT / document["document"]["path"]))
    renderer = NumPyRenderer(model)
    expected = {
        **{f"A_m{i}": tensor for i, tensor in enumerate(model.A)},
        **{f"B_f{i}": tensor for i, tensor in enumerate(model.B)},
        **{f"C_m{i}": tensor for i, tensor in enumerate(model.C)},
        **{f"D_f{i}": tensor for i, tensor in enumerate(model.D)},
        "E": renderer.policy_prior(),
    }
    assert document["renderer"] == "numpy"
    assert document["policy_table"] == renderer.policies.tolist()
    assert document["policy_control_order"] == list(model.control_names)
    assert document["has_conditioned_prior"] == model.has_conditioned_prior
    assert document["parameter_inventory"] == {
        "trainable_parameters": 0,
        "runtime_trainable_parameters": 0,
        "fixed_tensor_cells": sum(tensor.size for tensor in expected.values()),
    }
    if model_id in PLAY_IDS:
        variants = document["learning_variants"]
        assert set(variants) == {"a", "b", "ab"}
        for counts in variants.values():
            assert 0 < counts["learnable_dof"] <= counts["learnable_tensor_cells"]
            assert counts["runtime_learnable_cells"] == counts["learnable_tensor_cells"]
            assert (counts["fixed_tensor_cells"] + counts["learnable_tensor_cells"]
                    == document["parameter_inventory"]["fixed_tensor_cells"])
        assert variants["ab"]["learnable_dof"] == (
            variants["a"]["learnable_dof"] + variants["b"]["learnable_dof"]
        )
    else:
        assert "learning_variants" not in document
    pin = document["parser_pin"]
    assert pin["validation"] == "not_run"
    assert document["runtime_parser"] == {
        "distribution": "generalized-notation-notation",
        "version": pin["tag"].removeprefix("v"),
        "commit": pin["commit"],
    }
    json.dumps(document, allow_nan=False)
    prediction = document["prior_predictive"]
    assert prediction["basis"] == "base-D"
    priors = renderer.expected_observations(list(model.D))
    for item, expected_prior in zip(prediction["modalities"], priors, strict=True):
        np.testing.assert_array_equal(item["probabilities"], expected_prior)
        nonzero = expected_prior[expected_prior > 0.0]
        assert item["support"] == len(nonzero)
        assert item["entropy_bits"] == pytest.approx(-np.sum(nonzero * np.log2(nonzero)))
    assert {item["id"] for item in document["tensors"]} == set(expected)
    for descriptor in document["tensors"]:
        tensor_id = descriptor["id"]
        tensor = inspect_tensor(model_id, tensor_id)
        actual = tensor.pop("values")
        assert tensor == descriptor
        np.testing.assert_array_equal(actual, expected[tensor_id])
        byte_data = np.asarray(actual, dtype="<f8").tobytes(order="C")
        assert tensor["byte_encoding"] == "C-order little-endian float64"
        assert tensor["sha256"] == hashlib.sha256(byte_data).hexdigest()
        assert tensor["shape"] == list(expected[tensor_id].shape)
        axes = tensor["axes"]
        assert len({axis["id"] for axis in axes}) == len(axes)
        assert [len(axis["labels"]) for axis in axes] == tensor["shape"]
        assert tensor["normalization"]["valid"]
        assert tensor["normalization"]["axis"] == (None if tensor["family"] == "C" else 0)
        json.dumps(tensor, allow_nan=False)


def test_declared_rounded_prior_is_separate_from_the_generated_prior() -> None:
    result = inspect_tensor("kuhn_aif_p1", "D_f0")
    assert result["declared"]["shape"] == [3]
    assert result["declared"]["values"] == [0.3333] * 3
    assert result["values"] == [1.0 / 3.0] * 3
    assert "observation-conditioned" in result["description"]
    preference = inspect_tensor("kuhn_aif_p1", "C_m2")
    assert preference["values"] == [0.0, -2.0, -1.0, 1.0, 2.0]
    assert preference["normalization"]["kind"] == "log-preferences"
    assert preference["normalization"]["max_abs_error"] is None
    implicit = inspect_tensor("kuhn_aif_p1", "B_f0")
    assert implicit["declared"]["shape"] is None
    assert implicit["source"] == "runtime-derived"


def test_semantic_labels_disambiguate_blackjack_hand_axes() -> None:
    result = inspect_tensor("blackjack_aif_p1", "B_f0")
    successor, parent, phase, control = result["axes"]
    assert successor["id"] == "next_s_f0"
    assert parent["id"] == "s_f0"
    assert successor["labels"] == parent["labels"]
    assert "hard 12" in parent["labels"] and "soft 12" in parent["labels"]
    assert phase["name"] == "Round phase"
    assert control["labels"] == ["hit", "stand"]


def test_changed_document_bytes_refuse_even_after_a_successful_inspection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_id = "kuhn_aif_p1"
    original = ROOT / "specs" / "kuhn_aif_p1.gnn.md"
    snapshot = tmp_path / original.name
    content = original.read_bytes()
    snapshot.write_bytes(content)
    resolve = model_inspection._document_path
    monkeypatch.setattr(
        model_inspection,
        "_document_path",
        lambda document: snapshot if document.is_example else resolve(document),
    )
    assert inspect_tensor(model_id, "D_f0")["normalization"]["valid"]
    snapshot.write_bytes(content + b"\n")
    with pytest.raises(ModelInspectionError, match="byte lock"):
        list_models()
    with pytest.raises(ModelInspectionError, match="byte lock"):
        inspect_model(model_id)
    with pytest.raises(ModelInspectionError, match="byte lock"):
        inspect_tensor(model_id, "D_f0")


def test_unknown_games_and_tensor_ids_do_not_produce_data() -> None:
    for model_id in ("holdem", "draw5", "../specs/kuhn_aif_p1", "missing"):
        with pytest.raises(UnknownModelError):
            inspect_model(model_id)
    with pytest.raises(UnknownTensorError):
        inspect_tensor("kuhn_aif_p1", "A_m9")
