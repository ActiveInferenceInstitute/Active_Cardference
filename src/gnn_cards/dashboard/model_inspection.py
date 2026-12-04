"""Read-only inspection of the committed models and their NumPy tensors."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from math import log
from pathlib import Path
from typing import Any, Final

import numpy as np

from gnn_cards.aif.derive_ab import (
    BLACKJACK_ACTION_NAMES,
    BLACKJACK_HARD_TOTALS,
    BLACKJACK_SOFT_TOTALS,
    KUHN_ACTION_NAMES,
)
from gnn_cards.aif.learning import parameter_inventory
from gnn_cards.aif.model import PROBABILITY_ATOL, DerivedModel, FloatArray
from gnn_cards.aif.render_numpy import NumPyRenderer, stable_entropy
from gnn_cards.gnn import (
    PLAY_TEMPLATES,
    TEMPLATE_DIR,
    CardGameBinding,
    declared_beta,
    model_from_spec,
    play_document_hashes,
)
from gnn_cards.spec import GNNSpec, parse_gnn

_SOURCE_ROOT = Path(__file__).resolve().parents[3]
_MAX_DOCUMENT_BYTES: Final = 64 * 1024


class UnknownModelError(KeyError):
    """The requested ID does not name a shipped GNN document."""


class UnknownTensorError(KeyError):
    """The requested tensor is absent from the selected model."""


class ModelInspectionError(RuntimeError):
    """A shipped document could not be verified, bound, or rendered."""


@dataclass(frozen=True, slots=True)
class _Document:
    path: str
    sha256: str
    is_example: bool = False
    is_play: bool = False


# This allowlist locks the inspected bytes to the reviewed committed documents
# in both source archives and wheels. Updating a shipped document intentionally
# requires updating its digest here and running pinned-parser conformance.
_DOCUMENTS: Final = {
    "kuhn_aif_p1": _Document(
        "specs/kuhn_aif_p1.gnn.md",
        "4a820869d3a51977b0efc6725a2ccc68ac0e57b26eecd64f1b22826bf9b0bd62",
        is_example=True,
    ),
    "blackjack_aif_p1": _Document(
        "src/gnn_cards/gnn/templates/blackjack_aif_p1.gnn.md",
        "d657cf38c2ce67d501b112b78bb3e5fe19f7a83f3329909771e2fa97bd17a107",
    ),
    "leduc_aif_p1": _Document(
        "src/gnn_cards/gnn/templates/leduc_aif_p1.gnn.md",
        "1aa020ed698da00cc08154cfeb6078c8626ed2704b681f02cbe1c4dc7b306489",
    ),
    "baccarat_aif_p1": _Document(
        "src/gnn_cards/gnn/templates/baccarat_aif_p1.gnn.md",
        "30050f48c055171bab164c46e2c1d6b6d9ad5d56eb439815ad128f3468aab501",
    ),
}

_FAMILIES: Final = {
    "A": ("Likelihood", "Observation probabilities given the listed state factors."),
    "B": ("Transition", "Successor-state probabilities given the listed parents and control."),
    "C": ("Log preferences", "Utility weights on observations in log-preference units."),
    "D": ("Initial prior", "Base state probabilities before any observation conditioning."),
    "E": ("Policy prior", "Prior weights over the renderer's ordered policies."),
}
_TENSOR_ATOL: Final = 1e-6


def _example_path(name: str) -> Path:
    packaged = TEMPLATE_DIR.parent / "examples" / name
    return packaged if packaged.is_file() else _SOURCE_ROOT / "specs" / name


def _document_path(document: _Document) -> Path:
    filename = Path(document.path).name
    return _example_path(filename) if document.is_example else TEMPLATE_DIR / filename


@lru_cache(maxsize=1)
def _documents() -> dict[str, _Document]:
    hashes = play_document_hashes()
    if set(hashes) != PLAY_TEMPLATES.keys():
        raise ModelInspectionError("The play document manifest does not match its registry.")
    play = {
        f"{game}-play": _Document(
            f"src/gnn_cards/gnn/templates/{path.name}", hashes[game], is_play=True
        )
        for game, path in PLAY_TEMPLATES.items()
    }
    return play | _DOCUMENTS


def _document(model_id: str) -> _Document:
    try:
        return _documents()[model_id]
    except KeyError as exc:
        raise UnknownModelError(model_id) from exc


def _read_document(model_id: str) -> bytes:
    document = _document(model_id)
    try:
        with _document_path(document).open("rb") as handle:
            content = handle.read(_MAX_DOCUMENT_BYTES + 1)
    except OSError as exc:
        raise ModelInspectionError(f"Shipped GNN document is unavailable: {document.path}") from exc
    if len(content) > _MAX_DOCUMENT_BYTES or hashlib.sha256(content).hexdigest() != document.sha256:
        raise ModelInspectionError(f"Shipped GNN document failed its byte lock: {document.path}")
    return content


@lru_cache(maxsize=24)
def _spec(model_id: str, content: bytes) -> GNNSpec:
    return parse_gnn(content, path=Path(_document(model_id).path))


def _summary(model_id: str, spec: GNNSpec) -> dict[str, Any]:
    binding = CardGameBinding.from_spec(spec)
    play = _document(model_id).is_play
    return {
        "id": model_id,
        "title": spec.model_name or model_id,
        "game": binding.game,
        "deck": binding.deck,
        "focal_seat": None if play else binding.focal_seat,
        "profile": "play" if play else "research",
        "runtime_parser": spec.runtime_parser.to_json() if spec.runtime_parser else None,
        "document": {
            "path": str(spec.path),
            "sha256": spec.sha256,
            "source": "digest-verified shipped document",
        },
    }


def list_models() -> list[dict[str, Any]]:
    """Enumerate only shipped GNN documents, after verifying their exact bytes."""
    return [_summary(name, _spec(name, _read_document(name))) for name in _documents()]


@dataclass(frozen=True, slots=True)
class _Axis:
    id: str
    name: str
    role: str
    labels: tuple[str, ...]

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "size": len(self.labels),
            "labels": list(self.labels),
        }


def _axis_label_data(
    model: DerivedModel,
) -> tuple[dict[str, tuple[str, Any]], dict[str, tuple[str, Any]], dict[str, tuple[str, Any]]]:
    """Use the derivation's index order and name each axis for display."""
    meta = model.metadata
    if "axis_labels" in meta:
        data = meta["axis_labels"]
        return dict(data["factors"]), dict(data["modalities"]), dict(data["controls"])
    if meta["game"] == "kuhn":
        return (
            {
                "s_f0": ("Own rank", meta["card_labels"]),
                "s_f1": ("Opponent rank", meta["card_labels"]),
                "s_f2": ("Public betting node", meta["node_names"]),
            },
            {
                "o_m0": ("Observed own rank", meta["card_labels"]),
                "o_m1": ("Opponent action observation", meta["action_observations"]),
                "o_m2": ("Outcome observation", ("ongoing", *(
                    f"{value:+g}" for value in meta["outcome_values"][1:]
                ))),
            },
            {"u_c2": ("Betting control", KUHN_ACTION_NAMES)},
        )
    if meta["game"] == "blackjack":
        hand = (
            *(f"hard {value}" for value in BLACKJACK_HARD_TOTALS),
            *(f"soft {value}" for value in BLACKJACK_SOFT_TOTALS),
            *meta["hand_labels"][-2:],
        )
        upcard = tuple("A" if value == 11 else str(value) for value in meta["upcard_labels"])
        return (
            {
                "s_f0": ("Player hand", hand),
                "s_f1": ("Dealer upcard", upcard),
                "s_f2": ("Dealer state", meta["dealer_labels"]),
                "s_f3": ("Round phase", meta["phase_labels"]),
            },
            {
                "o_m0": ("Observed player hand", hand),
                "o_m1": ("Observed dealer upcard", upcard),
                "o_m2": ("Outcome observation", meta["outcome_labels"]),
            },
            {
                "u_c0": ("Hand control", BLACKJACK_ACTION_NAMES),
                "u_c2": ("Dealer control", ("not played", "play out")),
                "u_c3": ("Phase control", ("keep playing", "settle")),
            },
        )
    if meta["game"] == "leduc":
        return (
            {
                "s_f0": ("Own rank", meta["ranks"]),
                "s_f1": ("Opponent rank", meta["ranks"]),
                "s_f2": ("Board rank", meta["board_observations"]),
                "s_f3": ("Public betting state", meta["node_names"]),
            },
            {
                "o_m0": ("Observed own rank", meta["ranks"]),
                "o_m1": ("Opponent action observation", meta["action_observations"]),
                "o_m2": ("Observed board", meta["board_observations"]),
                "o_m3": ("Outcome observation", meta["outcome_labels"]),
            },
            {"u_c3": ("Betting control", meta["action_names"])},
        )
    if meta["game"] == "baccarat":
        return (
            {
                "s_f0": ("Coup outcome", meta["outcome_labels"]),
                "s_f1": ("Wager", meta["bet_labels"]),
                "s_f2": ("Coup phase", meta["phase_labels"]),
            },
            {"o_m0": ("Wager settlement", meta["settlement_labels"])},
            {"u_c1": ("Wager control", meta["bet_labels"])},
        )
    raise ModelInspectionError(f"Shipped model lacks axis label data: {model.name}")


def _axes(
    names: tuple[str, ...],
    sizes: tuple[int, ...],
    role: str,
    labels_by_id: dict[str, tuple[str, Any]],
) -> tuple[_Axis, ...]:
    result = []
    for name, size in zip(names, sizes, strict=True):
        label, values = labels_by_id.get(name, (name, ("no control",)))
        labels = tuple(str(value) for value in values)
        if len(labels) != size:
            raise ModelInspectionError(f"Axis label count does not match the model: {name}")
        result.append(_Axis(name, label, role, labels))
    return tuple(result)


def _policy_axis(renderer: NumPyRenderer, controls: tuple[_Axis, ...]) -> _Axis:
    active = [(index, axis) for index, axis in enumerate(controls) if len(axis.labels) > 1]
    labels = []
    for policy in renderer.policies:
        steps = [
            ", ".join(f"{axis.id}={axis.labels[int(step[index])]}" for index, axis in active)
            for step in policy
        ]
        labels.append(" / ".join(steps))
    return _Axis("policy", "Policy", "policy", tuple(labels))


def _normalization(family: str, values: FloatArray) -> dict[str, Any]:
    finite = bool(np.isfinite(values).all())
    low = float(values.min())
    high = float(values.max())
    if family == "C":
        return {
            "kind": "log-preferences",
            "axis": None,
            "checked_slices": 0,
            "max_abs_error": None,
            "minimum": low,
            "maximum": high,
            "finite": finite,
            "valid": finite,
        }
    totals = values.sum(axis=0)
    error = float(np.max(np.abs(totals - 1.0)))
    # Match the derivation validator's tolerance, including np.allclose's
    # relative tolerance for transition/likelihood columns.
    normalized = (
        bool(np.allclose(totals, 1.0, atol=_TENSOR_ATOL))
        if family in {"A", "B"}
        else error <= _TENSOR_ATOL
    )
    return {
        "kind": "probability",
        "axis": 0,
        "checked_slices": int(totals.size),
        "max_abs_error": error,
        "minimum": low,
        "maximum": high,
        "finite": finite,
        "valid": finite and normalized and low >= -PROBABILITY_ATOL,
    }


@dataclass(frozen=True, slots=True)
class _Tensor:
    id: str
    family: str
    axes: tuple[_Axis, ...]
    values: FloatArray

    def describe(self, spec: GNNSpec, model: DerivedModel) -> dict[str, Any]:
        family_label, description = _FAMILIES[self.family]
        if self.family == "D" and model.has_conditioned_prior:
            description += " The renderer applies an observation-conditioned initial prior."
        declared = spec.variables.get(self.id)
        raw_values = spec.parameters.get(self.id)
        return {
            "id": self.id,
            "family": self.family,
            "label": f"{family_label}: {self.axes[0].name}",
            "description": description,
            "shape": list(self.values.shape),
            "axes": [axis.describe() for axis in self.axes],
            "source": "runtime-derived",
            "sha256": hashlib.sha256(
                self.values.astype("<f8", copy=False).tobytes(order="C")
            ).hexdigest(),
            "byte_encoding": "C-order little-endian float64",
            "declared": {
                "shape": list(declared.dimensions) if declared else None,
                "values": list(raw_values) if raw_values is not None else None,
                "source": spec.bindings.get(f"cards:{self.family}_source"),
            },
            "normalization": _normalization(self.family, self.values),
        }


@dataclass(frozen=True, slots=True)
class _Inspection:
    spec: GNNSpec
    renderer: NumPyRenderer
    factors: tuple[_Axis, ...]
    modalities: tuple[_Axis, ...]
    controls: tuple[_Axis, ...]
    tensors: tuple[_Tensor, ...]


def _model_tensors(
    renderer: NumPyRenderer,
    factors: tuple[_Axis, ...],
    modalities: tuple[_Axis, ...],
    controls: tuple[_Axis, ...],
) -> tuple[_Tensor, ...]:
    model = renderer.model
    tensors: list[_Tensor] = []
    for index, modality in enumerate(modalities):
        parents = tuple(factors[parent] for parent in model.a_dependencies[index])
        tensors.append(_Tensor(f"A_m{index}", "A", (modality, *parents), model.A[index]))
    for index, factor in enumerate(factors):
        successor = replace(
            factor, id=f"next_{factor.id}", name=f"Next {factor.name.lower()}", role="next_state"
        )
        parents = tuple(factors[parent] for parent in model.b_dependencies[index])
        tensors.append(
            _Tensor(f"B_f{index}", "B", (successor, *parents, controls[index]), model.B[index])
        )
    tensors.extend(
        _Tensor(f"C_m{index}", "C", (axis,), model.C[index])
        for index, axis in enumerate(modalities)
    )
    tensors.extend(
        _Tensor(f"D_f{index}", "D", (axis,), model.D[index])
        for index, axis in enumerate(factors)
    )
    tensors.append(_Tensor("E", "E", (_policy_axis(renderer, controls),), renderer.policy_prior()))
    return tuple(tensors)


@lru_cache(maxsize=24)
def _inspect(model_id: str, content: bytes) -> _Inspection:
    spec = _spec(model_id, content)
    renderer = NumPyRenderer(_bound_model(spec))
    model = renderer.model
    state_labels, observation_labels, action_labels = _axis_label_data(model)
    factors = _axes(model.factor_names, model.factor_dims, "state", state_labels)
    modalities = _axes(model.modality_names, model.modality_dims, "observation", observation_labels)
    controls = _axes(model.control_names, model.control_dims, "control", action_labels)
    tensors = _model_tensors(renderer, factors, modalities, controls)
    return _Inspection(spec, renderer, factors, modalities, controls, tensors)


def _bound_model(spec: GNNSpec) -> DerivedModel:
    try:
        return model_from_spec(spec).readonly()
    except ValueError as exc:
        raise ModelInspectionError(f"Shipped GNN document could not bind: {spec.path}") from exc


def load_inspected_model(model_id: str) -> DerivedModel:
    """Bind a fresh model from the same byte-locked declaration as the inspector."""
    return _bound_model(_spec(model_id, _read_document(model_id)))


def _parser_pin() -> dict[str, Any]:
    """Return the shipped pin record for display.

    The pin's shape and revision belong to the estate's one reader,
    ``python -m gnn.importers check``, which the gate's ``gnn`` arm runs against
    this repository. The dashboard shows the committed bytes and adds no second
    reader of its own.
    """
    try:
        payload: dict[str, Any] = json.loads(
            _example_path("gnn-pin.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ModelInspectionError("The upstream GNN parser pin is unavailable.") from exc
    if not isinstance(payload, dict):
        raise ModelInspectionError("The upstream GNN parser pin is unavailable.")
    return {**payload, "validation": "not_run"}


def _prior_predictive(inspected: _Inspection) -> dict[str, Any]:
    renderer = inspected.renderer
    marginals = renderer.expected_observations(list(renderer.model.D))
    return {
        "basis": "base-D",
        "description": "Predicted observations from the base priors before conditioning.",
        "modalities": [
            {
                "id": axis.id,
                "name": axis.name,
                "labels": list(axis.labels),
                "probabilities": probabilities.tolist(),
                "support": int(np.count_nonzero(probabilities > 0.0)),
                "entropy_bits": stable_entropy(probabilities) / log(2.0),
            }
            for axis, probabilities in zip(inspected.modalities, marginals, strict=True)
        ],
    }


def inspect_model(model_id: str) -> dict[str, Any]:
    """Describe the bound model and tensors without embedding their values."""
    inspected = _inspect(model_id, _read_document(model_id))
    spec = inspected.spec
    renderer = inspected.renderer
    model = renderer.model
    return {
        **_summary(model_id, spec),
        "renderer": "numpy",
        "renderer_settings": renderer.receipt(),
        "policy_len": model.policy_len,
        "policy_control_order": list(model.control_names),
        "policy_table": renderer.policies.tolist(),
        "has_conditioned_prior": model.has_conditioned_prior,
        "prior_predictive": _prior_predictive(inspected),
        "parameter_inventory": {
            "trainable_parameters": 0,
            "runtime_trainable_parameters": 0,
            "fixed_tensor_cells": sum(int(tensor.values.size) for tensor in inspected.tensors),
        },
        **({"learning_variants": {
            mode: parameter_inventory(model, mode, adaptive=True)
            for mode in ("a", "b", "ab")
        }} if _document(model_id).is_play else {}),
        "declared_beta": declared_beta(spec),
        "bindings": dict(spec.bindings),
        "metadata": deepcopy(dict(model.metadata)),
        "annotation": spec.sections.get("ModelAnnotation", "").strip(),
        "parser_pin": _parser_pin(),
        "factors": [axis.describe() for axis in inspected.factors],
        "modalities": [axis.describe() for axis in inspected.modalities],
        "controls": [axis.describe() for axis in inspected.controls],
        "tensors": [tensor.describe(spec, model) for tensor in inspected.tensors],
    }


def inspect_tensor(model_id: str, tensor_id: str) -> dict[str, Any]:
    """Return one complete NumPy tensor in its listed axis order."""
    inspected = _inspect(model_id, _read_document(model_id))
    for tensor in inspected.tensors:
        if tensor.id == tensor_id:
            return {
                **tensor.describe(inspected.spec, inspected.renderer.model),
                "values": tensor.values.tolist(),
            }
    raise UnknownTensorError(tensor_id)
