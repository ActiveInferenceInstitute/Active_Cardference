"""GNN document binding: declared structure in, derived model out.

Handoff §9 and §17. Active inference agents are declared in GNN documents; this
module reads the declaration (factor, modality and control variables plus the
``CardGameBinding`` section), hands the declared dimensions to
:func:`gnn_cards.aif.derive_ab.derive_model`, and checks that the tensors the
derivation produced match what the document declares. A mismatch is a
conformance failure, not a warning.

The document is the source of truth for *structure* (names and dimensions); the
game module is the source of truth for *numbers*.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gnn_cards.spec import GNNSpec, Variable, parse_gnn, parse_time, read_gnn

if TYPE_CHECKING:  # the derivation layer imports this module, so keep it lazy
    from gnn_cards.aif.derive_ab import ModelDims
    from gnn_cards.aif.model import DerivedModel

TEMPLATE_DIR = Path(__file__).parent / "templates"

_FACTOR_RE = re.compile(r"^s_f(\d+)$")
_MODALITY_RE = re.compile(r"^o_m(\d+)$")
_CONTROL_RE = re.compile(r"^u_c(\d+)$")
_LIKELIHOOD_RE = re.compile(r"^A_m(\d+)$")
_TRANSITION_RE = re.compile(r"^B_f(\d+)$")
_PRIOR_RE = re.compile(r"^D_f(\d+)$")
_PREFERENCE_RE = re.compile(r"^C_m(\d+)$")

REQUIRED_BINDINGS = (
    "cards:game",
    "cards:deck",
    "cards:focal_seat",
    "cards:A_source",
    "cards:B_source",
    "cards:C_source",
)


class BindingError(ValueError):
    """Raised when a GNN document cannot be bound to a derived model."""


@dataclass(frozen=True, slots=True)
class CardGameBinding:
    """The ``CardGameBinding`` section of a GNN agent document.

    The keys are the handoff §9.1 extension of GNN for card games: which game the
    agent plays, which deck it is declared against, which seat it occupies, and
    where its ``A``, ``B`` and ``C`` come from.
    """

    game: str
    deck: str
    focal_seat: int
    a_source: str
    b_source: str
    c_source: str
    document: Path | None = None
    model_name: str | None = None
    extra: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_spec(cls, spec: GNNSpec) -> CardGameBinding:
        missing = [key for key in REQUIRED_BINDINGS if key not in spec.bindings]
        if missing:
            raise BindingError(
                f"{spec.path}: CardGameBinding is missing {missing}; required keys are "
                f"{list(REQUIRED_BINDINGS)}"
            )
        seat_token = spec.binding("cards:focal_seat").strip()
        try:
            seat = int(seat_token)
        except ValueError as exc:
            raise BindingError(f"cards:focal_seat must be an integer, got {seat_token!r}") from exc
        known = set(REQUIRED_BINDINGS)
        extra = tuple(
            sorted((key, value) for key, value in spec.bindings.items() if key not in known)
        )
        return cls(
            game=spec.binding("cards:game").strip(),
            deck=spec.binding("cards:deck").strip(),
            focal_seat=seat,
            a_source=spec.binding("cards:A_source").strip(),
            b_source=spec.binding("cards:B_source").strip(),
            c_source=spec.binding("cards:C_source").strip(),
            document=spec.path,
            model_name=spec.model_name,
            extra=extra,
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "game": self.game,
            "deck": self.deck,
            "focal_seat": self.focal_seat,
            "a_source": self.a_source,
            "b_source": self.b_source,
            "c_source": self.c_source,
            "document": str(self.document) if self.document else None,
            "model_name": self.model_name,
            "extra": dict(self.extra),
        }


def _indexed(variables: dict[str, Variable], pattern: re.Pattern[str]) -> dict[int, Variable]:
    found: dict[int, Variable] = {}
    for name, variable in variables.items():
        match = pattern.match(name)
        if match is None:
            continue
        index = int(match.group(1))
        if index in found:
            raise BindingError(f"duplicate declaration index {index} for {name}")
        found[index] = variable
    return found


def _leading_dimension(variable: Variable) -> int:
    dimension = variable.dimensions[0]
    if not isinstance(dimension, int):
        raise BindingError(f"{variable.name}: leading dimension {dimension!r} is not an integer")
    return dimension


def _contiguous(variables: dict[int, Variable], kind: str, *, allow_gaps: bool) -> list[int]:
    if not variables:
        raise BindingError(f"the document declares no {kind} variables")
    indices = sorted(variables)
    if not allow_gaps and indices != list(range(len(indices))):
        raise BindingError(f"{kind} indices are not contiguous from zero: {indices}")
    return indices


def structure_from_spec(spec: GNNSpec) -> ModelDims:
    """Extract the declared factor/modality/control structure from a document.

    A hidden-state factor that the agent cannot control may omit its ``u_c*``
    declaration; the missing control factor is synthesised with dimension one,
    matching the convention that an uncontrollable factor has a single action.
    """

    from gnn_cards.aif.derive_ab import ModelDims

    variables = dict(spec.variables)
    factors = _indexed(variables, _FACTOR_RE)
    modalities = _indexed(variables, _MODALITY_RE)
    controls = _indexed(variables, _CONTROL_RE)
    factor_indices = _contiguous(factors, "hidden-state factor (s_f*)", allow_gaps=False)
    modality_indices = _contiguous(modalities, "observation modality (o_m*)", allow_gaps=False)
    control_indices = sorted(controls)
    unknown = [index for index in control_indices if index not in factor_indices]
    if unknown:
        raise BindingError(f"u_c* indices {unknown} have no matching s_f* factor")
    control_dims: list[int] = []
    for index in factor_indices:
        if index in controls:
            control_dims.append(_leading_dimension(controls[index]))
        else:
            control_dims.append(1)
    return ModelDims(
        factor_names=tuple(f"s_f{index}" for index in factor_indices),
        factor_dims=tuple(_leading_dimension(factors[index]) for index in factor_indices),
        modality_names=tuple(f"o_m{index}" for index in modality_indices),
        modality_dims=tuple(_leading_dimension(modalities[index]) for index in modality_indices),
        control_names=tuple(f"u_c{index}" for index in factor_indices),
        control_dims=tuple(control_dims),
    )


def connection_failures(spec: GNNSpec, model: DerivedModel) -> list[str]:
    """Declared connections the derived model does not have.

    A document may under-declare connections (the committed Kuhn specification
    lists only the ``A_m*``/``B_f*`` edges it wants to highlight), but a declared
    edge the derivation contradicts is a real disagreement.
    """

    failures: list[str] = []
    for connection in spec.connections:
        source, target = connection.source, connection.target
        if connection.kind == "<":
            source, target = target, source
        likelihood = _LIKELIHOOD_RE.match(target)
        if likelihood is not None:
            modality = int(likelihood.group(1))
            factor_match = _FACTOR_RE.match(source)
            if factor_match is None or modality >= model.n_modalities:
                continue
            factor = int(factor_match.group(1))
            if factor not in model.a_dependencies[modality]:
                failures.append(
                    f"declared {source}-{target} but A_m{modality} "
                    f"depends on factors {model.a_dependencies[modality]}"
                )
        transition = _TRANSITION_RE.match(target)
        if transition is not None:
            factor = int(transition.group(1))
            parent_match = _FACTOR_RE.match(source)
            if parent_match is None or factor >= model.n_factors:
                continue
            parent = int(parent_match.group(1))
            if parent not in model.b_dependencies[factor]:
                failures.append(
                    f"declared {source}-{target} but B_f{factor} "
                    f"depends on factors {model.b_dependencies[factor]}"
                )
    return failures


def conformance_failures(spec: GNNSpec, model: DerivedModel) -> list[str]:
    """Every way the document's declared tensors disagree with the derived ones."""

    failures: list[str] = []
    structure = structure_from_spec(spec)
    if structure.factor_dims != model.factor_dims:
        failures.append(
            f"declared factor dims {structure.factor_dims} != derived {model.factor_dims}"
        )
        failures.extend(
            f"s_f{index} declared {declared} != derived {derived}"
            for index, (declared, derived) in enumerate(
                zip(structure.factor_dims, model.factor_dims, strict=False)
            )
            if declared != derived
        )
    if structure.modality_dims != model.modality_dims:
        failures.append(
            f"declared modality dims {structure.modality_dims} != derived {model.modality_dims}"
        )
        failures.extend(
            f"o_m{index} declared {declared} != derived {derived}"
            for index, (declared, derived) in enumerate(
                zip(structure.modality_dims, model.modality_dims, strict=False)
            )
            if declared != derived
        )
    if structure.control_dims != model.control_dims:
        failures.append(
            f"declared control dims {structure.control_dims} != derived {model.control_dims}"
        )

    for index, variable in sorted(_indexed(dict(spec.variables), _LIKELIHOOD_RE).items()):
        if index >= model.n_modalities:
            failures.append(
                f"A_m{index} is declared but the model has {model.n_modalities} modalities"
            )
            continue
        expected = (
            model.modality_dims[index],
            *tuple(model.factor_dims[factor] for factor in model.a_dependencies[index]),
        )
        declared = tuple(variable.dimensions)
        if declared != expected:
            failures.append(f"A_m{index} declared {declared} != derived {expected}")

    for index, variable in sorted(_indexed(dict(spec.variables), _TRANSITION_RE).items()):
        if index >= model.n_factors:
            failures.append(f"B_f{index} is declared but the model has {model.n_factors} factors")
            continue
        declared = tuple(variable.dimensions)
        derived = tuple(int(size) for size in model.B[index].shape)
        if declared != derived:
            failures.append(f"B_f{index} declared {declared} != derived {derived}")

    for index, variable in sorted(_indexed(dict(spec.variables), _PRIOR_RE).items()):
        if index >= model.n_factors:
            failures.append(f"D_f{index} is declared but the model has {model.n_factors} factors")
            continue
        declared = tuple(variable.dimensions)
        derived = (model.factor_dims[index],)
        if declared != derived:
            failures.append(f"D_f{index} declared {declared} != derived {derived}")

    for index, variable in sorted(_indexed(dict(spec.variables), _PREFERENCE_RE).items()):
        if index >= model.n_modalities:
            failures.append(
                f"C_m{index} is declared but the model has {model.n_modalities} modalities"
            )
            continue
        declared = tuple(variable.dimensions)
        derived = (model.modality_dims[index],)
        if declared != derived:
            failures.append(f"C_m{index} declared {declared} != derived {derived}")

    failures.extend(connection_failures(spec, model))
    return failures


_SOURCE_ARG_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^,()]+)")


def _drop_nested_calls(value: str) -> str:
    """Remove arguments that belong to a nested call, keeping the outer ones.

    Parentheses become separators so a call name can never merge with its first
    argument (``derived(shoe=infinite)`` must not read as ``derivedshoe``).
    """

    kept: list[str] = []
    depth = 0
    for character in value:
        if character == "(":
            depth += 1
            if depth == 1:
                kept.append(",")
        elif character == ")":
            depth = max(depth - 1, 0)
        elif depth <= 1:
            kept.append(character)
    return "".join(kept)


def source_arguments(value: str) -> dict[str, str]:
    """Parse the ``key=value`` arguments of a binding source expression.

    ``derived(opponent=learned_dirichlet(alpha=1.0))`` yields
    ``{"opponent": "learned_dirichlet"}``; ``payoff_to_logpref(beta=2.5)`` yields
    ``{"beta": "2.5"}``. Nested calls keep only their outermost argument token,
    which is what the abstraction needs.
    """

    arguments: dict[str, str] = {}
    for key, raw in _SOURCE_ARG_RE.findall(_drop_nested_calls(value)):
        arguments[key] = raw.strip()
    return arguments


def declared_horizon(spec: GNNSpec) -> int | None:
    """Read a positive integer planning horizon from the parsed Time section."""

    time = spec.time
    if time is None and "Time" in spec.sections:
        # Preserve callers constructing GNNSpec directly with its original fields.
        time = parse_time(spec.sections["Time"])
    if time is None or time.horizon is None:
        return None
    horizon = time.horizon
    if type(horizon) is not int or horizon < 1:
        raise BindingError(f"{spec.path}: ModelTimeHorizon must be a positive integer")
    return horizon


def declared_beta(spec: GNNSpec) -> float | None:
    """``beta`` from ``cards:C_source`` when the document declares it."""

    raw = spec.bindings.get("cards:C_source")
    if raw is None:
        return None
    token = source_arguments(raw).get("beta")
    if token is None:
        return None
    try:
        return float(token)
    except ValueError:
        return None


def model_from_spec(
    spec: GNNSpec,
    *,
    abstraction: dict[str, Any] | None = None,
    opponent_policy: Any = None,
) -> DerivedModel:
    """Derive the model a document declares, checking conformance in both directions.

    Declared defaults come from the document: ``cards:C_source`` supplies
    ``beta`` and ``ModelTimeHorizon`` supplies ``policy_len``. Anything in
    ``abstraction`` overrides them.
    """

    from gnn_cards.aif.decision_models import PROFILE_VERSION, decision_model_from_spec
    from gnn_cards.aif.derive_ab import derive_model

    binding = CardGameBinding.from_spec(spec)
    structure = structure_from_spec(spec)
    parameters: dict[str, Any] = {}
    beta = declared_beta(spec)
    if beta is not None:
        parameters["beta"] = beta
    horizon = declared_horizon(spec)
    if horizon is not None:
        parameters["policy_len"] = horizon
    if abstraction:
        parameters.update(abstraction)
    try:
        profile = dict(binding.extra).get("cards:profile")
        if profile is None:
            model = derive_model(
                binding.game,
                binding.focal_seat,
                parameters,
                opponent_policy=opponent_policy,
                dims=structure,
            )
        elif profile == PROFILE_VERSION:
            if abstraction or opponent_policy is not None:
                raise ValueError("play profiles use the document's complete parameterization")
            model = decision_model_from_spec(spec, policy_len=parameters.get("policy_len", 1))
        else:
            raise ValueError(f"unknown play profile {profile!r}")
    except BindingError:
        raise
    except (ValueError, TypeError, KeyError) as exc:
        # A document whose declared structure contradicts the game's model, or
        # whose abstraction is not derivable, is a binding failure.
        raise BindingError(f"{spec.path}: derived model does not conform: {exc}") from exc
    failures = conformance_failures(spec, model)
    if failures:
        raise BindingError(f"{spec.path}: derived model does not conform: " + "; ".join(failures))
    return model


def binding_receipt(spec: GNNSpec, model: DerivedModel) -> dict[str, Any]:
    """Machine-readable record of what a document bound to."""

    return {
        "document": str(spec.path),
        "document_sha256": spec.sha256,
        "document_commit": spec.commit,
        **({"runtime_parser": spec.runtime_parser.to_json()} if spec.runtime_parser else {}),
        "model_name": spec.model_name,
        "gnn_section": spec.sections.get("GNNSection", "").strip(),
        "binding": CardGameBinding.from_spec(spec).to_json(),
        "structure": {
            "factors": list(zip(model.factor_names, model.factor_dims, strict=True)),
            "modalities": list(zip(model.modality_names, model.modality_dims, strict=True)),
            "controls": list(zip(model.control_names, model.control_dims, strict=True)),
            "a_dependencies": [list(item) for item in model.a_dependencies],
            "b_dependencies": [list(item) for item in model.b_dependencies],
        },
        "derived": model.summarize(),
        "conformance_failures": conformance_failures(spec, model),
    }


def load_document(path: str | Path, *, pin: str | None = None) -> GNNSpec:
    """Read a GNN document, optionally from a pinned git commit.

    ``pin`` is a 40-hex commit in the document's repository. Reading from a pin
    uses ``git show`` so a live working tree cannot change what was validated.
    """

    document = Path(path)
    if pin is None:
        return read_gnn(document)
    if not re.fullmatch(r"[0-9a-f]{40}", pin):
        raise BindingError(f"pin must be a 40-hex commit, got {pin!r}")
    repository = subprocess.run(
        ["git", "-C", str(document.parent), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    if repository.returncode != 0:
        raise BindingError(f"{document} is not inside a git repository")
    root = Path(repository.stdout.strip()).resolve()
    relative_path = document.parent.resolve().relative_to(root) / document.name
    object_name = f"{pin}:{relative_path.as_posix()}"
    shown = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(root), "show", object_name],
        capture_output=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    if shown.returncode != 0:
        raise BindingError(f"the pin {pin} does not contain {relative_path.as_posix()}")
    return parse_gnn(shown.stdout, path=document, commit=pin)
