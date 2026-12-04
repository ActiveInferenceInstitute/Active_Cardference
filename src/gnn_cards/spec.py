"""Read GNN documents with the pinned upstream parser and Cardference bindings.

``parse_gnn`` and ``read_gnn`` use the installed upstream parser. The explicit
local readers provide an independent comparison for the conformance gate.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import metadata, resources, util
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gnn.parsers.common import ParseResult
    from gnn.parsers.markdown_parser import MarkdownGNNParser

REQUIRED_SECTIONS: tuple[str, ...] = (
    "GNNSection",
    "GNNVersionAndFlags",
    "ModelName",
    "ModelAnnotation",
    "StateSpaceBlock",
    "Connections",
    "InitialParameterization",
    "Equations",
    "Time",
    "ActInfOntologyAnnotation",
    "Footer",
    "Signature",
)
CARD_SECTION = "CardGameBinding"
_SUPPORTED_TYPES = frozenset({"int", "float", "bool", "str"})
_SECTION_RE = re.compile(r"^##[ \t]+(.+?)[ \t]*$", re.MULTILINE)
_VAR_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\[([^\]]+)\][ \t]*(?:#.*)?$")
_PARAM_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*(\{.*\})[ \t]*(?:#.*)?$"
)
_CONN_RE = re.compile(r"^([A-Za-z0-9_]+)[ \t]*([-><>])[ \t]*([A-Za-z0-9_]+)")
_BIND_RE = re.compile(r"^([^=\s][^=]*?)[ \t]*=[ \t]*(.*?)[ \t]*$")
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME)
_PARAM_NAME_RE = re.compile(rf"^({_NAME})\s*[=:]")
_EDGE_TOKEN_RE = re.compile(r"<->|->|→|>|-|\|")
_REVERSE_EDGE_HEAD_RE = re.compile(rf"^{_NAME}\s*<(?!-)")
_REVERSE_EDGE_RE = re.compile(rf"^({_NAME})\s*<\s*({_NAME})(?:\s*:\s*(.*))?$")
_WEIGHT_RE = re.compile(r"\bweight\s*[:=]", re.IGNORECASE)
_GNN_DISTRIBUTION = "generalized-notation-notation"
_UPSTREAM_TYPES = {
    "binary": "bool", "categorical": "str", "continuous": "float",
    "float": "float", "integer": "int",
}
_SOURCE_TYPES = {
    **_UPSTREAM_TYPES, "bool": "bool", "int": "int", "real": "float", "str": "str",
}
_SCALAR_TYPES = {"int": (int,), "float": (int, float), "bool": (bool,), "str": (str,)}
_UPSTREAM_EDGES = {"directed": ">", "undirected": "-", "conditional": "|", "bidirectional": "<->"}


@dataclass(frozen=True, slots=True)
class Variable:
    """One variable declaration from ``StateSpaceBlock``."""

    name: str
    dimensions: tuple[int | str, ...]
    data_type: str = "float"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("variable name must not be empty")
        if not self.dimensions:
            raise ValueError(f"{self.name}: dimensions must not be empty")
        if self.data_type not in _SUPPORTED_TYPES:
            raise ValueError(f"{self.name}: unsupported data type {self.data_type!r}")


@dataclass(frozen=True, slots=True)
class Connection:
    """One connection in ``Connections`` in its declared orientation."""

    source: str
    target: str
    kind: str


@dataclass(frozen=True, slots=True)
class TimeSpecification:
    """Structured fields of the document's Time section."""

    time_type: str
    discretization: str | None = None
    horizon: int | str | None = None
    step_size: float | None = None


@dataclass(frozen=True, slots=True)
class RuntimeParser:
    """Identity of the installed parser verified before reading a document."""

    distribution: str
    version: str
    commit: str

    def to_json(self) -> dict[str, str]:
        return {"distribution": self.distribution, "version": self.version, "commit": self.commit}


@dataclass(frozen=True, slots=True)
class GNNSpec:
    """A parsed GNN document and its ``cards:`` bindings."""

    path: Path
    sections: Mapping[str, str]
    variables: Mapping[str, Variable]
    parameters: Mapping[str, tuple[Any, ...]]
    connections: tuple[Connection, ...]
    bindings: Mapping[str, str]
    model_name: str | None
    sha256: str | None = None
    commit: str | None = None
    time: TimeSpecification | None = None
    runtime_parser: RuntimeParser | None = None

    @property
    def section_names(self) -> tuple[str, ...]:
        return tuple(self.sections)

    @property
    def missing_required_sections(self) -> tuple[str, ...]:
        return tuple(name for name in REQUIRED_SECTIONS if name not in self.sections)

    def variable(self, name: str) -> Variable:
        try:
            return self.variables[name]
        except KeyError as exc:
            raise KeyError(f"variable {name!r} is not declared") from exc

    def parameter(self, name: str) -> tuple[Any, ...]:
        try:
            return self.parameters[name]
        except KeyError as exc:
            raise KeyError(f"parameter {name!r} is not declared") from exc

    def binding(self, key: str) -> str:
        try:
            return self.bindings[key]
        except KeyError as exc:
            raise KeyError(f"binding {key!r} is not declared") from exc


def _strip_comment(line: str) -> str:
    """Remove an unquoted ``#`` comment from one line."""
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            return line[:index].rstrip()
    return line.rstrip()


def parse_sections(text: str) -> dict[str, str]:
    """Split a GNN document into ``## Section`` blocks."""
    matches = list(_SECTION_RE.finditer(text))
    sections: dict[str, str] = {}
    for position, match in enumerate(matches):
        name = match.group(1).strip()
        if name in sections:
            raise ValueError(f"duplicate GNN section {name!r}")
        start = match.end()
        end = matches[position + 1].start() if position + 1 < len(matches) else len(text)
        sections[name] = text[start:end].strip("\n")
    return sections


def parse_variables(block: str) -> dict[str, Variable]:
    """Parse ``StateSpaceBlock`` declarations into variables."""
    variables: dict[str, Variable] = {}
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        match = _VAR_RE.match(line)
        if not match:
            raise ValueError(f"cannot parse StateSpaceBlock line: {raw!r}")
        name, spec = match.groups()
        if name in variables:
            raise ValueError(f"duplicate StateSpaceBlock variable {name!r}")
        data_type = "float"
        dimensions: list[int | str] = []
        for part in spec.split(","):
            token = part.strip()
            if not token:
                continue
            if token.startswith("type="):
                data_type = token.split("=", 1)[1].strip()
                continue
            try:
                dimensions.append(int(token))
            except ValueError:
                dimensions.append(token)
        variables[name] = Variable(name=name, dimensions=tuple(dimensions), data_type=data_type)
    return variables


def _parse_scalar(token: str) -> float | int | str:
    token = token.strip()
    if not token:
        raise ValueError("empty parameter token")
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token.strip("'\"")


def _split_top_level(group: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in group:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current).strip())
    return parts


def _parse_group(group: str) -> tuple[Any, ...]:
    group = group.strip()
    if group.startswith("(") and group.endswith(")") and len(_split_top_level(group)) == 1:
        group = group[1:-1]
    parsed: list[Any] = []
    for part in _split_top_level(group):
        if not part:
            continue
        if part.startswith("(") or part.startswith("{") or part.startswith("["):
            parsed.append(_parse_group(part))
        else:
            parsed.append(_parse_scalar(part))
    return tuple(parsed)


def _parse_parameter_value(text: str) -> tuple[Any, ...]:
    """Parse ``{(...)}`` or ``{((...),(...))}`` into nested tuples."""
    text = text.strip()
    if not text.startswith("{"):
        raise ValueError(f"parameter value must start with '{{': {text!r}")
    body = text[1:-1].strip() if text.endswith("}") else text[1:].strip()
    return _parse_group(body)


def parse_parameters(block: str) -> dict[str, tuple[Any, ...]]:
    """Parse ``InitialParameterization`` declarations."""
    parameters: dict[str, tuple[Any, ...]] = {}
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        match = _PARAM_RE.match(line)
        if not match:
            raise ValueError(f"cannot parse InitialParameterization line: {raw!r}")
        name, value = match.groups()
        if name in parameters:
            raise ValueError(f"duplicate InitialParameterization parameter {name!r}")
        parameters[name] = _parse_parameter_value(value)
    return parameters


def parse_connections(block: str) -> tuple[Connection, ...]:
    """Parse ``Connections`` lines; ignore prose and blanks."""
    connections: list[Connection] = []
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        match = _CONN_RE.match(line)
        if not match:
            continue
        source, kind, target = match.groups()
        connections.append(Connection(source=source, target=target, kind=kind))
    return tuple(connections)


def parse_bindings(block: str) -> dict[str, str]:
    """Parse ``CardGameBinding`` ``key=value`` lines."""
    bindings: dict[str, str] = {}
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        match = _BIND_RE.match(line)
        if not match:
            raise ValueError(f"cannot parse CardGameBinding line: {raw!r}")
        key, value = match.groups()
        key = key.strip()
        if key in bindings:
            raise ValueError(f"duplicate CardGameBinding key {key!r}")
        bindings[key] = value.strip()
    return bindings


def _source_text(content: bytes) -> str:
    return content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _time_declarations(block: str) -> dict[str, str]:
    declarations: dict[str, str] = {}
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().lower()
        if key in declarations and key == "modeltimehorizon":
            raise ValueError("duplicate Time declaration 'ModelTimeHorizon'")
        declarations[key] = value.strip()
    return declarations


def parse_time(block: str) -> TimeSpecification:
    """Read the local reference's Time declarations."""
    modes = {name.lower(): name for name in (
        "Static", "Dynamic", "TimeVarying", "RegimeSwitched", "Hierarchical",
    )}
    scales = {name.lower(): name for name in ("DiscreteTime", "ContinuousTime")}
    declarations = _time_declarations(block)
    mode = next((modes[key] for key in reversed(declarations) if key in modes), "Static")
    scale = next((scales[key] for key in reversed(declarations) if key in scales), None)
    horizon: int | str | None = declarations.get("modeltimehorizon")
    if isinstance(horizon, str) and re.fullmatch(r"[+-]?[0-9]+", horizon):
        horizon = int(horizon)
    step = declarations.get("stepsize")
    return TimeSpecification(mode, scale, horizon, float(step) if step is not None else None)


def read_gnn_local(path: str | Path) -> GNNSpec:
    """Read a document using the independent, dependency-free parser."""
    resolved = Path(path)
    return parse_gnn_local(resolved.read_bytes(), path=resolved)


def parse_gnn_local(content: bytes, *, path: Path, commit: str | None = None) -> GNNSpec:
    """Parse an immutable byte snapshot with the local reference reader."""
    sections = parse_sections(_source_text(content))
    variables = parse_variables(sections.get("StateSpaceBlock", ""))
    parameters = parse_parameters(sections.get("InitialParameterization", ""))
    connections = parse_connections(sections.get("Connections", ""))
    bindings = parse_bindings(sections.get(CARD_SECTION, ""))
    model_name = sections.get("ModelName", "").strip() or None
    return GNNSpec(
        path=path,
        sections=sections,
        variables=variables,
        parameters=parameters,
        connections=connections,
        bindings=bindings,
        model_name=model_name,
        sha256=hashlib.sha256(content).hexdigest(),
        commit=commit,
        time=parse_time(sections["Time"]) if "Time" in sections else None,
    )


def upstream_payload(result: ParseResult) -> dict[str, Any]:
    """Project the upstream AST into stable, JSON-compatible adapter fields."""
    model = result.model
    time = model.time_specification
    return {
        "model_name": model.model_name,
        "raw_sections": dict(model.raw_sections),
        "variables": [
            {
                "name": node.name,
                "dimensions": node.dimensions,
                "dimension_references": node.constraints.get("dimension_references", []),
                "data_type": node.data_type.value,
            }
            for node in model.variables
        ],
        "parameters": [
            {"name": node.name, "value": node.value, "section": node.section}
            for node in model.parameters
        ],
        "connections": [
            {
                "sources": node.source_variables,
                "targets": node.target_variables,
                "type": node.connection_type.value,
                "weight": node.weight,
                "annotation": node.annotation,
            }
            for node in model.connections
        ],
        "time_specification": {
            "time_type": time.time_type,
            "discretization": time.discretization,
            "horizon": time.horizon,
            "step_size": time.step_size,
        } if time is not None else None,
    }


def _source_variables(block: str) -> dict[str, str]:
    types: dict[str, str] = {}
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        match = _VAR_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"cannot parse StateSpaceBlock line: {raw!r}")
        name, fields = match.groups()
        if name in types:
            raise ValueError(f"duplicate StateSpaceBlock variable {name!r}")
        declared = [part.partition("=")[2].strip().lower() for part in fields.split(",")
                    if part.partition("=")[0].strip() == "type"]
        if len(declared) > 1 or (declared and declared[0] not in _SOURCE_TYPES):
            raise ValueError(f"{name}: unsupported or repeated data type {declared!r}")
        types[name] = _SOURCE_TYPES[declared[0]] if declared else "float"
    return types


def _adapt_variables(block: str, nodes: list[dict[str, Any]]) -> dict[str, Variable]:
    declared = _source_variables(block)
    result: dict[str, Variable] = {}
    for node in nodes:
        name = node["name"]
        if name in result:
            raise ValueError(f"duplicate upstream StateSpaceBlock variable {name!r}")
        dtype = _UPSTREAM_TYPES.get(node["data_type"])
        if dtype is None or dtype != declared.get(name):
            raise ValueError(
                f"{name}: upstream data type {node['data_type']!r} disagrees with source"
            )
        sizes = node["dimensions"]
        references = node["dimension_references"] or [None] * len(sizes)
        dimensions: list[int | str] = []
        for size, ref in zip(sizes, references, strict=True):
            if type(size) is not int or size < 1:
                raise ValueError(f"{name}: invalid dimension {size!r}")
            if ref is not None and (not isinstance(ref, str) or not _NAME_RE.fullmatch(ref)):
                raise ValueError(f"{name}: invalid dimension reference {ref!r}")
            dimensions.append(size if ref is None else ref)
        result[name] = Variable(name, tuple(dimensions), dtype)
    if tuple(result) != tuple(declared):
        raise ValueError("upstream StateSpaceBlock declarations disagree with source")
    return result


def _parameter_shape(value: Any, name: str, dtype: str | None) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        shapes = {_parameter_shape(item, name, dtype) for item in value}
        if len(shapes) != 1:
            raise ValueError(f"{name}: empty or ragged parameter has no rectangular shape")
        return (len(value), *shapes.pop())
    allowed = _SCALAR_TYPES[dtype] if dtype is not None else (int, float, bool, str)
    if type(value) not in allowed:
        raise ValueError(f"{name}: parameter value {value!r} does not match type {dtype!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name}: non-finite parameter value {value!r}")
    return ()


def _as_tuple(value: list[Any] | tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(_as_tuple(item) if isinstance(item, (list, tuple)) else item for item in value)


def _adapt_parameters(
    block: str, nodes: list[dict[str, Any]], variables: Mapping[str, Variable],
) -> dict[str, tuple[Any, ...]]:
    declared: dict[str, None] = {}
    for raw in block.splitlines():
        match = _PARAM_NAME_RE.match(_strip_comment(raw).strip())
        if match is not None:
            name = match[1]
            if name in declared:
                raise ValueError(f"duplicate InitialParameterization parameter {name!r}")
            declared[name] = None
    result: dict[str, tuple[Any, ...]] = {}
    for node in nodes:
        if node["section"] != "InitialParameterization":
            continue
        name, value = node["name"], node["value"]
        if name in result:
            raise ValueError(f"duplicate upstream InitialParameterization parameter {name!r}")
        variable = variables.get(name)
        dtype = variable.data_type if variable is not None else None
        expected = variable.dimensions if variable is not None else None
        shape = _parameter_shape(value, name, dtype)
        # GNN's grouped vector syntax `{(...)}` has an outer singleton in the AST.
        rank = len(expected) if expected is not None else 1
        if rank == 1 and len(shape) == 2 and shape[0] == 1:
            value, shape = value[0], shape[1:]
        if not shape or (expected is not None and (
            len(shape) != len(expected) or any(
                isinstance(dim, int) and actual != dim
                for actual, dim in zip(shape, expected, strict=True)
            )
        )):
            raise ValueError(
                f"{name}: parameter has shape {shape}; expected {expected or 'an array'}"
            )
        result[name] = _as_tuple(value)
    if tuple(result) != tuple(declared):
        raise ValueError("upstream InitialParameterization declarations disagree with source")
    return result


def _adapt_connections(block: str, nodes: list[dict[str, Any]]) -> tuple[Connection, ...]:
    result: list[Connection] = []
    edges = iter(nodes)
    for raw in block.splitlines():
        line = _strip_comment(raw).strip()
        if _REVERSE_EDGE_HEAD_RE.match(line):
            if _WEIGHT_RE.search(line):
                raise ValueError(f"unsupported behavioral connection weight: {line}")
            reverse = _REVERSE_EDGE_RE.fullmatch(line)
            if reverse is None:
                raise ValueError(f"invalid reverse connection: {line}")
            # Upstream's Markdown grammar has no single-character reverse arrow.
            # It can mistake an operator in the annotation for the edge token.
            if _EDGE_TOKEN_RE.search(reverse[3] or ""):
                next(edges, None)
            result.append(Connection(reverse[1], reverse[2], "<"))
            continue
        if not _EDGE_TOKEN_RE.search(line):
            continue
        if _WEIGHT_RE.search(line):
            raise ValueError(f"unsupported behavioral connection weight: {line}")
        node = next(edges, None)
        if node is None:
            raise ValueError(f"upstream parser did not recognize connection {line!r}")
        if node["weight"] is not None or _WEIGHT_RE.search(node["annotation"] or ""):
            raise ValueError(f"unsupported behavioral connection weight: {line}")
        kind = _UPSTREAM_EDGES[node["type"]]
        sources, targets = node["sources"], node["targets"]
        if not sources or not targets or not all(
            _NAME_RE.fullmatch(name) for name in [*sources, *targets]
        ):
            raise ValueError(f"invalid upstream connection endpoints: {line}")
        result.extend(Connection(source, target, kind) for source in sources for target in targets)
    if next(edges, None) is not None:
        raise ValueError("upstream Connections declarations disagree with source")
    return tuple(result)


def _adapt_time(block: str, node: dict[str, Any] | None) -> TimeSpecification | None:
    horizon_token = _time_declarations(block).get("modeltimehorizon")
    source_horizon = None
    if horizon_token is not None:
        if not re.fullmatch(r"\+?[0-9]+", horizon_token) or int(horizon_token) < 1:
            raise ValueError(f"ModelTimeHorizon must be a positive integer, got {horizon_token!r}")
        source_horizon = int(horizon_token)
    if node is None:
        if source_horizon is not None:
            raise ValueError("upstream Time section omitted ModelTimeHorizon")
        return None
    horizon = node["horizon"]
    if horizon is not None and (type(horizon) is not int or horizon < 1):
        raise ValueError(f"ModelTimeHorizon must be a positive integer, got {horizon!r}")
    if horizon != source_horizon:
        raise ValueError("upstream ModelTimeHorizon disagrees with source")
    return TimeSpecification(node["time_type"], node["discretization"], horizon, node["step_size"])


def spec_from_upstream(
    content: bytes, *, path: Path, payload: Mapping[str, Any], commit: str | None = None,
) -> GNNSpec:
    """Adapt an upstream AST projection bound to the original byte snapshot."""
    sections = parse_sections(_source_text(content))
    if {name: body.strip() for name, body in sections.items()} != payload["raw_sections"]:
        raise ValueError("upstream sections disagree with source")
    variables = _adapt_variables(sections.get("StateSpaceBlock", ""), payload["variables"])
    return GNNSpec(
        path=path,
        sections=sections,
        variables=variables,
        parameters=_adapt_parameters(
            sections.get("InitialParameterization", ""), payload["parameters"], variables,
        ),
        connections=_adapt_connections(sections.get("Connections", ""), payload["connections"]),
        bindings=parse_bindings(sections.get(CARD_SECTION, "")),
        model_name=payload["model_name"] if sections.get("ModelName", "").strip() else None,
        sha256=hashlib.sha256(content).hexdigest(),
        commit=commit,
        time=_adapt_time(sections.get("Time", ""), payload["time_specification"]),
    )


def _parser_pin() -> dict[str, Any]:
    bundled = resources.files("gnn_cards").joinpath("gnn", "examples", "gnn-pin.json")
    editable = Path(__file__).resolve().parents[2] / "specs" / "gnn-pin.json"
    pin = bundled if bundled.is_file() else editable
    data: dict[str, Any] = json.loads(pin.read_text(encoding="utf-8"))
    return data


@lru_cache(maxsize=1)
def _verified_parser() -> tuple[type[MarkdownGNNParser], RuntimeParser]:
    try:
        pin = _parser_pin()
        tag, commit, hashes = pin["tag"], pin["commit"], pin["parser_files"]
        if not isinstance(tag, str) or not tag.startswith("v"):
            raise ValueError("invalid tag in GNN parser pin")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("invalid commit in GNN parser pin")
        if not isinstance(hashes, dict) or "src/gnn/parsers/markdown_parser.py" not in hashes:
            raise ValueError("GNN parser pin is missing the Markdown parser SHA-256")
        expected_version = tag.removeprefix("v")
        installed = metadata.distribution(_GNN_DISTRIBUTION)
        if installed.version != expected_version:
            raise ValueError(
                f"expected {_GNN_DISTRIBUTION} {expected_version}, got {installed.version}"
            )
        for source, expected in hashes.items():
            if not source.startswith("src/gnn/") or not source.endswith(".py"):
                raise ValueError(f"invalid parser path in GNN parser pin: {source}")
            relative = source.removeprefix("src/")
            path = Path(str(installed.locate_file(relative))).resolve()
            module = relative.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
            resolved = util.find_spec(module)
            if resolved is None or not resolved.origin or Path(resolved.origin).resolve() != path:
                raise ValueError(f"{module} does not resolve to the installed GNN distribution")
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"parser SHA-256 mismatch for {source}")
        from gnn.parsers.markdown_parser import MarkdownGNNParser
    except (ImportError, OSError, KeyError, ValueError) as exc:
        raise ValueError(f"cannot verify pinned GNN parser: {exc}") from exc
    return MarkdownGNNParser, RuntimeParser(_GNN_DISTRIBUTION, installed.version, commit)


def parse_gnn(content: bytes, *, path: Path, commit: str | None = None) -> GNNSpec:
    """Parse one UTF-8 byte snapshot with the verified installed GNN parser."""
    parser, identity = _verified_parser()
    text = _source_text(content)
    result = parser().parse_string(text)
    failed_sections = [item for item in result.warnings if item.startswith("Error parsing section")]
    if not result.success or result.errors or failed_sections:
        issues = [*result.errors, *failed_sections]
        raise ValueError(f"{path}: upstream GNN parser rejected document: {', '.join(issues)}")
    spec = spec_from_upstream(content, path=path, payload=upstream_payload(result), commit=commit)
    return replace(spec, runtime_parser=identity)


def read_gnn(path: str | Path) -> GNNSpec:
    """Read one GNN document with the verified installed GNN parser."""
    resolved = Path(path)
    return parse_gnn(resolved.read_bytes(), path=resolved)


def _flatten(value: Any) -> list[Any]:
    if isinstance(value, (tuple, list)):
        flattened: list[Any] = []
        for item in value:
            flattened.extend(_flatten(item))
        return flattened
    return [value]


def parameters_agree(
    left: tuple[Any, ...] | list[Any],
    right: tuple[Any, ...] | list[Any],
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 0.0,
) -> bool:
    """Compare two parsed parameter values elementwise."""
    a = _flatten(left)
    b = _flatten(right)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not math.isclose(float(x), float(y), rel_tol=rel_tol, abs_tol=abs_tol):
                return False
        elif x != y:
            return False
    return True
