"""Extract one GNN document with the pinned upstream parser and print JSON.

This module is executed by ``scripts/validate_gnn_spec.py`` with the pinned
source tree first on ``PYTHONPATH`` (checkout mode) or with the pinned installed
runtime (runtime mode), so the parser that runs is always the revision recorded
in ``specs/gnn-pin.json`` and never a live checkout.

Usage (normally invoked by the validator, not by hand):

    PYTHONPATH=<pinned>/src python scripts/gnn_parser_probe.py --spec <file>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from gnn import __version__ as gnn_version
from gnn.parsers.markdown_parser import MarkdownGNNParser
from gnn.validation.consistency_checker import check_consistency
from gnn.validation.orientation import check_b_orientation
from gnn.validation.semantic_validator import SemanticValidator

# The selected parser interpreter may hold upstream GNN without Cardference.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnn_cards.spec import upstream_payload


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _orientation(
    spec: Path, sections: dict[str, str], parameter_names: tuple[str, ...]
) -> dict[str, Any]:
    """Apply the pinned plain-B diagnostic to each named factor tensor."""

    result = check_b_orientation(spec)
    for name in parameter_names:
        if re.fullmatch(r"B_f[0-9]+", name) is None:
            continue
        declaration = re.search(
            rf"(?m)^\s*{name}(\s*\[[^\n]+)", sections.get("StateSpaceBlock", "")
        )
        parameter = re.search(
            rf"(?ms)^\s*{name}\s*=\s*({{[^}}]*}})", sections.get("InitialParameterization", "")
        )
        if declaration is None or parameter is None:
            continue
        individual = check_b_orientation({
            "file_path": str(spec),
            "raw_sections": {
                "StateSpaceBlock": f"B{declaration[1]}",
                "InitialParameterization": f"B={parameter[1]}",
            },
        })
        result["tensors"].extend(
            {**tensor, "variable": name} for tensor in individual.get("tensors", ())
        )
        for key in ("warnings", "notes"):
            result[key].extend(f"{name}: {message}" for message in individual.get(key, ()))
        result["valid"] = result["valid"] and individual.get("valid", False)
        result["orientation_score"] = min(
            result["orientation_score"], individual.get("orientation_score", 0.0)
        )
    return result


def probe(spec: Path) -> dict[str, Any]:
    """Parse and validate ``spec`` with the imported (pinned) parser."""

    text = spec.read_text(encoding="utf-8")
    result = MarkdownGNNParser().parse_string(text)
    model = result.model
    semantic = SemanticValidator().validate(text)
    orientation = _orientation(spec, model.raw_sections, tuple(p.name for p in model.parameters))
    consistency = check_consistency(spec)
    return {
        "gnn_version": gnn_version,
        "gnn_module": __import__("gnn").__file__,
        "parser": {
            **upstream_payload(result),
            "success": bool(result.success),
            "errors": list(result.errors),
            "warnings": list(result.warnings),
        },
        "semantic": _jsonable(semantic),
        "orientation": _jsonable(orientation),
        "consistency": _jsonable(consistency),
    }


def main(argv: list[str] | None = None) -> int:
    """Parse one specification and print the JSON payload."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    payload = probe(args.spec)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
