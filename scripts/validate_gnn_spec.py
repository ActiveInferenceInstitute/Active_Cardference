"""Validate the committed GNN specification with the pinned upstream parser.

The canonical GNN pin is recorded in ``specs/gnn-pin.json`` (repository, tag,
commit, and SHA-256 digests of the parser files). This script supports two
verified sources for that pin:

* a GNN git checkout (``--gnn-root`` or ``GNN_ROOT``): the pinned commit is
  materialized with ``git archive`` and every recorded digest is verified, so
  the live working tree is never imported;
* an installed pinned runtime (``--gnn-runtime`` or ``GNN_RUNTIME_PYTHON``):
  an interpreter whose ``gnn`` package is installed at the pinned revision; the
  imported parser file digests are checked before issuing a validation receipt.

Either way the document is parsed by ``scripts/gnn_parser_probe.py`` in a
subprocess and checked against the independently implemented reference reader in
``gnn_cards.spec``: required sections, model name, variable declarations,
connection endpoints, and declared parameters must agree between the two
readers, and the pinned semantic validator, B-tensor orientation diagnostic,
and consistency checker must all accept the document. The parser's numeric
values then enter the Cardference game binding. The resulting tensors and
NumPy inference are compared against the reference binding. The probe must
also yield the same normalized declaration as the installed production parser.

The pin itself is read by the estate's one reader, ``gnn.importers.read_pin``,
running in the interpreter that holds the pinned revision — this repository
keeps no copy of the pin shape.

Exit codes: ``0`` pass, ``1`` conformance failure, ``2`` pinned runtime or
checkout unavailable (the run is then explicitly *not run*, never a pass).

Usage:

    # Local checkout (strongest: archive of the pinned commit)
    GNN_ROOT=/path/to/Generalized_Notation_Notation \\
    GNN_PYTHON=/path/to/parser-runtime/bin/python \\
    uv run python scripts/validate_gnn_spec.py --json

    # Pinned installed runtime (used by CI)
    uv run python scripts/validate_gnn_spec.py --gnn-runtime /path/to/venv/bin/python
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow a source checkout without installation
    sys.path.insert(0, str(ROOT / "src"))

from gnn_cards.aif.render_numpy import NumPyRenderer, unobserved  # noqa: E402
from gnn_cards.gnn.binding import declared_horizon, model_from_spec  # noqa: E402
from gnn_cards.spec import (  # noqa: E402
    GNNSpec,
    parse_gnn,
    parse_gnn_local,
    spec_from_upstream,
)

PROBE = ROOT / "scripts" / "gnn_parser_probe.py"
DEFAULT_SPEC = ROOT / "specs" / "kuhn_aif_p1.gnn.md"
DEFAULT_PIN = ROOT / "specs" / "gnn-pin.json"
DEFAULT_RECEIPT = ROOT / "docs" / "_build" / "gnn" / "validation-receipt.json"
PACKAGE_PREFIX = "src/gnn/"

#: Reads the pin in the pinned interpreter. ``gnn.importers`` ships in the
#: revision the pin names, so no consumer carries its own pin shape.
PIN_READER = """\
import json, sys
from pathlib import Path

from gnn.importers import read_pin

print(json.dumps(read_pin(Path(sys.argv[1])).raw, sort_keys=True))
"""


class Unavailable(RuntimeError):
    """Raised when the pinned parser runtime or checkout is not available."""


def read_pin_payload(python: str, pin: Path) -> dict[str, Any]:
    """Return the committed pin as ``gnn.importers.read_pin`` normalizes it.

    The reader lives in the pinned distribution, so it runs in the interpreter
    that holds that revision instead of being re-implemented here. The payload
    is the reader's ``raw`` record: the committed JSON unchanged, after the
    reader has accepted it as a usable pin.
    """
    completed = subprocess.run(
        [python, "-c", PIN_READER, str(pin)],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        raise Unavailable(
            f"the pinned reader gnn.importers is unavailable in {python}"
            + (f": {detail[-1]}" if detail else "")
        )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, dict):
        raise Unavailable(f"{pin}: the pinned reader returned no pin object")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_digests(package_dir: Path, pin: dict[str, Any], *, origin: str) -> dict[str, str]:
    """Verify every recorded parser digest under an installed ``gnn`` package."""

    observed: dict[str, str] = {}
    for relative, expected in sorted(pin["parser_files"].items()):
        prefix = PACKAGE_PREFIX if relative.startswith(PACKAGE_PREFIX) else ""
        suffix = relative[len(prefix) :]
        path = package_dir / suffix
        if not path.is_file():
            raise Unavailable(f"pinned parser file is missing from {origin}: {suffix}")
        observed[relative] = _sha256(path)
        if observed[relative] != expected:
            raise Unavailable(
                f"pinned parser file digest mismatch for {suffix} in {origin}: "
                f"expected {expected}, observed {observed[relative]}"
            )
    return observed


def materialize_pin(gnn_root: Path, pin: dict[str, Any], target: Path) -> tuple[Path, str]:
    """Return a directory holding the pinned source tree and how it was obtained."""

    if not gnn_root.is_dir():
        raise Unavailable(f"GNN checkout is not a directory: {gnn_root}")
    if not (gnn_root / ".git").exists():
        _verify_digests(gnn_root / "src" / "gnn", pin, origin=str(gnn_root))
        return gnn_root, f"digest-verified source tree {gnn_root} (no git metadata)"

    commit = pin["commit"]
    resolved = subprocess.run(
        ["git", "-C", str(gnn_root), "rev-parse", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    if resolved.returncode != 0:
        raise Unavailable(f"pinned commit {commit} is not present in {gnn_root}")
    if resolved.stdout.strip() != commit:
        raise Unavailable(
            f"resolved commit {resolved.stdout.strip()} differs from the pin {commit}"
        )

    target.mkdir()
    archive = target / "pinned.tar"
    completed = subprocess.run(
        [
            "git", "--no-replace-objects", "-C", str(gnn_root), "archive",
            "--format=tar", f"--output={archive}", commit,
        ],
        capture_output=True,
        text=True,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    if completed.returncode != 0:
        raise Unavailable(f"git archive failed for {commit}: {completed.stderr.strip()}")
    with tarfile.open(archive) as handle:
        handle.extractall(target, filter="data")
    archive.unlink()
    _verify_digests(target / "src" / "gnn", pin, origin=f"archive of {commit}")
    return target, f"git archive of {commit}"


def run_probe(
    python: str, spec: Path, output: Path, *, source: Path | None
) -> dict[str, Any]:
    """Run the pinned parser probe in a subprocess and return its payload."""

    environment = dict(os.environ)
    if source is not None:
        existing = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = str(source / "src") + (
            os.pathsep + existing if existing else ""
        )
    completed = subprocess.run(
        [python, str(PROBE), "--spec", str(spec), "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
        stdin=subprocess.DEVNULL,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().splitlines()
        tail = " | ".join(detail[-3:]) if detail else "no output"
        raise Unavailable(
            f"pinned parser probe failed with {python}: {tail}. Provide an interpreter that "
            "has the GNN parser dependencies (the GNN checkout's own .venv, or a runtime "
            "installed from the pinned revision) via --python/--gnn-runtime."
        )
    return json.loads(output.read_text(encoding="utf-8"))


def _symmetric_transition(value: tuple[Any, ...]) -> bool:
    """Check a square, transpose-invariant transition in the declared axis order."""

    count = len(value)
    if count == 0 or any(not isinstance(row, tuple) or len(row) != count for row in value):
        return False
    table = tuple(
        tuple(cell if isinstance(cell, tuple) else (cell,) for cell in row) for row in value
    )
    width = len(table[0][0])
    if width == 0 or any(
        len(cell) != width or any(
            type(probability) not in (int, float) or not math.isfinite(probability)
            or probability < 0.0 for probability in cell
        )
        for row in table for cell in row
    ):
        return False
    for previous in range(count):
        for successor in range(previous):
            if table[previous][successor] != table[successor][previous]:
                return False
        for control in range(width):
            total = math.fsum(table[successor][previous][control] for successor in range(count))
            if not math.isclose(total, 1.0, abs_tol=1e-9):
                return False
    return True


def conformance_failures(
    payload: dict[str, Any],
    *,
    pin: dict[str, Any],
    source: Path | None,
    spec: GNNSpec,
    upstream: GNNSpec | None,
) -> list[str]:
    """Return conformance failures from the parser, reference, and upstream checks."""

    failures: list[str] = []
    parser = payload["parser"]
    expected_version = pin["tag"].lstrip("v")

    if payload["gnn_version"] != expected_version:
        failures.append(
            f"parser version {payload['gnn_version']} differs from the pinned {expected_version}"
        )
    if source is not None:
        module = Path(str(payload["gnn_module"])).resolve()
        if not module.is_relative_to((source / "src").resolve()):
            failures.append(f"parser was imported from {module}, outside the pinned tree {source}")
    if not parser["success"]:
        failures.append("pinned parser reported failure")
    for message in parser["errors"]:
        failures.append(f"parser error: {message}")
    for message in parser["warnings"]:
        failures.append(f"parser warning: {message}")

    missing = spec.missing_required_sections
    if missing:
        failures.append(f"document is missing required sections: {list(missing)}")
    if upstream is not None:
        failures.extend(declaration_failures(spec, upstream))

    semantic = payload["semantic"]
    if not semantic.get("is_valid"):
        failures.append(
            f"pinned semantic validator rejected the document: {semantic.get('errors')}"
        )
    for message in semantic.get("warnings", []):
        failures.append(f"semantic warning: {message}")

    orientation = payload["orientation"]
    for message in orientation.get("warnings", []):
        failures.append(f"B-orientation warning: {message}")
    tensors = orientation.get("tensors", [])
    declared_b_parameters = [
        name for name in spec.parameters if name == "B" or name.startswith("B_")
    ]
    observed_b_parameters = {tensor.get("variable") for tensor in tensors}
    for name in sorted(set(declared_b_parameters) - observed_b_parameters):
        failures.append(f"the orientation check did not inspect declared tensor {name}")
    for tensor in tensors:
        name = tensor.get("variable")
        verdict = tensor.get("orientation")
        axis = tensor.get("action_axis")
        canonical = verdict == "canonical" and axis != "outer"
        # A symmetric singleton-control tensor can look column-stochastic
        # under the diagnostic's alternate axis scan. Prove the declared
        # reading is also stochastic and invariant under a state-axis swap.
        symmetric = (
            verdict in {"canonical", "ambiguous"} and name in spec.parameters
            and _symmetric_transition(spec.parameters[name])
        )
        if not canonical and not symmetric:
            failures.append(f"B tensor {name} orientation is {verdict} on axis {axis}")


    consistency = payload["consistency"]
    if not consistency.get("consistent"):
        failures.append(f"pinned consistency checker reported: {consistency.get('warnings')}")

    return failures


def declaration_failures(reference: GNNSpec, upstream: GNNSpec) -> list[str]:
    """Compare independent declarations before testing their executable bindings."""

    failures = []
    unread_sections = sorted(set(reference.section_names) - set(upstream.section_names))
    if unread_sections:
        failures.append(f"sections missed by the pinned parser: {unread_sections}")
    if reference.model_name != upstream.model_name:
        failures.append("model name differs from the reference reader")
    if reference.bindings != upstream.bindings:
        failures.append("CardGameBinding differs from the reference reader")
    if declared_horizon(reference) != declared_horizon(upstream):
        failures.append("Time horizon differs from the reference reader")
    elif reference.time != upstream.time:
        failures.append("Time declaration differs from the reference reader")

    for name in sorted(reference.variables.keys() | upstream.variables.keys()):
        if reference.variables.get(name) != upstream.variables.get(name):
            failures.append(f"StateSpaceBlock {name} differs from the reference reader")

    reference_edges = sorted(
        (edge.source, edge.target, edge.kind) for edge in reference.connections
    )
    upstream_edges = sorted((edge.source, edge.target, edge.kind) for edge in upstream.connections)
    if reference_edges != upstream_edges:
        failures.append("Connections differ from the reference reader")

    for name in sorted(reference.parameters.keys() | upstream.parameters.keys()):
        expected = reference.parameters.get(name)
        actual = upstream.parameters.get(name)
        if expected != actual:
            failures.append(f"InitialParameterization {name} differs from the reference reader")
    return failures


def verify_execution(spec: GNNSpec, canonical_spec: GNNSpec) -> dict[str, Any]:
    """Bind both declarations and compare two deterministic inference steps."""

    reference = model_from_spec(spec)
    canonical = model_from_spec(canonical_spec)
    tensor_counts: dict[str, int] = {}
    for name in ("A", "B", "C", "D", "E"):
        local = getattr(reference, name)
        parsed = getattr(canonical, name)
        if name == "E":
            local, parsed = (local,), (parsed,)
        tensor_counts[name] = len(local)
        pairs = zip(local, parsed, strict=True)
        for index, (expected, actual) in enumerate(pairs):
            if not np.array_equal(actual, expected):
                raise ValueError(f"bound {name}[{index}] differs from the reference reader")
    if (
        canonical.a_dependencies != reference.a_dependencies
        or canonical.b_dependencies != reference.b_dependencies
        or not np.array_equal(canonical.policy_table(), reference.policy_table())
    ):
        raise ValueError("bound dependencies or policy table differ from the package reader")

    renderers = NumPyRenderer(reference), NumPyRenderer(canonical)
    literal = "cards:profile" in spec.bindings
    if literal:
        # The play codec observes a context category and leaves consequence unobserved.
        unobserved_consequence = unobserved(reference.modality_dims[1]).tolist()
        observations = [[0, unobserved_consequence],
                        [reference.modality_dims[0] - 1, unobserved_consequence]]
    else:
        observations = [
            [0] * reference.n_modalities,
            [size - 1 for size in reference.modality_dims],
        ]

    priors = [list(renderer.model.prior_for(observations[0])) for renderer in renderers]
    steps = []
    for observation in observations:
        posteriors = [renderer.infer_states(observation, prior)
                      for renderer, prior in zip(renderers, priors, strict=True)]
        policies = [renderer.infer_policies(posterior)
                    for renderer, posterior in zip(renderers, posteriors, strict=True)]
        control = tuple(int(index) for index in renderers[0].policies[np.argmax(policies[0][0]), 0])
        forecasts = [renderer.empirical_prior(control, posterior)
                     for renderer, posterior in zip(renderers, posteriors, strict=True)]
        for name, local, parsed in (
            ("state posterior", posteriors[0], posteriors[1]),
            ("policy posterior", [policies[0][0]], [policies[1][0]]),
            ("negative expected free energy", [policies[0][1]], [policies[1][1]]),
            ("propagated prior", forecasts[0], forecasts[1]),
        ):
            for expected, actual in zip(local, parsed, strict=True):
                if not np.all(np.isfinite(actual)) or not np.array_equal(actual, expected):
                    raise ValueError(f"{name} is non-finite or differs from the reference reader")
                if name != "negative expected free energy" and (
                    np.any(actual < 0) or not np.isclose(actual.sum(), 1.0, rtol=0, atol=1e-6)
                ):
                    raise ValueError(f"{name} is not a normalized probability vector")
        steps.append({"observation": observation, "control": control})
        priors = forecasts

    return {
        "backend": "numpy",
        "model_source": "literal_play" if literal else "analytical_derivation",
        "upstream_parameter_names": sorted(canonical_spec.parameters),
        "policy_horizon": canonical.policy_len,
        "tensor_counts": tensor_counts,
        "policy_count": reference.n_policies(),
        "exact_match": True,
        "steps": steps,
    }


def main(argv: list[str] | None = None) -> int:
    """Validate the committed specification against the pinned parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gnn-root",
        type=Path,
        default=Path(os.environ["GNN_ROOT"]) if os.environ.get("GNN_ROOT") else None,
        help="Generalized_Notation_Notation checkout (default: $GNN_ROOT)",
    )
    parser.add_argument(
        "--gnn-runtime",
        default=os.environ.get("GNN_RUNTIME_PYTHON"),
        help="interpreter with the pinned GNN distribution installed",
    )
    parser.add_argument(
        "--python",
        default=os.environ.get("GNN_PYTHON"),
        help="parser interpreter used with --gnn-root (default: $GNN_PYTHON or this interpreter)",
    )
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--pin", type=Path, default=DEFAULT_PIN)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--json", action="store_true", help="print the receipt to stdout")
    args = parser.parse_args(argv)

    if args.gnn_root is None and not args.gnn_runtime:
        args.gnn_runtime = sys.executable

    # Read the pin with the installed importer before examining a checkout.
    reader_python = (args.python if args.gnn_root else args.gnn_runtime) or sys.executable
    try:
        pin = read_pin_payload(reader_python, args.pin)
    except (Unavailable, OSError, ValueError) as exc:
        print(f"gnn validation not run: invalid pin {args.pin}: {exc}", file=sys.stderr)
        return 2

    try:
        content = args.spec.read_bytes()
        spec = parse_gnn_local(content, path=args.spec)
    except (OSError, ValueError) as exc:
        print(f"gnn conformance failure: {args.spec}: {exc}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="gnn-cards-validation-") as directory:
        work = Path(directory)
        output = work / "probe.json"
        snapshot = work / "document" / args.spec.name
        snapshot.parent.mkdir()
        snapshot.write_bytes(content)
        try:
            if args.gnn_root is not None:
                source, origin = materialize_pin(args.gnn_root, pin, work / "pinned-source")
                payload = run_probe(
                    args.python or sys.executable, snapshot, output, source=source
                )
            else:
                source = None
                payload = run_probe(args.gnn_runtime, snapshot, output, source=None)
                package_dir = Path(str(payload["gnn_module"])).resolve().parent
                _verify_digests(package_dir, pin, origin=args.gnn_runtime)
                origin = f"installed runtime {args.gnn_runtime} ({package_dir})"
        except Unavailable as exc:
            print(f"gnn validation not run: {exc}", file=sys.stderr)
            return 2

        upstream = None
        failures = []
        try:
            if payload["parser"]["success"] and not payload["parser"]["errors"]:
                upstream = spec_from_upstream(content, path=args.spec, payload=payload["parser"])
        except (KeyError, TypeError, ValueError) as exc:
            failures.append(f"Cardference parser adapter: {exc}")
        failures.extend(conformance_failures(payload, pin=pin, source=source, spec=spec,
                                             upstream=upstream))

        execution = None
        if not failures and upstream is not None:
            try:
                production = parse_gnn(content, path=args.spec)
                if production.runtime_parser is None:
                    raise ValueError("production reader did not attest its upstream parser")
                if replace(production, runtime_parser=None) != upstream:
                    raise ValueError("production parse differs from the verified upstream probe")
                execution = {
                    **verify_execution(spec, upstream),
                    "production_parser": production.runtime_parser.to_json(),
                    "production_parse_exact_match": True,
                }
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                failures.append(f"Cardference binding or inference: {exc}")

    receipt = {
        "ok": not failures,
        "spec": str(args.spec),
        "spec_sha256": spec.sha256,
        "pin": pin,
        "pin_source": origin,
        "gnn_version": payload["gnn_version"],
        "gnn_module": payload["gnn_module"],
        "parser_success": payload["parser"]["success"],
        "semantic_valid": payload["semantic"].get("is_valid"),
        "orientation": [
            tensor.get("orientation") for tensor in payload["orientation"].get("tensors", [])
        ],
        "consistency_score": payload["consistency"].get("consistency_score"),
        "execution": execution,
        "failures": failures,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(receipt, sort_keys=True))
    if failures:
        print("gnn conformance failures:", file=sys.stderr)
        for message in failures:
            print(f"  {message}", file=sys.stderr)
        return 1
    print(
        f"gnn validation passed: {args.spec} parsed by gnn {payload['gnn_version']} "
        f"({origin}) and executed with Cardference NumPy; receipt {args.receipt}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
