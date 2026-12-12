"""Tests for the digest-pinned manuscript hydration contract."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

HYDRATE = Path(__file__).resolve().parents[1] / "scripts" / "manuscript" / "hydrate.py"


def _load_hydrate() -> ModuleType:
    spec = importlib.util.spec_from_file_location("manuscript_hydrate", HYDRATE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_repo(tmp_path: Path, prose: str, *, pinned: str | None = None) -> tuple[Path, str]:
    record = {"value": 0.125, "checks": [{"passed": True}, {"passed": True}, {"passed": False}]}
    record_path = tmp_path / "src" / "record.json"
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record), encoding="utf-8")
    digest = hashlib.sha256(record_path.read_bytes()).hexdigest()
    claims = [
        {
            "token": token,
            "source_path": "src/record.json",
            "source_sha256": pinned or digest,
            "extract": extract,
            "format": fmt,
        }
        for token, extract, fmt in (
            ("VALUE", {"kind": "pointer", "pointer": "/value"}, "fixed:3"),
            (
                "CHECKS_PASSED",
                {"kind": "count_true", "pointer": "/checks", "field": "passed"},
                "int",
            ),
            ("RECORD_SHA", {"kind": "source_digest"}, "sha256:8"),
        )
    ]
    bindings = {"schema_version": "manuscript-hydration-bindings-v1", "claims": claims}
    manuscript = tmp_path / "docs" / "manuscript"
    manuscript.mkdir(parents=True, exist_ok=True)
    (manuscript / "hydration_bindings.json").write_text(json.dumps(bindings), encoding="utf-8")
    (manuscript / "00_body.md").write_text(prose, encoding="utf-8")
    return tmp_path, digest


PROSE = "Value {{VALUE}}, checks {{CHECKS_PASSED}}, digest {{RECORD_SHA}}.\n"


def test_build_refuses_a_moved_source_receipt(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    root, _ = _write_repo(tmp_path, PROSE, pinned="0" * 64)
    with pytest.raises(hydrate.HydrationRefused, match="not the pinned"):
        hydrate.build(root)


def test_build_refuses_a_missing_source_receipt(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    root, _ = _write_repo(tmp_path, PROSE)
    (root / "src" / "record.json").unlink()
    with pytest.raises(hydrate.HydrationRefused, match="source receipt missing"):
        hydrate.build(root)


def test_build_refuses_an_undeclared_prose_token(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    root, _ = _write_repo(tmp_path, PROSE + "Extra {{NOT_DECLARED}}.\n")
    with pytest.raises(hydrate.HydrationRefused, match="no binding"):
        hydrate.build(root)


def test_build_ignores_tokens_in_code_spans(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    root, digest = _write_repo(tmp_path, PROSE + "\nSyntax example: `{{NOT_DECLARED}}`.\n")
    payload = hydrate.build(root)
    assert payload["variables"]["RECORD_SHA"] == digest[:8]


def test_build_formats_values_and_binds_the_variables_digest(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    root, digest = _write_repo(tmp_path, PROSE)
    payload = hydrate.build(root)
    assert payload["variables"] == {
        "VALUE": "0.125",
        "CHECKS_PASSED": "2",
        "RECORD_SHA": digest[:8],
    }
    receipt = payload["receipt"]
    assert receipt["schema_version"] == "manuscript-hydration-receipt-v1"
    assert {claim["source_sha256"] for claim in receipt["claims"]} == {digest}
    expected = hashlib.sha256(str(payload["variables_text"]).encode("utf-8")).hexdigest()
    assert receipt["variables_sha256"] == expected
    assert receipt["declared_but_unused"] == []


def test_write_outputs_round_trips_and_leaves_no_residual_tokens(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    root, _ = _write_repo(tmp_path, PROSE)
    payload = hydrate.build(root)
    hydrate.write_outputs(root, payload)
    variables = json.loads((root / hydrate.VARIABLES_RELATIVE).read_text(encoding="utf-8"))
    assert variables["variables"] == payload["variables"]
    receipt = json.loads((root / hydrate.RECEIPT_RELATIVE).read_text(encoding="utf-8"))
    assert receipt["variables_sha256"] == payload["receipt"]["variables_sha256"]
    hydrated = tmp_path / "output" / "manuscript"
    hydrated.mkdir(parents=True, exist_ok=True)
    (hydrated / "00_body.md").write_text(
        "Value 0.125, checks 2, digest " + payload["variables"]["RECORD_SHA"] + ".\n",
        encoding="utf-8",
    )
    assert hydrate.residual_tokens(hydrated) == []


def test_residual_tokens_reports_survivors(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    hydrated = tmp_path / "hydrated"
    hydrated.mkdir()
    (hydrated / "00_body.md").write_text("Left over {{SOMETHING}}.\n", encoding="utf-8")
    assert hydrate.residual_tokens(hydrated) == ["SOMETHING"]


def test_format_value_refuses_unknown_formats() -> None:
    hydrate = _load_hydrate()
    assert hydrate.format_value(2.5e-05, "scientific:4") == "2.5000e-05"
    assert hydrate.format_value("-1/18", "raw") == "-1/18"
    assert hydrate.format_value(5, "int") == "5"
    assert hydrate.format_value(1000000, "comma") == "1,000,000"
    assert hydrate.format_value(-0.004548, "percent:4") == "-0.4548"
    assert hydrate.format_value(0.0011421933375316195, "percent:4") == "0.1142"
    with pytest.raises(hydrate.HydrationRefused, match="unknown format"):
        hydrate.format_value(1.0, "percentage")


def test_format_value_refuses_a_value_the_format_cannot_hold() -> None:
    hydrate = _load_hydrate()
    assert hydrate.format_value(1000000.0, "comma") == "1,000,000"
    assert hydrate.format_value(0.5, "fixed:2") == "0.50"
    with pytest.raises(hydrate.HydrationRefused, match="would truncate"):
        hydrate.format_value(1000000.7, "comma")
    with pytest.raises(hydrate.HydrationRefused, match="needs an integral number"):
        hydrate.format_value("1000000", "int")
    with pytest.raises(hydrate.HydrationRefused, match="needs a number"):
        hydrate.format_value("0.5", "percent:1")
    with pytest.raises(hydrate.HydrationRefused, match="needs a number"):
        hydrate.format_value(True, "percent:1")


def test_resolve_pointer_walks_lists_and_refuses_scalars(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    document = {"a": {"b": [10, {"c": True}]}}
    assert hydrate.resolve_pointer(document, "/a/b/1/c") is True
    with pytest.raises(hydrate.HydrationRefused, match="no key"):
        hydrate.resolve_pointer(document, "/a/missing")
    with pytest.raises(hydrate.HydrationRefused, match="out of range"):
        hydrate.resolve_pointer(document, "/a/b/9")
    with pytest.raises(hydrate.HydrationRefused, match="descends into a scalar"):
        hydrate.resolve_pointer(document, "/a/b/0/deeper")


def test_import_template_injector_never_executes_the_rendering_facade(tmp_path: Path) -> None:
    hydrate = _load_hydrate()
    template = tmp_path / "template"
    rendering = template / "infrastructure" / "rendering"
    rendering.mkdir(parents=True)
    (template / "infrastructure" / "__init__.py").write_text("", encoding="utf-8")
    (rendering / "__init__.py").write_text(
        "raise SystemExit('the rendering facade must not be executed')\n", encoding="utf-8"
    )
    (rendering / "manuscript_injection.py").write_text(
        "def write_resolved_manuscript_tree(project_root, variables):\n"
        "    return (project_root, variables)\n",
        encoding="utf-8",
    )
    loaded = (
        "infrastructure",
        "infrastructure.rendering",
        "infrastructure.rendering.manuscript_injection",
    )
    saved = {name: sys.modules.get(name) for name in loaded}
    sys.path.insert(0, str(template))
    try:
        writer = hydrate.import_template_injector(template)
        assert writer("root", {"A": "1"}) == ("root", {"A": "1"})
    finally:
        sys.path.remove(str(template))
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_import_template_injector_refuses_a_missing_template_root() -> None:
    hydrate = _load_hydrate()
    with pytest.raises(hydrate.HydrationRefused, match="no Template checkout"):
        hydrate.import_template_injector(None)
