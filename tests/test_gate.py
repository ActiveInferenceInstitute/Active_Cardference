"""Tests for the gate entry point.

The pinned parser is a runtime dependency. The gate uses the locked
interpreter unless the caller explicitly selects a conformance environment.

The metrics release arm and the module-guide check are exercised against real
temporary Git repositories and directory trees, not stand-ins.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> ModuleType:
    path = ROOT / "scripts" / f"{name}.py"
    module_spec = importlib.util.spec_from_file_location(name, path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _load_gate() -> ModuleType:
    return _load("gate")


def _git(repo: Path, *args: str) -> str:
    """Run Git in ``repo`` with no inherited repository selection or identity."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env |= {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    identity = ["-c", "user.name=gate-test", "-c", "user.email=gate-test@example.invalid"]
    result = subprocess.run(
        ["git", "-C", str(repo), *identity, *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return result.stdout.strip()


def _measured_repo(tmp_path: Path) -> tuple[Path, Path, str]:
    """Return ``(repo, metrics, commit)`` for a one-commit repository."""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "docs").mkdir()
    (repo / "src" / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "docs" / "notes.md").write_text("notes\n", encoding="utf-8")
    _git(tmp_path, "init", "--quiet", str(repo))
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "measured tree")
    commit = _git(repo, "rev-parse", "--short", "HEAD")
    metrics = repo / "docs" / "gate-metrics.md"
    return repo, metrics, commit


def _write_metrics(gate: ModuleType, metrics: Path, commit: str) -> None:
    rows = "".join(f"| `{arm}` | 0.00 | pass | — | — |\n" for arm in gate.ARMS)
    metrics.write_text(f"# Gate metrics\n\n- Commit: `{commit}`\n\n{rows}", encoding="utf-8")


def test_an_absent_interpreter_has_no_parser_version(tmp_path: Path) -> None:
    gate = _load_gate()
    interpreter = tmp_path / "gnn-runtime" / "bin" / "python"
    assert not interpreter.exists()
    assert gate._parser_version(interpreter) is None


def test_conformance_uses_the_locked_project_interpreter_by_default(monkeypatch) -> None:
    gate = _load_gate()
    monkeypatch.delenv("GNN_ROOT", raising=False)
    monkeypatch.delenv("GNN_RUNTIME_PYTHON", raising=False)
    monkeypatch.setattr(gate, "_parser_version", lambda _: gate._pinned_version())
    assert gate._pinned_parser() == (None, Path(sys.executable).absolute())


def test_explicit_conformance_runtime_cannot_fall_back(monkeypatch, tmp_path: Path) -> None:
    gate = _load_gate()
    runtime = tmp_path / "gnn-python"
    monkeypatch.delenv("GNN_ROOT", raising=False)
    monkeypatch.setenv("GNN_RUNTIME_PYTHON", str(runtime))
    monkeypatch.setattr(
        gate, "_parser_version", lambda p: None if p == runtime else gate._pinned_version()
    )
    with pytest.raises(SystemExit, match="gnn missing"):
        gate._pinned_parser()


def test_metrics_are_current_until_a_measured_path_moves(tmp_path: Path) -> None:
    gate = _load_gate()
    repo, metrics, commit = _measured_repo(tmp_path)
    _write_metrics(gate, metrics, commit)
    assert gate._metrics_freshness(repo, metrics) == 0

    # Committing the receipt and editing documentation leaves the measured
    # arms untouched, so the receipt still describes the tree.
    (repo / "docs" / "notes.md").write_text("revised notes\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "record the receipt")
    assert gate._metrics_freshness(repo, metrics) == 0

    # A guide beside the code is documentation too.
    (repo / "src" / "AGENTS.md").write_text("guide\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "add a module guide")
    assert gate._metrics_freshness(repo, metrics) == 0

    # An uncommitted edit under a measured path already counts as movement.
    (repo / "src" / "module.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert gate._metrics_freshness(repo, metrics) == 1
    _git(repo, "add", ".")
    _git(repo, "commit", "--quiet", "-m", "change the measured tree")
    assert gate._metrics_freshness(repo, metrics) == 1


def test_metrics_from_an_unreadable_or_modified_tree_are_never_current(
    tmp_path: Path,
) -> None:
    gate = _load_gate()
    repo, metrics, commit = _measured_repo(tmp_path)

    assert gate._metrics_freshness(repo, metrics) == 1  # no receipt at all

    _write_metrics(gate, metrics, f"{commit}+dirty")
    assert gate._metrics_freshness(repo, metrics) == 1

    metrics.write_text("# Gate metrics\n", encoding="utf-8")
    assert gate._metrics_freshness(repo, metrics) == 1  # records no commit

    absent = "0" * 40 if not commit.startswith("0") else "1" * 40
    _write_metrics(gate, metrics, absent)
    assert gate._metrics_freshness(repo, metrics) == 2  # unknown is not a pass


def test_the_committed_receipt_names_a_commit_the_arm_can_parse() -> None:
    gate = _load_gate()
    found = gate.METRICS_COMMIT.search(gate.METRICS.read_text(encoding="utf-8"))
    assert found is not None
    assert gate._metrics_markdown([], date="2000-01-01").count("- Commit: `") == 1


def _guided_package(root: Path) -> Path:
    package = root / "src" / "gnn_cards"
    (package / "alpha").mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "top.py").write_text("", encoding="utf-8")
    (package / "alpha" / "__init__.py").write_text("", encoding="utf-8")
    (package / "alpha" / "rules.py").write_text("", encoding="utf-8")
    (package / "alpha" / "more_rules.py").write_text("", encoding="utf-8")
    (package / "assets").mkdir()  # no __init__.py: data, not a package
    (root / "AGENTS.md").write_text(
        "| `src/gnn_cards/alpha/` | rules |\n| `src/gnn_cards/top.py` | top |\n",
        encoding="utf-8",
    )
    (package / "alpha" / "AGENTS.md").write_text(
        "| `rules.py` | rules |\n| `more_rules.py` | more |\n", encoding="utf-8"
    )
    return package


def test_module_guides_cover_every_package_and_module(tmp_path: Path) -> None:
    docs = _load("check_docs_links")
    package = _guided_package(tmp_path)
    assert docs.check_module_guides(tmp_path) == []

    # A module named only as the suffix of another file is not described.
    (package / "alpha" / "AGENTS.md").write_text(
        "| `more_rules.py` | more |\n", encoding="utf-8"
    )
    assert docs.check_module_guides(tmp_path) == [
        "src/gnn_cards/alpha/AGENTS.md: does not name rules.py"
    ]

    (package / "beta").mkdir()
    (package / "beta" / "__init__.py").write_text("", encoding="utf-8")
    (package / "late.py").write_text("", encoding="utf-8")
    problems = docs.check_module_guides(tmp_path)
    assert "AGENTS.md: module registry does not name src/gnn_cards/beta/" in problems
    assert "AGENTS.md: module registry does not name src/gnn_cards/late.py" in problems
    assert "src/gnn_cards/beta/AGENTS.md: package guide is missing" in problems


def test_this_repository_describes_every_package_and_module() -> None:
    docs = _load("check_docs_links")
    assert docs.check_module_guides(ROOT) == []


def test_runtime_mode_hides_a_callers_checkout_selection(
    tmp_path: Path, monkeypatch
) -> None:
    gate = _load_gate()
    interpreter = tmp_path / "runtime" / "bin" / "python"
    seen: list[tuple[list[str], dict[str, str], tuple[str, ...]]] = []

    def record(argv, *, env=None, drop=()):
        seen.append((argv, env or {}, drop))
        return 0

    monkeypatch.setenv("GNN_ROOT", str(tmp_path / "checkout-without-a-parser"))
    monkeypatch.setattr(gate, "_pinned_parser", lambda: (None, interpreter))
    monkeypatch.setattr(gate, "_run", record)
    monkeypatch.setattr(gate, "_check_pinned_tests", lambda *_args, **_kwargs: 0)
    monkeypatch.setattr(gate, "GNN_RECEIPT_DIR", tmp_path / "receipts")
    monkeypatch.setattr(gate, "GNN_JUNIT", tmp_path / "junit.xml")

    assert gate._arm_gnn() == 0

    validators = [call for call in seen if "scripts/validate_gnn_spec.py" in call[0]]
    assert validators, "the arm validated no document"
    for argv, _env, drop in validators:
        assert argv[argv.index("--gnn-runtime") + 1] == str(interpreter)
        assert {"GNN_ROOT", "GNN_PYTHON"} <= set(drop)
    tests = next(call for call in seen if "pytest" in call[0])
    assert tests[1] == {"GNN_RUNTIME_PYTHON": str(interpreter)}
    assert {"GNN_ROOT", "GNN_PYTHON"} <= set(tests[2])


def test_run_drops_named_variables_from_the_child_environment(
    tmp_path: Path, monkeypatch
) -> None:
    gate = _load_gate()
    out = tmp_path / "seen.txt"
    monkeypatch.setenv("GATE_TEST_DROPPED", "leaked")
    monkeypatch.setenv("GATE_TEST_KEPT", "kept")
    script = (
        "import os, sys; open(sys.argv[1], 'w').write("
        "os.environ.get('GATE_TEST_DROPPED', 'absent') + ' ' + os.environ['GATE_TEST_KEPT'])"
    )
    assert gate._run([sys.executable, "-c", script, str(out)], drop=("GATE_TEST_DROPPED",)) == 0
    assert out.read_text(encoding="utf-8") == "absent kept"


def test_a_receipt_recording_a_failing_arm_is_never_current(tmp_path: Path) -> None:
    gate = _load_gate()
    repo, metrics, commit = _measured_repo(tmp_path)
    _write_metrics(gate, metrics, commit)
    text = metrics.read_text(encoding="utf-8")
    metrics.write_text(text.replace("| pass |", "| FAIL (1) |", 1), encoding="utf-8")
    assert gate._failed_rows(metrics.read_text(encoding="utf-8")) == [gate.ARMS[0]]
    assert gate._metrics_freshness(repo, metrics) == 1


def test_the_full_arm_runs_pinned_tests_in_the_mode_the_gate_resolved(
    tmp_path: Path, monkeypatch
) -> None:
    gate = _load_gate()
    interpreter = tmp_path / "runtime" / "bin" / "python"
    seen: list[tuple[dict[str, str], tuple[str, ...]]] = []
    monkeypatch.setattr(gate, "FULL_JUNIT", tmp_path / "full.xml")
    monkeypatch.setattr(
        gate, "_run", lambda _argv, *, env=None, drop=(): seen.append((env or {}, drop)) or 0
    )

    monkeypatch.setattr(gate, "_pinned_parser", lambda: (None, interpreter))
    assert gate._arm_test_full() == 0
    assert seen[-1] == ({"GNN_RUNTIME_PYTHON": str(interpreter)}, gate.GNN_SELECTION)
